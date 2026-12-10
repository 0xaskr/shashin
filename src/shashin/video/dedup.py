"""Duplicate videos: identical bytes, metadata-only rewrites and re-encodes.

Three kinds, cheapest evidence first:

``identical``
    Same full-content hash, or the same byte size with the same ``mdat`` payload
    hash. The files are the same media.
``metadata-only``
    Different outer bytes (a tagger rewrote metadata atoms, so the size moved by
    a few hundred bytes) but the media payload hashes are equal.
``reencode``
    Different payload, but durations match within ``cfg.video.duration_tol``,
    the aspect ratio is the same, and frames sampled at ``cfg.video.frame_points``
    match (SSIM >= ``min_ssim``, pHash distance <= ``max_phash``).

Candidate pairs are restricted so only they get the expensive treatment:
same-container files within ``cfg.video.size_window`` for the byte kinds, and
equal-duration/equal-aspect pairs for re-encodes. Within those, a pair is only
classified as a re-encode when its frames are verified; the mid-clip sample is
checked first because a pair that fails there cannot pass at every point.

The keeper is the higher-resolution copy, then the one with the higher media
bitrate. Where the file should live is a placement decision that this module
deliberately leaves to the caller.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

from ..catalog import Catalog, MediaFile
from ..config import Config
from .frames import VideoFrames, compare, compare_point, midpoint
from .meta import payload_hash, probe

KINDS = ("identical", "metadata-only", "reencode")
DEFAULT_POINTS = [0.1, 0.5, 0.9]
DEFAULT_MIN_SSIM = 0.85
DEFAULT_MAX_PHASH = 10
DEFAULT_DURATION_TOL = 0.1
DEFAULT_SIZE_WINDOW = 64 * 1024


@dataclass(frozen=True)
class VideoDup:
    """One duplicate pair. ``a``/``b`` are library-relative paths."""

    a: str
    b: str
    kind: str
    keeper: str
    evidence: dict = field(default_factory=dict)


# ------------------------------------------------------------------ quality
def media_bitrate(f: MediaFile) -> float:
    """Megabits per second of the media payload (mdat), duration-normalised."""
    if not f.duration:
        return 0.0
    payload = int(f.extra.get("mdat_bytes") or 0) or f.size
    return payload * 8 / f.duration / 1e6


def quality_rank(f: MediaFile) -> tuple[int, float]:
    """Keeper ranking key: more pixels first, then higher media bitrate."""
    return (f.pixels, media_bitrate(f))


def _keeper(a: MediaFile, b: MediaFile) -> tuple[MediaFile, MediaFile, str]:
    """Return (keeper, other, reason) for a pair."""
    if quality_rank(b) > quality_rank(a):
        a, b = b, a
    if a.pixels != b.pixels:
        reason = f"higher resolution ({a.width}x{a.height} vs {b.width}x{b.height})"
    else:
        reason = f"equal resolution, higher bitrate ({media_bitrate(a):.1f} vs {media_bitrate(b):.1f} Mb/s)"
    return a, b, reason


# ------------------------------------------------------------------ candidates
def _aspect(f: MediaFile):
    if not f.width or not f.height:
        return None
    return round(max(f.width, f.height) / min(f.width, f.height), 3)


def near_size_pairs(cfg: Config, cat: Catalog) -> list[tuple[MediaFile, MediaFile]]:
    """Same-container pairs whose sizes are within ``cfg.video.size_window``.

    Byte-identical pairs that already have equal full hashes are left out: they
    need no payload hashing and are reported by the identical check.
    """
    window = getattr(cfg.video, "size_window", DEFAULT_SIZE_WINDOW)
    vids = sorted((f for f in cat.videos() if f.size > 0), key=lambda f: (f.size, f.rel))
    out: list[tuple[MediaFile, MediaFile]] = []
    for i, a in enumerate(vids):
        for b in vids[i + 1:]:
            delta = b.size - a.size
            if delta > window:
                break
            if a.ext != b.ext:
                continue
            if delta == 0 and a.hash and a.hash == b.hash:
                continue
            out.append((a, b))
    return out


def reencode_pairs(cfg: Config, cat: Catalog,
                   skip: set[frozenset] | None = None) -> list[tuple[MediaFile, MediaFile]]:
    """Equal-aspect pairs whose durations differ by at most the configured tolerance."""
    tol = getattr(cfg.video, "duration_tol", DEFAULT_DURATION_TOL)
    skip = skip or set()
    buckets: dict[float, list[MediaFile]] = defaultdict(list)
    for f in cat.videos():
        r = _aspect(f)
        if r is not None and f.duration > 0:
            buckets[r].append(f)
    pairs: list[tuple[MediaFile, MediaFile]] = []
    for group in buckets.values():
        group.sort(key=lambda f: (f.duration, f.rel))
        for i, a in enumerate(group):
            for b in group[i + 1:]:
                delta = b.duration - a.duration
                if delta > tol:
                    break
                if frozenset((a.rel, b.rel)) in skip:
                    continue
                pairs.append((a, b))
    pairs.sort(key=lambda p: (abs(p[0].duration - p[1].duration), p[0].rel, p[1].rel))
    return pairs


# ------------------------------------------------------------------ hashing
class _Payloads:
    """Lazily measured media-payload fact cache keyed by library-relative path."""

    def __init__(self, cfg: Config, stats: dict):
        self.cfg = cfg
        self.stats = stats
        self._bytes: dict[str, int] = {}
        self._hashes: dict[str, str] = {}

    def mdat_bytes(self, f: MediaFile) -> int:
        if f.rel not in self._bytes:
            n = int(f.extra.get("mdat_bytes") or 0)
            if not n and f.size > 0:
                try:
                    n = probe(self.cfg.lib.abs(f.rel)).mdat_bytes
                except (OSError, ValueError):
                    self.stats["unreadable"] = self.stats.get("unreadable", 0) + 1
                    n = 0
            self._bytes[f.rel] = n
        return self._bytes[f.rel]

    def digest(self, f: MediaFile) -> str:
        if f.rel not in self._hashes:
            h = ""
            if f.size > 0:
                try:
                    h = payload_hash(self.cfg.lib.abs(f.rel))
                except OSError:
                    self.stats["unreadable"] = self.stats.get("unreadable", 0) + 1
            self._hashes[f.rel] = h
        return self._hashes[f.rel]


# ------------------------------------------------------------------ scan
def find_duplicates(cfg: Config, cat: Catalog, *, with_frames: bool = True,
                    max_frame_pairs: int | None = None,
                    stats: dict | None = None) -> list[VideoDup]:
    """Classify duplicate video pairs of one catalog.

    ``with_frames=False`` skips the re-encode frame verification (fast).
    ``max_frame_pairs`` bounds how many re-encode candidates are decoded.
    ``stats``, when a dict is passed, is filled with counts useful for reports.
    """
    st = stats if stats is not None else {}
    st.setdefault("videos", len(cat.videos()))
    vcfg = cfg.video
    points = list(getattr(vcfg, "frame_points", None) or DEFAULT_POINTS)
    min_ssim = getattr(vcfg, "min_ssim", DEFAULT_MIN_SSIM)
    max_phash = getattr(vcfg, "max_phash", DEFAULT_MAX_PHASH)
    pay = _Payloads(cfg, st)
    dups: list[VideoDup] = []
    seen: set[frozenset] = set()

    def add(a: MediaFile, b: MediaFile, kind: str, evidence: dict) -> None:
        keeper, other, reason = _keeper(a, b)
        evidence = dict(evidence)
        evidence["keeper_reason"] = reason
        evidence["keeper"] = keeper.rel
        dups.append(VideoDup(a=a.rel, b=b.rel, kind=kind, keeper=keeper.rel, evidence=evidence))
        seen.add(frozenset((a.rel, b.rel)))

    # -- identical: same container+size, same full hash or same payload hash ---
    by_size: dict[tuple[str, int], list[MediaFile]] = defaultdict(list)
    for f in cat.videos():
        if f.size > 0:
            by_size[(f.ext, f.size)].append(f)
    identical_groups = 0
    for group in by_size.values():
        if len(group) < 2:
            continue
        buckets: dict[str, list[MediaFile]] = defaultdict(list)
        for f in group:
            h = pay.digest(f)
            buckets[h or ("full:" + f.hash if f.hash else "")].append(f)
        for h, members in buckets.items():
            if len(members) < 2 or not (h.startswith("full:") or h):
                continue
            identical_groups += 1
            members.sort(key=lambda f: f.rel)
            full_hash = all(f.hash and f.hash == members[0].hash for f in members)
            for i, a in enumerate(members):
                for b in members[i + 1:]:
                    if frozenset((a.rel, b.rel)) in seen:
                        continue
                    ev = {"size": a.size, "payload": (h[5:] if h.startswith("full:") else h)[:16],
                          "method": "full-content hash" if full_hash else "same size + equal mdat payload"}
                    add(a, b, "identical", ev)
    st["identical_groups"] = identical_groups

    # -- metadata-only: equal mdat payload, different outer bytes -------------
    by_mdat: dict[tuple[str, int], list[MediaFile]] = defaultdict(list)
    for f in cat.videos():
        if f.size <= 0:
            continue
        n = pay.mdat_bytes(f)
        if n:
            by_mdat[(f.ext, n)].append(f)
    metadata_pairs = 0
    for group in by_mdat.values():
        if len(group) < 2:
            continue
        group.sort(key=lambda f: (f.size, f.rel))
        for i, a in enumerate(group):
            for b in group[i + 1:]:
                delta = b.size - a.size
                if delta > getattr(vcfg, "size_window", DEFAULT_SIZE_WINDOW):
                    break
                if delta == 0 or frozenset((a.rel, b.rel)) in seen:
                    continue
                ha = pay.digest(a)
                if not ha or ha != pay.digest(b):
                    continue
                metadata_pairs += 1
                add(a, b, "metadata-only", {
                    "size_a": a.size, "size_b": b.size, "delta": delta,
                    "mdat_bytes": int(a.extra.get("mdat_bytes") or 0) or pay.mdat_bytes(a),
                    "payload": ha[:16], "method": "equal full mdat payload"})
    st["metadata_pairs"] = metadata_pairs

    # -- reencode: frame match at the configured sample points ----------------
    candidates = reencode_pairs(cfg, cat, skip=seen)
    st["reencode_candidates"] = len(candidates)
    st["frame_checked"] = st["frame_skipped"] = 0
    if with_frames and candidates:
        cache: dict[str, VideoFrames] = {}

        def frames_of(f: MediaFile) -> VideoFrames:
            fr = cache.get(f.rel)
            if fr is None:
                fr = cache[f.rel] = VideoFrames(cfg.lib.abs(f.rel), f.duration)
            return fr

        mid = midpoint(points)
        checked = 0
        try:
            for a, b in candidates:
                if max_frame_pairs is not None and checked >= max_frame_pairs:
                    break
                checked += 1
                fa, fb = frames_of(a), frames_of(b)
                head = compare_point(fa, fb, mid, min_ssim, max_phash)
                if not head["match"]:
                    continue
                res = compare(fa, fb, points, min_ssim, max_phash)
                if not res["match"]:
                    continue
                add(a, b, "reencode", {
                    "duration_a": a.duration, "duration_b": b.duration,
                    "duration_delta": round(abs(a.duration - b.duration), 3),
                    "size_a": a.size, "size_b": b.size,
                    "width": a.width or b.width, "height": a.height or b.height,
                    "bitrate_a": round(media_bitrate(a), 1), "bitrate_b": round(media_bitrate(b), 1),
                    "points": res["points"], "verification": res["reason"]})
        finally:
            for fr in cache.values():
                fr.close()
        st["frame_checked"] = checked
        st["frame_skipped"] = max(0, len(candidates) - checked)
    st["identical_pairs"] = sum(1 for d in dups if d.kind == "identical")
    st["reencode_pairs"] = sum(1 for d in dups if d.kind == "reencode")
    st["near_size_pairs"] = len(near_size_pairs(cfg, cat))

    dups.sort(key=lambda d: (d.kind, min(d.a, d.b), max(d.a, d.b)))
    return dups
