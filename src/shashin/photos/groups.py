"""Photograph groups: evidence-only union of files that show the same exposure.

Evidence comes from two sources and nothing else:

* **verified ``same`` pairs** from :mod:`shashin.photos.verify` (or the earlier scan's
  ``pairs_out.csv``): geometrically registered and detail-correlated;
* **byte-identical files** (equal ``MediaFile.hash``).

``edit`` and ``different`` pairs are never merged, nor are crop pairs whose tighter crop
carries more pixels than the fuller frame: that is plausibly a separate composition
published at higher resolution, so both are kept as photographs. Every kept-apart pair
is listed with its reason.

Round 2 hard rules (review findings):

* excluded folders and advert images (``cfg.ad_patterns``) are never part of a
  photograph: an ad-quarantine would otherwise remove the keeper of a group (P0);
* a ``same`` chain may not join a kept-apart pair. Unions are processed in a fixed order
  (byte-identical groups first, then by ``good_cells`` descending, then by path) and a
  union that would put both ends of a kept-apart pair into one set is refused and
  written to ``kept_apart_conflicts.csv`` for review (P1);
* exact metric ties are broken by folder tier (U > D > C) before the path, so a
  collection copy never outranks the owner's download or user copy (P2);
* the crop rule is transitive: the tighter side of a merged crop pair, and every member
  of a framing class that is the tighter side of one, can never provide the keeper, so a
  re-encode of a crop cannot win over the full frame; when two pairs contradict each
  other about the framing of one class, the group is flagged ``confirm`` (P4);
* a truncated file (no JPEG EOI / PNG IEND) is never the keeper (P6);
* a member without a quality metric is never counted as degraded (minor);
* groups whose keeper has fewer pixels than another member, or where a member's detail
  ratio sits near the ``photos.detail_ratio`` gate (0.75-0.85), or that contain a
  truncated file are flagged ``confirm`` in ``groups.csv`` (P3/P6).

Inside a group the best version (keeper) is ranked by the earlier validated rule, in
this order: truncated, then not the smaller extent (crop), then not degraded (``resid1``
below ``photos.detail_ratio`` x the group's best ``resid1``), then more pixels, then
higher ``bpp``, then a larger file, then the better folder tier, then the path.

Group ids are deterministic (``'g'`` + a short hash of the sorted member list), so a run
on the same evidence always writes the same ids. The result carries the extra facts
``ranked_by`` (rel -> first losing criterion), ``confirm`` (group ids for review),
``fingerprint`` (rel -> ``<size>:<blake2b>`` for content rematching after a rename) and
``conflicts`` (refused unions); :meth:`PhotoGroups.save` writes them to ``groups.csv``,
``kept_apart.csv`` and ``kept_apart_conflicts.csv``.
"""
from __future__ import annotations

import hashlib
from collections import Counter, defaultdict

from .. import paths as P
from ..tiers import RANK as TIER_RANK
from .base import PhotoGroups
from .quality import as_float, is_truncated

CROP_SCALE_TOL = 0.02
DETAIL_RATIO = 0.80
NEAR_GATE = (0.75, 0.85)       # detail ratio too close to the 0.80 degraded gate

RANK_LABELS = ("truncated", "crop", "degraded", "pixels", "bpp", "size", "tier", "path")


class _UnionFind:
    """Disjoint sets over library-relative paths, keeping the member sets."""

    def __init__(self, items):
        self.parent: dict[str, str] = {x: x for x in items}
        self.members: dict[str, set[str]] = {x: {x} for x in items}

    def find(self, x: str) -> str:
        parent = self.parent
        root = x
        while parent[root] != root:
            root = parent[root]
        while parent[x] != root:
            parent[x], x = root, parent[x]
        return root

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if rb < ra:                      # deterministic root: the smaller path
            ra, rb = rb, ra
        self.parent[rb] = ra
        self.members[ra] |= self.members.pop(rb)


def crop_differs(v, scale_tol: float = CROP_SCALE_TOL) -> bool:
    """True when the two files frame the scene differently (crop or rescale)."""
    return v.extent in ("a", "b") or abs(float(v.scale or 1.0) - 1.0) > scale_tol


def _pair_key(a: str, b: str) -> tuple[str, str]:
    return (a, b) if a <= b else (b, a)


def _gid(members) -> str:
    h = hashlib.blake2b("\n".join(sorted(members)).encode("utf-8"), digest_size=6)
    return "g" + h.hexdigest()


def _detail(f) -> float | None:
    """resid1 of a member, or None when it was never measured (not "degraded")."""
    q = (f.extra or {}).get("quality") or {}
    if q.get("resid1") in (None, ""):
        return None
    return as_float(q, "resid1")


def _bpp(f) -> float:
    return as_float((f.extra or {}).get("quality") or {}, "bpp")


def _excluded(rel: str, exclude: tuple[str, ...]) -> bool:
    return any(P.is_under(rel, e) for e in exclude)


def _advert(rel: str, ad_rx: tuple) -> bool:
    """True for an advert/QR image: the local config names them by file-name regex."""
    name = P.name(rel)
    return any(rx.search(name) for rx in ad_rx)


def fingerprint_of(f) -> str:
    """Content fingerprint that survives a rename/move: ``<size>:<blake2b or ''>``."""
    if f is None:
        return ""
    h = f.hash if f.hash and not str(f.hash).startswith("ERROR") else ""
    return f"{f.size}:{h}"


def _reason(keeper_key: tuple, member_key: tuple) -> str:
    """The first criterion on which a member loses against the keeper."""
    for label, x, y in zip(RANK_LABELS, keeper_key, member_key):
        if x != y:
            return label
    return "tie"


def _why(v) -> str:
    if v.relation == "edit":
        return (f"edit: region differs (detail_corr={v.detail_corr}, "
                f"good_cells={v.good_cells}, diff_area={v.diff_area})")
    if v.relation == "error":
        return f"verification failed: {v.error}"
    return f"different frame or photograph (inliers={v.inliers}, p75_cell={v.p75_cell})"


def build_groups(cfg, cat, verdicts, stats: Counter | None = None, tiers=None) -> "PhotoGroups":
    """Group the catalog's images from verified pairs and exact hashes.

    ``verdicts`` is an iterable of ``(rel_a, rel_b, Verdict)``. Every catalog image that
    is not in an excluded folder and is not an advert image appears in the result, one
    group each unless evidence merged them. ``stats`` (when given) receives the counts
    the command reports. ``tiers`` (optional, a :class:`shashin.tiers.Tiers`) breaks exact
    metric ties between folders U > D > C.

    The returned :class:`PhotoGroups` carries the round-2 facts on its fields
    ``confirm`` (group ids for review), ``ranked_by`` (rel -> first losing criterion),
    ``fingerprint`` (rel -> content fingerprint) and ``conflicts`` (refused unions as
    ``{a, b, relation, why}``); ``PhotoGroups.save`` writes them to ``groups.csv``,
    ``kept_apart.csv`` and ``kept_apart_conflicts.csv``.
    """
    stats = stats if stats is not None else Counter()
    photos_cfg = cfg.photos
    scale_tol = float(getattr(photos_cfg, "crop_scale_tol", CROP_SCALE_TOL))
    detail_ratio = float(getattr(photos_cfg, "detail_ratio", DETAIL_RATIO))
    exclude = tuple(P.rel(e) for e in (cfg.exclude or ()) if e and str(e).strip())
    ad_rx = tuple(getattr(cfg, "ad_rx", ()) or ())

    all_images = [f for f in cat if f.kind == "image"]
    imgs = [f for f in all_images
            if not _excluded(f.rel, exclude) and not _advert(f.rel, ad_rx)]
    imgs.sort(key=lambda f: f.rel)
    by_rel = {f.rel: f for f in imgs}
    pixels = {f.rel: f.pixels for f in imgs}
    stats["images"] = len(imgs)
    stats["excluded_images"] = sum(1 for f in all_images
                                   if _excluded(f.rel, exclude))
    stats["advert_images"] = sum(1 for f in all_images
                                 if not _excluded(f.rel, exclude) and _advert(f.rel, ad_rx))

    # ---- pass 1: classify the verdicts into union edges and cannot-link pairs
    kept: dict[tuple[str, str], dict] = {}
    cantlink: dict[tuple[str, str], str] = {}      # sorted pair -> relation
    crop_pairs: list[tuple[str, str]] = []         # (fuller, tighter), merged or not
    equal_pairs: list[tuple[str, str]] = []        # same framing: rescale/re-encode
    union_edges: list[tuple[str, str, object]] = []  # accepted same evidence
    for rel_a, rel_b, v in verdicts:
        a, b = P.rel(rel_a), P.rel(rel_b)
        if _excluded(a, exclude) or _excluded(b, exclude):
            stats["excluded_pairs"] += 1
            continue
        if _advert(a, ad_rx) or _advert(b, ad_rx):
            stats["advert_pairs"] += 1
            continue
        if a not in by_rel or b not in by_rel:
            stats["missing_pair_members"] += 1
            continue
        if v.relation == "same":
            if crop_differs(v, scale_tol) and v.extent in ("a", "b"):
                fuller = a if v.extent == "a" else b
                tighter = b if fuller == a else a
                if pixels[fuller] < pixels[tighter]:
                    # the tighter crop carries more pixels: keep both photographs
                    x, y = _pair_key(a, b)
                    kept.setdefault((x, y), {
                        "a": x, "b": y, "relation": "same",
                        "why": (f"crop: {fuller} shows more scene but only "
                                f"{pixels[fuller]} px vs {pixels[tighter]} px, "
                                f"so the tighter frame may be its own composition")})
                    stats["crop_kept_apart"] += 1
                    cantlink[_pair_key(a, b)] = "crop"
                    continue
                crop_pairs.append((fuller, tighter))
            else:
                equal_pairs.append((a, b))
            union_edges.append((a, b, v))
        elif v.relation == "edit":
            x, y = _pair_key(a, b)
            kept.setdefault((x, y), {"a": x, "b": y, "relation": "edit", "why": _why(v)})
            stats["edit_kept_apart"] += 1
            cantlink[(x, y)] = "edit"
        elif v.relation == "different":
            x, y = _pair_key(a, b)
            kept.setdefault((x, y), {"a": x, "b": y, "relation": "different", "why": _why(v)})
            stats["different_kept_apart"] += 1
            cantlink[(x, y)] = "different"
        else:
            stats["error_pairs"] += 1

    # conflict index: member -> [(other member, relation of the kept-apart pair)]
    conflict_of: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for (x, y), relation in cantlink.items():
        conflict_of[x].append((y, relation))
        conflict_of[y].append((x, relation))

    uf = _UnionFind(by_rel)
    refused: list[dict] = []

    def blocked(x: str, y: str):
        """(member, other member, relation) of a kept-apart pair a union would join."""
        rx, ry = uf.find(x), uf.find(y)
        if rx == ry:
            return None
        sy = uf.members[ry]
        # sorted traversal: the reported blocking pair must not depend on set order
        for m in sorted(uf.members[rx]):
            for other, relation in sorted(conflict_of.get(m, ())):
                if other in sy:
                    return (m, other, relation)
        return None

    def refuse(x: str, y: str, block) -> None:
        m, other, relation = block
        x, y = _pair_key(x, y)
        refused.append({
            "a": x, "b": y, "relation": relation,
            "why": (f"would join the kept-apart {relation} pair "
                    f"{min(m, other)} | {max(m, other)}"),
        })
        stats["refused_unions"] += 1

    # ---- union 1: byte-identical files are the same photograph by definition
    by_hash: dict[str, list[str]] = defaultdict(list)
    for f in imgs:
        h = f.hash
        if h and not str(h).startswith("ERROR"):
            by_hash[h].append(f.rel)
    exact_groups = 0
    for h in sorted(by_hash):
        rels = sorted(by_hash[h])
        if len(rels) < 2:
            continue
        exact_groups += 1
        for x in rels[1:]:
            block = blocked(rels[0], x)
            if block:
                refuse(rels[0], x, block)
                continue
            uf.union(rels[0], x)
    stats["exact_groups"] = exact_groups

    # ---- union 2: verified `same` edges, strongest first (fixed, deterministic order)
    union_edges.sort(key=lambda t: (-(float(getattr(t[2], "good_cells", 0.0) or 0.0)), t[0], t[1]))
    same_edges = 0
    for a, b, v in union_edges:
        block = blocked(a, b)
        if block:
            refuse(a, b, block)
            continue
        uf.union(a, b)
        same_edges += 1
    stats["same_edges"] = same_edges

    # ---- P4: the crop rule is transitive. Same framing is one class; the tighter side
    # of a merged crop pair is a crop, and so is every member of a framing class that is
    # the tighter side of a merged crop pair (a re-encode of a crop is a crop too).
    frame = _UnionFind(by_rel)
    for a, b in equal_pairs:
        frame.union(a, b)
    direct_crop: set[str] = set()
    crop_classes: set[str] = set()
    framing_conflict_members: set[str] = set()
    framing_conflicts = 0
    for fuller, tighter in crop_pairs:
        direct_crop.add(tighter)
        cf, ct = frame.find(fuller), frame.find(tighter)
        if cf == ct:
            # two verdicts disagree about the framing of the same class; mark the pair
            # and ask for confirmation instead of silently choosing a side
            framing_conflicts += 1
            framing_conflict_members.update((fuller, tighter))
            continue
        crop_classes.add(ct)
    framing_losers = direct_crop | {r for r in by_rel if frame.find(r) in crop_classes}
    stats["cropped_members"] = len(framing_losers)
    stats["framing_conflicts"] = framing_conflicts

    # ---- group assembly and keeper ranking
    tier_of = (lambda folder: tiers.of(folder)) if tiers is not None else (lambda folder: "")
    members: dict[str, list[str]] = defaultdict(list)
    for f in imgs:
        members[uf.find(f.rel)].append(f.rel)

    pg = PhotoGroups()
    confirm: set[str] = set()
    ranked_by: dict[str, str] = {}
    truncated_members = 0
    for rels in members.values():
        rels = sorted(rels)
        gid = _gid(rels)
        detail = {r: _detail(by_rel[r]) for r in rels}
        measured = [d for d in detail.values() if d is not None]
        best = max(measured) if measured else 0.0
        floor = detail_ratio * best
        trunc = {r: bool(is_truncated(by_rel[r])) for r in rels}
        truncated_members += sum(1 for v in trunc.values() if v)

        def key(r: str, _best=best, _floor=floor):
            f = by_rel[r]
            d = detail[r]
            degraded = 1 if (_best > 0 and d is not None and d < _floor) else 0
            tier = TIER_RANK.get(tier_of(P.parent(r)), 0)
            return (1 if trunc[r] else 0,
                    1 if r in framing_losers else 0,
                    degraded, -f.pixels, -_bpp(f), -f.size, -tier, r)

        ordered = sorted(rels, key=key)
        keeper = ordered[0]
        pg.keeper[gid] = keeper
        for i, r in enumerate(ordered):
            pg.group_of[r] = gid
            pg.rank[r] = i
            ranked_by[r] = "keeper" if i == 0 else _reason(key(keeper), key(r))

        # P3/P6: a keeper choice that depends on a noisy detail verdict, on a bigger
        # member, or on a damaged file needs the user's confirmation; so does a group
        # whose framing evidence contradicts itself or where every member is a crop.
        near_gate = any(d is not None and best > 0
                        and NEAR_GATE[0] <= d / best < NEAR_GATE[1] for d in measured)
        bigger = pixels[keeper] < max(pixels[r] for r in rels)
        conflict = any(r in framing_conflict_members for r in rels)
        all_cropped = len(rels) > 1 and all(r in framing_losers for r in rels)
        if bigger or near_gate or conflict or all_cropped or any(trunc.values()):
            confirm.add(gid)

    pg.kept_apart = [kept[k] for k in sorted(kept)]
    pg.confirm = confirm
    pg.ranked_by = ranked_by
    pg.fingerprint = {f.rel: fingerprint_of(f) for f in imgs}
    pg.conflicts = sorted(refused, key=lambda r: (r["a"], r["b"]))
    stats["groups"] = len(members)
    stats["multi_groups"] = sum(1 for v in members.values() if len(v) > 1)
    stats["files_in_multi"] = sum(len(v) for v in members.values() if len(v) > 1)
    stats["confirm_groups"] = len(confirm)
    stats["truncated_members"] = truncated_members
    return pg
