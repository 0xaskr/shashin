"""Photograph groups: evidence-only union of files that show the same exposure.

Evidence comes from two sources and nothing else:

* **verified ``same`` pairs** from :mod:`shashin.photos.verify` (or the earlier scan's
  ``pairs_out.csv``): geometrically registered and detail-correlated;
* **byte-identical files** (equal ``MediaFile.hash``).

``edit`` and ``different`` pairs are never merged, nor are crop pairs whose tighter crop
carries more pixels than the fuller frame: that is plausibly a separate composition
published at higher resolution, so both are kept as photographs. Every kept-apart pair
is listed with its reason.

Inside a group the best version (keeper) is ranked by the earlier validated rule, in
this order:

1. not the smaller extent (a file judged a crop of another cannot win);
2. not degraded: ``resid1`` below ``photos.detail_ratio`` x the group's best ``resid1``
   is treated as upscaled/smoothed and demoted regardless of its pixel count;
3. more pixels, then higher ``bpp``, then a larger file.

Group ids are deterministic (``'g'`` + a short hash of the sorted member list), so a run
on the same evidence always writes the same ids.
"""
from __future__ import annotations

import hashlib
from collections import Counter, defaultdict

from .. import paths as P
from .base import PhotoGroups
from .quality import as_float

CROP_SCALE_TOL = 0.02
DETAIL_RATIO = 0.80


class _UnionFind:
    """Disjoint sets over library-relative paths."""

    def __init__(self, items):
        self.parent = {x: x for x in items}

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
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


def crop_differs(v, scale_tol: float = CROP_SCALE_TOL) -> bool:
    """True when the two files frame the scene differently (crop or rescale)."""
    return v.extent in ("a", "b") or abs(float(v.scale or 1.0) - 1.0) > scale_tol


def _gid(members) -> str:
    h = hashlib.blake2b("\n".join(sorted(members)).encode("utf-8"), digest_size=6)
    return "g" + h.hexdigest()


def _detail(f) -> float:
    return as_float((f.extra or {}).get("quality") or {}, "resid1")


def _bpp(f) -> float:
    return as_float((f.extra or {}).get("quality") or {}, "bpp")


def _excluded(rel: str, exclude: tuple[str, ...]) -> bool:
    return any(P.is_under(rel, e) for e in exclude)


def _why(v) -> str:
    if v.relation == "edit":
        return (f"edit: region differs (detail_corr={v.detail_corr}, "
                f"good_cells={v.good_cells}, diff_area={v.diff_area})")
    if v.relation == "error":
        return f"verification failed: {v.error}"
    return f"different frame or photograph (inliers={v.inliers}, p75_cell={v.p75_cell})"


def build_groups(cfg, cat, verdicts, stats: Counter | None = None) -> "PhotoGroups":
    """Group the catalog's images from verified pairs and exact hashes.

    ``verdicts`` is an iterable of ``(rel_a, rel_b, Verdict)``. All images that are not
    in an excluded folder appear in the result, one group each unless evidence merged
    them. ``stats`` (when given) receives the counts the command reports.
    """
    stats = stats if stats is not None else Counter()
    photos_cfg = cfg.photos
    scale_tol = float(getattr(photos_cfg, "crop_scale_tol", CROP_SCALE_TOL))
    detail_ratio = float(getattr(photos_cfg, "detail_ratio", DETAIL_RATIO))
    exclude = tuple(P.rel(e) for e in (cfg.exclude or ()) if e and str(e).strip())

    imgs = [f for f in cat if f.kind == "image" and not _excluded(f.rel, exclude)]
    imgs.sort(key=lambda f: f.rel)
    by_rel = {f.rel: f for f in imgs}
    pixels = {f.rel: f.pixels for f in imgs}
    uf = _UnionFind(by_rel)

    extent_loser: Counter = Counter()          # rel -> times judged the smaller extent
    kept: dict[tuple[str, str], dict] = {}
    same_edges = 0
    for rel_a, rel_b, v in verdicts:
        a, b = P.rel(rel_a), P.rel(rel_b)
        if _excluded(a, exclude) or _excluded(b, exclude):
            stats["excluded_pairs"] += 1
            continue
        if a not in by_rel or b not in by_rel:
            stats["missing_pair_members"] += 1
            continue
        if v.relation == "same":
            if crop_differs(v, scale_tol):
                fuller = a if v.extent == "a" else b if v.extent == "b" else None
                if fuller is not None:
                    tighter = b if fuller == a else a
                    if pixels[fuller] < pixels[tighter]:
                        # the tighter crop carries more pixels: keep both photographs
                        kept.setdefault((a, b), {
                            "a": a, "b": b, "relation": "same",
                            "why": (f"crop: {fuller} shows more scene but only "
                                    f"{pixels[fuller]} px vs {pixels[tighter]} px, "
                                    f"so the tighter frame may be its own composition")})
                        stats["crop_kept_apart"] += 1
                        continue
                    extent_loser[tighter] += 1
            uf.union(a, b)
            same_edges += 1
        elif v.relation == "edit":
            kept.setdefault((a, b), {"a": a, "b": b, "relation": "edit",
                                     "why": _why(v)})
            stats["edit_kept_apart"] += 1
        elif v.relation == "different":
            kept.setdefault((a, b), {"a": a, "b": b, "relation": "different",
                                     "why": _why(v)})
            stats["different_kept_apart"] += 1
        else:
            stats["error_pairs"] += 1
    stats["same_edges"] = same_edges

    # byte-identical files are the same photograph by definition
    by_hash: dict[str, list[str]] = defaultdict(list)
    for f in imgs:
        h = f.hash
        if h and not h.startswith("ERROR"):
            by_hash[h].append(f.rel)
    exact_groups = 0
    for h, rels in by_hash.items():
        if len(rels) < 2:
            continue
        exact_groups += 1
        rels = sorted(rels)
        for x in rels[1:]:
            uf.union(rels[0], x)
    stats["exact_groups"] = exact_groups

    members: dict[str, list[str]] = defaultdict(list)
    for f in imgs:
        members[uf.find(f.rel)].append(f.rel)

    pg = PhotoGroups()
    for rels in members.values():
        rels = sorted(rels)
        gid = _gid(rels)
        best_detail = max((_detail(by_rel[r]) for r in rels), default=0.0)
        floor = detail_ratio * best_detail

        def key(r: str, _best_detail=best_detail, _floor=floor):
            f = by_rel[r]
            degraded = 1 if (_best_detail > 0 and _detail(f) < _floor) else 0
            return (extent_loser.get(r, 0), degraded, -f.pixels, -_bpp(f), -f.size, r)

        ordered = sorted(rels, key=key)
        pg.keeper[gid] = ordered[0]
        for i, r in enumerate(ordered):
            pg.group_of[r] = gid
            pg.rank[r] = i
    pg.kept_apart = [kept[k] for k in sorted(kept)]
    stats["groups"] = len(members)
    stats["multi_groups"] = sum(1 for v in members.values() if len(v) > 1)
    stats["files_in_multi"] = sum(len(v) for v in members.values() if len(v) > 1)
    stats["images"] = len(imgs)
    return pg
