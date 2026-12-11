"""Shared synthetic fixtures for the builder / decide tests.

No real library names and no real data: every file is made up in memory and every
root points into a tmp directory.
"""
from __future__ import annotations

import re

from shashin.catalog import Catalog, MediaFile
from shashin.cluster.base import Clustering
from shashin.config import Config
from shashin.decide import Decider
from shashin.photos.base import PhotoGroups
from shashin.tiers import TierContext, Tiers

UF = "CoserA/Char_Work/Outfit"          # user folder
UF2 = "CoserA/OtherChar_Work"           # another user folder
DL = "CoserA/Set [30P-100MB]"           # download
DL2 = "CoserA/Set B [20P-80MB]"         # another download
CO = "CoserA/Big collection/x"          # inside a collection
CO2 = "CoserA/Big collection/y"         # another collection leaf
TOP = "CoserA - Stray Set [12P-40MB]"   # top-level download naming a coser
EX = "CoserA/AI art"                    # configured as excluded


def make_cfg(tmp_path, exclude=(), ad_patterns=()):
    return Config(library=str(tmp_path / "lib"), quarantine=str(tmp_path / "quar"),
                  workdir=str(tmp_path / "work"), exclude=list(exclude),
                  ad_patterns=list(ad_patterns))


def make_cat(cfg, rows):
    """``rows``: rel -> {size, hash, taken, width, height} (kind from the extension)."""
    files = []
    for rel, extra in rows.items():
        extra = dict(extra or {})
        files.append(MediaFile(
            rel=rel, kind=extra.get("kind") or cfg.kind_of(rel),
            size=int(extra.get("size", 1000)), hash=extra.get("hash", ""),
            taken=extra.get("taken", ""), width=int(extra.get("width", 1000)),
            height=int(extra.get("height", 1000)), mtime=0.0,
            duration=float(extra.get("duration", 0.0)),
            camera=extra.get("camera", "")))
    return Catalog(files)


def make_tiers(cfg, cat, multi_set=()):
    return Tiers(cfg, TierContext.from_catalog(cat, set(multi_set or ())))


def make_groups(spec: dict[str, list[str]]) -> PhotoGroups:
    """``{group id: [best, next, ...]}`` -> ranked PhotoGroups."""
    pg = PhotoGroups()
    for gid, rels in spec.items():
        for i, r in enumerate(rels):
            pg.group_of[r] = gid
            pg.rank[r] = i
        pg.keeper[gid] = rels[0]
    return pg


def make_clusters(spec: dict[int, list[str]], cat) -> Clustering:
    assign = {r: cid for cid, rels in spec.items() for r in rels}
    return Clustering.from_assign(assign, cat)


def natural_key(name: str):
    return [int(t) if t.isdigit() else t.casefold() for t in re.split(r"(\d+)", name)]


def order_fn(decision="ok", order=None, series=None):
    """A fake ``order.analyze``: deterministic verdict, no real capture-time gating."""

    def fn(names, meta):
        return {"order": list(order if order is not None else sorted(names, key=natural_key)),
                "decision": decision, "series": list(series or []), "decisions": [],
                "notes": [], "has_prefix": False, "index": {}}
    return fn


def decide(cat, tiers, groups=None, clusters=None, label=None):
    cl = make_clusters(clusters or {}, cat)
    return Decider(cat, tiers, groups, cl,
                   label_fn=(lambda rels: label)).decide()


def review_ctx(cfg, plan, cat, groups, tiers=None):
    from shashin.plan.review import ReviewContext
    meta = plan.meta or {}
    return ReviewContext.from_cfg(cfg, plan, catalog=cat, groups=groups,
                                  units=list(meta.get("units") or []),
                                  order=meta.get("order") or {},
                                  series=list(meta.get("series") or []))


def final_of(plan, cat, rel):
    from shashin.plan.simulate import simulate
    sim = simulate(plan, cat)
    return sim.final_of(rel), sim


def actions_of(plan, kind):
    return [a for a in plan.actions if a.kind == kind]


def ops_of(plan, kind):
    return [op for a in plan.actions if a.kind == kind for op in a.ops]


def rels_in(sim, area, folder=None):
    out = []
    for (src_area, origin), (dst_area, dst) in sim.final_all.items():
        if dst_area != area:
            continue
        if folder is not None and not (dst == folder or dst.startswith(folder + "/")):
            continue
        out.append(dst)
    return sorted(out)
