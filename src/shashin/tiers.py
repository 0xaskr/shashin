"""Folder tiers.

U  user folder: named by the owner (``coser/角色_作品/服装``). Highest-priority target.
D  download: named by the publisher (size/count tags, NO.xxx, "coser - set").
C  collection: a dump of several sets (合集, Part 1, "N套", monthly subscriptions),
   or anything inside one. Collections are sources only, never targets.
X  excluded by config (e.g. a folder of AI-generated images): never touched.

The first path component is the coser. Below it a leaf that names a dump is C and
everything inside a C folder is C. A leaf with strong download markers is D; with
only weak markers it is D at coser level but U inside a user folder ("角色\\093 内衣"
is the owner's outfit subfolder numbered after the publisher).

Weak dump words ("订阅", "等级") also appear in single-set titles, so they count
only when the folder has no per-set tag and is structurally multi-set or holds set
subfolders; pass that knowledge in through ``TierContext``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

from . import paths as P
from .config import Config

U, D, C, X = "U", "D", "C", "X"
RANK = {U: 3, D: 2, C: 1, X: 0}


@dataclass
class TierContext:
    top_folders: set[str] = field(default_factory=set)       # first-level names (cosers)
    multi_set: set[str] = field(default_factory=set)         # folders known to hold several sets
    parents: set[str] = field(default_factory=set)           # folders with media-holding subfolders

    @classmethod
    def load(cls, cfg: Config, cat) -> "TierContext":
        """Context from the catalog plus ``<workdir>/multi_set_dirs.txt`` when present."""
        import os
        ms: set[str] = set()
        p = os.path.join(cfg.work, "multi_set_dirs.txt")
        if os.path.exists(p):
            with open(p, encoding="utf-8") as f:
                ms = {P.rel(x) for x in f.read().splitlines() if x.strip()}
        return cls.from_catalog(cat, ms)

    @classmethod
    def from_catalog(cls, cat, multi_set: set[str] | None = None) -> "TierContext":
        folders = cat.folders()
        tops = {P.parts(f)[0] for f in folders if f}
        parents = set()
        for d in cat.by_folder:
            parents.update(P.ancestors(d + "/x")[:-1] if d else [])
        return cls(top_folders=tops, multi_set=set(multi_set or ()), parents=parents)


class Tiers:
    def __init__(self, cfg: Config, ctx: TierContext):
        self.cfg, self.ctx, self.rx = cfg, ctx, cfg.rx
        self._excluded = [P.key(x) for x in cfg.exclude]
        self.of = lru_cache(maxsize=None)(self._of)

    # ------------------------------------------------------------- predicates
    def excluded(self, folder: str) -> bool:
        k = P.key(folder)
        return any(k == x or k.startswith(x + "/") for x in self._excluded)

    def is_collection_leaf(self, leaf: str, folder: str = "") -> bool:
        r = self.rx
        if r["not_dump"].search(leaf):
            return False
        if r["collection_strong"].search(leaf):
            return True
        if r["collection_weak"].search(leaf) and not r["set_tag"].search(leaf):
            return (not folder) or folder in self.ctx.multi_set or folder in self.ctx.parents
        return False

    def extends_coser(self, top: str) -> bool:
        """'coserX_some set' at top level names a set of the existing coser 'coserX'."""
        low = top.casefold()
        for t in self.ctx.top_folders:
            tl = t.casefold()
            if tl != low and len(tl) >= 4 and low.startswith(tl) and low[len(tl)] in " _-[(":
                return True
        return False

    # ------------------------------------------------------------- tier
    def _of(self, folder: str) -> str:
        folder = P.rel(folder)
        if not folder:
            return U
        if self.excluded(folder):
            return X
        ps = P.parts(folder)
        r = self.rx
        if len(ps) == 1:
            top = ps[0]
            if self.is_collection_leaf(top, folder):
                return C
            # weak markers are not used here: a coser folder may carry the
            # coser's own name, which is a weak marker one level down
            if r["download_strong"].search(top) or r["download_top"].search(top) \
                    or self.extends_coser(top):
                return D
            return U
        par = self.of(P.parent(folder))
        leaf = ps[-1]
        if par == X:
            return X
        if par == U and r["user_marker"].search(leaf):
            return U
        if par == C or self.is_collection_leaf(leaf, folder):
            return C
        if r["download_strong"].search(leaf):
            return D
        if par == D:
            return D
        if r["download_weak"].search(leaf):
            return U if (len(ps) > 2 and par == U) else D
        return U

    def coser(self, folder: str) -> str:
        ps = P.parts(folder)
        return ps[0] if ps else ""


def missing_excludes(cfg: Config, cat) -> list[str]:
    """Configured ``exclude`` entries that name no folder of the catalog.

    An entry with a typo excludes nothing and would let a plan touch the folder it
    was meant to protect, so commands that plan or apply must stop on any result.
    """
    folders = {P.key(f) for f in cat.folders()}
    return [e for e in cfg.exclude if P.key(e) not in folders]


def require_excludes(cfg: Config, cat) -> None:
    """Raise ``ValueError`` when an ``exclude`` entry matches no catalog folder."""
    bad = missing_excludes(cfg, cat)
    if bad:
        raise ValueError(f"config: exclude entries match no folder: {bad!r}")
