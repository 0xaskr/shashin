"""Helpers shared by the built-in clusterers.

Modules whose name starts with ``_`` are not imported by the plugin loader, so this
file registers nothing. ``UnitClusterer`` does the part of the contract that is the
same for every algorithm: build ``Units`` (exclusion + identity), run the
algorithm on them, then ``finalize`` (time cut, minimum size, stable ids).
"""
from __future__ import annotations

import abc
import time

import numpy as np

from ..base import Clusterer, Clustering
from ..constraints import Units, build_units, cluster_opt, finalize, time_compatible

# ClusterCfg keys every algorithm reads (defaults mirror shashin.config.ClusterCfg)
CORE_DEFAULTS: dict[str, object] = {"knn": 30, "min_similarity": 0.60, "min_cluster": 3,
                                    "max_day_gap": 2, "folder_prior": 0.05}
# extra keys read by the shared constraint code
COMMON_OPTIONS: dict[str, object] = {"device": "auto", "fake_time_span": 60.0, "fake_time_files": 10}


class UnitClusterer(Clusterer):
    """A clusterer that works on photograph units; subclasses implement ``labels``."""

    options: dict[str, object] = {}     # algorithm-specific [cluster] keys and their defaults

    def opt(self, key: str):
        if key in self.options:
            default = self.options[key]
        elif key in COMMON_OPTIONS:
            default = COMMON_OPTIONS[key]
        else:
            default = CORE_DEFAULTS[key]
        return cluster_opt(self.cfg, key, default)

    @classmethod
    def known_options(cls) -> dict[str, object]:
        return {**CORE_DEFAULTS, **COMMON_OPTIONS, **cls.options}

    def params(self) -> dict:
        return {k: self.opt(k) for k in [*CORE_DEFAULTS, *self.options]}

    def make_units(self, emb, catalog, photo_groups: dict[str, str] | None = None) -> Units:
        """Prepare the units; a clusterer may force its own must-link groups here."""
        return build_units(self.cfg, emb, catalog, photo_groups)

    def time_cut(self) -> bool:
        """Whether ``finalize`` cuts finished clusters at capture-day jumps."""
        return True

    def owner_join(self) -> dict:
        """Extra arguments for the owner-folder split's D/C part assignment (C1)."""
        return {}

    def fit(self, emb, catalog, photo_groups: dict[str, str] | None = None) -> Clustering:
        t0 = time.perf_counter()
        units = self.make_units(emb, catalog, photo_groups)
        cl = self.fit_units(units, catalog)
        cl.meta["seconds_units"] = round(time.perf_counter() - t0 - cl.meta.get("seconds", 0.0), 3)
        return cl

    def fit_units(self, units: Units, catalog=None) -> Clustering:
        """Cluster prepared units; lets a parameter sweep reuse units and their kNN."""
        t0 = time.perf_counter()
        labels, score, extra = self.labels(units)
        meta = {"algo": self.name, "params": self.params(), **units.meta, **extra}
        cl = finalize(self.cfg, units, labels, catalog, score, meta, time_cut=self.time_cut(),
                      owner_join=self.owner_join())
        cl.meta["seconds"] = round(time.perf_counter() - t0, 3)
        return cl

    @abc.abstractmethod
    def labels(self, units: Units) -> tuple[np.ndarray, np.ndarray | None, dict]:
        """Per-unit labels (-1 = noise), optional per-unit score, extra metadata."""


# ----------------------------------------------------------------- graphs
def knn_edges(units: Units, k: int, min_sim: float = -1.0, mutual: bool = False,
              gap: int | None = None, device: str = "auto"):
    """Undirected kNN edges (a < b) with exact float32 cosine, filtered and time-gated.

    Similarities are recomputed in float32 because the GPU kNN runs in float16; the
    graph is then the same whichever device found the neighbours.
    """
    n = len(units)
    empty = (np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0, np.float32))
    if n < 2 or k <= 0:
        return empty
    idx, _ = units.neighbours(k, device)
    rows = np.repeat(np.arange(n, dtype=np.int64), idx.shape[1])
    cols = idx.ravel().astype(np.int64)
    keep = cols >= 0
    rows, cols = rows[keep], cols[keep]
    if mutual:
        key = rows * n + cols
        m = np.isin(cols * n + rows, key)
        rows, cols = rows[m], cols[m]
    a, b = np.minimum(rows, cols), np.maximum(rows, cols)
    key = np.unique(a * n + b)
    a, b = key // n, key % n
    s = np.einsum("ij,ij->i", units.vectors[a], units.vectors[b]).astype(np.float32)
    keep = s >= min_sim
    if gap is not None:
        ok = time_compatible(units.day[a], units.day[b], gap)
        owner = getattr(units, "owner", None)
        if owner is not None:                      # C1: a U leaf folder is one set
            same_owner = (owner[a] >= 0) & (owner[a] == owner[b])
            ok = ok | same_owner
        keep &= ok
    if not keep.any():
        return empty
    return a[keep], b[keep], s[keep]


def components(n: int, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Connected-component label per node (scipy when present, else union-find)."""
    try:
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
    except ImportError:
        parent = np.arange(n)

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x
        for x, y in zip(a.tolist(), b.tolist()):
            rx, ry = find(x), find(y)
            if rx != ry:
                parent[max(rx, ry)] = min(rx, ry)
        roots = np.array([find(i) for i in range(n)])
        _, lab = np.unique(roots, return_inverse=True)
        return lab.astype(np.int64)
    g = coo_matrix((np.ones(len(a)), (a, b)), shape=(n, n))
    _, lab = connected_components(g, directed=False)
    return lab.astype(np.int64)


def auto_link_similarity(cfg_value: float, min_similarity: float) -> float:
    """``link_similarity`` 0 means "a little stricter than the edge threshold"."""
    if cfg_value and cfg_value > 0:
        return float(cfg_value)
    return float(min(0.95, min_similarity + 0.10))
