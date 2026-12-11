"""graph: similarity graph from kNN, then community detection.

The graph is built from ``shashin.index.knn``: the k nearest neighbours above
``min_similarity``. Edges between photographs shot more than ``max_day_gap`` days
apart are dropped (a set is one shoot), and an edge between two photographs in the
same folder gets ``folder_prior`` added to its weight (folder evidence is weak but
free). Communities are found by Leiden (``igraph`` + ``leidenalg``), else Louvain
(``networkx``), else a numpy/scipy fallback: connected components with big components
split by average-linkage cosine distance. The fixed seed plus the stable relabelling
in ``constraints.finalize`` make the result deterministic.
"""
from __future__ import annotations

import numpy as np

from ..base import register
from ._common import UnitClusterer, auto_link_similarity, components, knn_edges

MAX_SPLIT = 4000      # fallback: average linkage on at most this many nodes at once


@register("graph")
class GraphClusterer(UnitClusterer):
    """kNN graph + Leiden/Louvain/component communities."""

    options = {
        "mutual": True,           # keep only edges that are in both rows' kNN lists
        "resolution": 1.0,        # Leiden/Louvain resolution: higher = smaller sets
        "link_similarity": 0.0,   # fallback split threshold; 0 = a bit above min_similarity
        "community": "auto",      # auto | leiden | louvain | components (tests, no deps)
        "max_comm_size": 0,       # Leiden: cap a community (0 = no cap)
        "seed": 0,
        "split_max_size": 4000,   # fallback: split components bigger than this
        # C1: the owner's one-folder-one-set rule. Each U leaf folder becomes one unit
        # (its main day keeps the day gate for D/C edges); ``holdout`` hides a seeded
        # fraction of each folder from that must-link so the result can be judged on
        # images that were not forced in (see evaluate --holdout).
        "owner_must_link": False,
        "holdout": 0.0,
        "holdout_seed": 0,
        # how a D/C unit joins one of the owner parts when a cluster mixes folders:
        # identity partner first, else top-k mean cosine to the part; noise when the best
        # mean is below owner_join_min_similarity (the model's same-folder p25) and the
        # margin over the second part is below owner_join_margin
        "owner_join_min_similarity": 0.0,
        "owner_join_margin": 0.01,
        "owner_join_k": 10,
    }

    def make_units(self, emb, catalog, photo_groups: dict[str, str] | None = None):
        """Build units; with ``owner_must_link`` one owner leaf folder = one set.

        Every unit made only of images from one owner leaf folder is marked with that
        folder id: the day gate exempts pairs inside the folder and ``finalize`` does
        not cut the folder apart, so a multi-shoot folder stays one set. The day stays
        the image's own, so scattered D/C copies still match their user photograph by
        time and the identity check stays honest. ``holdout`` keeps a seeded share of
        each folder unmarked, so those images cluster like D/C images and can be
        scored on their own.
        """
        from ..constraints import build_units, holdout_split, owner_leaf_folders
        if not bool(self.opt("owner_must_link")):
            return build_units(self.cfg, emb, catalog, photo_groups)
        folders = owner_leaf_folders(self.cfg, catalog)
        fraction = float(self.opt("holdout"))
        seed = int(self.opt("holdout_seed"))
        held = holdout_split(folders, fraction, seed) if fraction > 0 else {}
        held_all = set().union(*held.values()) if held else set()
        owner_of_rel = {r: fid for fid, (folder, rels) in enumerate(sorted(folders.items()))
                        for r in rels if r not in held_all}
        units = build_units(self.cfg, emb, catalog, photo_groups, owner_of_rel=owner_of_rel)
        clustered = set(units.rels)
        units.meta.update({
            "owner_must_link": True,
            "must_link_folders": len(folders),
            "must_link_images": sum(1 for r in owner_of_rel if r in clustered),
            "holdout": fraction,
            "holdout_seed": seed,
            "holdout_images": len(held_all & clustered),
        })
        return units

    def time_cut(self) -> bool:
        """Owner folders are not cut at capture-day jumps; clusters mixing owner folders
        are separated by ``constraints.split_by_owner`` instead."""
        return not bool(self.opt("owner_must_link"))

    def owner_join(self) -> dict:
        """Part assignment for D/C units of a split cluster (identity, then top-k cosine)."""
        if not bool(self.opt("owner_must_link")):
            return {}
        return {"min_similarity": float(self.opt("owner_join_min_similarity")),
                "margin": float(self.opt("owner_join_margin")),
                "k": int(self.opt("owner_join_k"))}

    def labels(self, units):
        n = len(units)
        k = int(self.opt("knn"))
        min_sim = float(self.opt("min_similarity"))
        gap = int(self.opt("max_day_gap"))
        a, b, s = knn_edges(units, k, min_sim, mutual=bool(self.opt("mutual")),
                            gap=gap, device=str(self.opt("device")))
        info: dict = {"edges": int(len(a)), "community": ""}
        if len(a) == 0:
            return np.full(n, -1, np.int64), None, info
        w = np.maximum(s.astype(np.float64), 0.0)
        w[units.same_folder(a, b)] += float(self.opt("folder_prior"))
        labels, info["community"] = self._communities(units, a, b, w)
        return labels, None, info

    # ------------------------------------------------------------- detectors
    def _communities(self, units, a: np.ndarray, b: np.ndarray, w: np.ndarray):
        mode = str(self.opt("community"))
        if mode in ("auto", "leiden"):
            labels = self._leiden(len(units), a, b, w)
            if labels is not None:
                return labels, "leiden"
            if mode == "leiden":
                raise RuntimeError("community='leiden' needs the optional packages igraph "
                                   "and leidenalg")
        if mode in ("auto", "louvain"):
            labels = self._louvain(len(units), a, b, w)
            if labels is not None:
                return labels, "louvain"
            if mode == "louvain":
                raise RuntimeError("community='louvain' needs the optional package networkx")
        return self._fallback(units, a, b), "fallback"

    def _leiden(self, n: int, a, b, w) -> np.ndarray | None:
        try:                                   # optional dependency, keep it lazy
            import igraph as ig
            import leidenalg
        except ImportError:
            return None
        g = ig.Graph(n=n, edges=np.column_stack([a, b]).tolist())
        kw: dict = {"weights": w.tolist(),
                    "resolution_parameter": float(self.opt("resolution")),
                    "seed": int(self.opt("seed"))}
        cap = int(self.opt("max_comm_size"))
        if cap > 0:
            kw["max_comm_size"] = cap
        part = leidenalg.find_partition(g, leidenalg.RBConfigurationVertexPartition, **kw)
        return np.asarray(part.membership, np.int64)

    def _louvain(self, n: int, a, b, w) -> np.ndarray | None:
        try:
            import networkx as nx
        except ImportError:
            return None
        g = nx.Graph()
        g.add_nodes_from(range(n))
        g.add_weighted_edges_from(zip(a.tolist(), b.tolist(), w.tolist()))
        comms = nx.community.louvain_communities(
            g, weight="weight", resolution=float(self.opt("resolution")),
            seed=int(self.opt("seed")))
        labels = np.full(n, -1, np.int64)
        for i, comm in enumerate(comms):
            labels[np.fromiter(comm, np.int64, len(comm))] = i
        return labels

    def _fallback(self, units, a, b) -> np.ndarray:
        """Connected components; big ones split by average-linkage cosine distance."""
        n = len(units)
        labels = components(n, a, b)
        cap = int(self.opt("split_max_size")) or MAX_SPLIT
        link = auto_link_similarity(float(self.opt("link_similarity")), float(self.opt("min_similarity")))
        threshold = 1.0 - link
        nxt = int(labels.max(initial=-1)) + 1
        for c in range(nxt):
            idx = np.nonzero(labels == c)[0]
            if len(idx) <= cap or len(idx) > 4 * MAX_SPLIT:
                continue                     # small enough, or too big to link pairwise
            from scipy.cluster.hierarchy import fcluster, linkage
            sub = np.ascontiguousarray(units.vectors[idx].astype(np.float64))
            z = linkage(sub, method="average", metric="cosine")
            sub_lab = fcluster(z, t=max(threshold, 1e-6), criterion="distance").astype(np.int64)
            k = int(sub_lab.max())
            if k <= 1:
                continue
            labels[idx] = nxt + sub_lab - 1
            nxt += k
        return labels
