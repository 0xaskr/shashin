"""agglo: average-linkage agglomerative clustering on a kNN connectivity graph.

The kNN graph (cosine >= ``min_similarity``) says which photographs may merge at all;
average linkage then stops merging at ``link_similarity`` cosine (distance threshold
``1 - link_similarity``), which is a bit stricter than the edge threshold so a set
does not absorb its neighbours through a chain of merely similar photographs.
The time gate is applied afterwards by ``constraints.finalize``: clusters are cut
where their capture days jump by more than ``max_day_gap``.
"""
from __future__ import annotations

import numpy as np

from ..base import register
from ._common import UnitClusterer, auto_link_similarity, knn_edges


@register("agglo")
class AgglomerativeClusterer(UnitClusterer):
    """sklearn AgglomerativeClustering (average linkage, cosine, kNN connectivity)."""

    options = {
        "link_similarity": 0.0,   # 0 = min_similarity + 0.10 (capped at 0.95)
        "mutual": False,          # mutual kNN connectivity
    }

    def labels(self, units):
        n = len(units)
        k = int(self.opt("knn"))
        min_sim = float(self.opt("min_similarity"))
        a, b, _ = knn_edges(units, k, min_sim, mutual=bool(self.opt("mutual")),
                            gap=None, device=str(self.opt("device")))
        if len(a) == 0:
            return np.full(n, -1, np.int64), None, {"edges": 0}
        from scipy.sparse import coo_matrix
        from sklearn.cluster import AgglomerativeClustering

        conn = coo_matrix((np.ones(len(a), np.float32), (a, b)), shape=(n, n)).tocsr()
        conn = conn + conn.T
        link = auto_link_similarity(float(self.opt("link_similarity")), min_sim)
        model = AgglomerativeClustering(n_clusters=None, distance_threshold=float(1.0 - link),
                                        metric="cosine", linkage="average",
                                        connectivity=conn)
        labels = model.fit_predict(units.vectors.astype(np.float32)).astype(np.int64)
        return labels, None, {"edges": int(len(a)), "link_similarity": round(link, 4)}
