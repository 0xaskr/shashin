"""hdbscan: density clustering of the embedding space.

Own embeddings are L2-normalised, so euclidean distance on them is a monotone
function of cosine distance. Optionally PCA first (``pca`` dimensions) to make the
brute-force distance computation cheaper and less noisy.

This is the O(n^2)-in-distance algorithm of the three, so it is meant for the
benchmark sets and for medium libraries; ``max_points`` stops a run that would be too
slow instead of hanging. The time gate is applied afterwards by
``constraints.finalize`` (clusters are cut per day group).
"""
from __future__ import annotations

import numpy as np

from ..base import register
from ._common import UnitClusterer


@register("hdbscan")
class HDBSCANClusterer(UnitClusterer):
    """sklearn's HDBSCAN on (optionally PCA-reduced) unit vectors."""

    options = {
        "min_samples": 0,                  # 0 = min_cluster
        "pca": 0,                          # 0 = no PCA; e.g. 64-128 to speed up
        "cluster_selection_epsilon": 0.0,  # merge nearby clusters below this distance
        "max_points": 20000,               # 0 = no guard; else refuse bigger inputs
        "max_cluster_size": 0,             # 0 = unlimited
    }

    def labels(self, units):
        n = len(units)
        if n < 2:
            return np.full(n, -1, np.int64), None, {"hdbscan": True}
        limit = int(self.opt("max_points"))
        if limit and n > limit:
            raise ValueError(f"hdbscan is O(n^2): {n} units > max_points={limit}; "
                             f"raise max_points, use --set pca=64, or use the graph clusterer")
        from sklearn.cluster import HDBSCAN

        x = np.ascontiguousarray(units.vectors.astype(np.float32))
        pca_dim = int(self.opt("pca"))
        if 0 < pca_dim < x.shape[1]:
            from sklearn.decomposition import PCA
            x = PCA(n_components=pca_dim, random_state=0).fit_transform(x).astype(np.float32)
            x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
        min_cluster = int(self.opt("min_cluster"))
        min_samples = int(self.opt("min_samples")) or min_cluster
        cap = int(self.opt("max_cluster_size")) or None
        model = HDBSCAN(min_cluster_size=max(2, min_cluster), min_samples=max(1, min_samples),
                        cluster_selection_epsilon=float(self.opt("cluster_selection_epsilon")),
                        max_cluster_size=cap, metric="euclidean", copy=True)
        labels = model.fit_predict(x).astype(np.int64)
        prob = getattr(model, "probabilities_", None)
        score = np.asarray(prob, np.float32) if prob is not None else None
        return labels, score, {"hdbscan_noise": int((labels < 0).sum())}
