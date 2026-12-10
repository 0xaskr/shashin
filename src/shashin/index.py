"""Cosine k-nearest neighbours over L2-normalised vectors.

Exact search by blocked matrix multiplication: 35k x 35k at 768-d is a few seconds
on a GPU and well under a minute on a CPU, so no approximate index is needed at
library scale. Rows that are not valid (``ok == False``) are never returned as
neighbours and get an all-(-1) row.
"""
from __future__ import annotations

import numpy as np


def _device(device: str) -> str:
    if device != "auto":
        return device
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "numpy"


def knn(vectors: np.ndarray, k: int, ok: np.ndarray | None = None, block: int = 4096,
        device: str = "auto", exclude_self: bool = True,
        queries: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Return (idx, sim), both (n_queries, k), sorted by similarity descending.

    vectors: (n, d) rows L2-normalised (float16 or float32).
    queries: optional (m, d); default = vectors themselves (then exclude_self applies).
    Missing neighbours (k > valid rows) are -1 with similarity -inf.
    """
    n = vectors.shape[0]
    self_query = queries is None
    q = vectors if self_query else queries
    m = q.shape[0]
    valid = np.ones(n, bool) if ok is None else ok.astype(bool)
    kk = min(k + (1 if (self_query and exclude_self) else 0), int(valid.sum()))
    idx_out = np.full((m, k), -1, np.int64)
    sim_out = np.full((m, k), -np.inf, np.float32)
    if kk <= 0 or m == 0:
        return idx_out, sim_out
    dev = _device(device)
    if dev == "numpy":
        base = vectors.astype(np.float32)
        base[~valid] = 0
        for s in range(0, m, block):
            e = min(m, s + block)
            sims = q[s:e].astype(np.float32) @ base.T
            sims[:, ~valid] = -np.inf
            if self_query and exclude_self:
                sims[np.arange(e - s), np.arange(s, e)] = -np.inf
            part = np.argpartition(-sims, kk - 1, axis=1)[:, :kk]
            ps = np.take_along_axis(sims, part, 1)
            order = np.argsort(-ps, axis=1)
            part, ps = np.take_along_axis(part, order, 1), np.take_along_axis(ps, order, 1)
            w = min(k, part.shape[1])
            idx_out[s:e, :w], sim_out[s:e, :w] = part[:, :w], ps[:, :w]
    else:
        import torch
        dt = torch.float16 if dev == "cuda" else torch.float32
        base = torch.from_numpy(np.ascontiguousarray(vectors)).to(dev, dt)
        vmask = torch.from_numpy(valid).to(dev)
        for s in range(0, m, block):
            e = min(m, s + block)
            qb = torch.from_numpy(np.ascontiguousarray(q[s:e])).to(dev, dt)
            sims = (qb @ base.T).float()
            sims[:, ~vmask] = float("-inf")
            if self_query and exclude_self:
                r = torch.arange(e - s, device=dev)
                sims[r, r + s] = float("-inf")
            ps, part = torch.topk(sims, kk, dim=1)
            w = min(k, kk)
            idx_out[s:e, :w] = part[:, :w].cpu().numpy()
            sim_out[s:e, :w] = ps[:, :w].cpu().numpy()
    if ok is not None and self_query:
        idx_out[~valid] = -1
        sim_out[~valid] = -np.inf
    # the extra column fetched for self-exclusion, and invalid rows, come back with
    # -inf similarity: they are not neighbours
    idx_out[~np.isfinite(sim_out)] = -1
    sim_out[idx_out < 0] = -np.inf
    return idx_out, sim_out


def pairs_above(vectors: np.ndarray, threshold: float, k: int = 50, ok: np.ndarray | None = None,
                **kw) -> list[tuple[int, int, float]]:
    """Unordered pairs (i < j) with cosine >= threshold among each row's top-k, sorted."""
    idx, sim = knn(vectors, k, ok=ok, **kw)
    out: dict[tuple[int, int], float] = {}
    for i in range(idx.shape[0]):
        for j, s in zip(idx[i], sim[i]):
            if j < 0 or s < threshold:
                break
            a, b = (i, int(j)) if i < j else (int(j), i)
            if out.get((a, b), -2.0) < s:
                out[(a, b)] = float(s)
    return sorted((a, b, s) for (a, b), s in out.items())
