"""Candidate photograph pairs from the SSCD embedding set.

SSCD cosine says "these two might be the same photograph"; geometric verification
in :mod:`shashin.photos.verify` decides whether they actually are. Cosine is used only
to keep the expensive ORB/RANSAC step to a few thousand pairs.

The threshold and the neighbour count come from the config (``photos.candidate_cosine``)
or, for an explicit run, from the caller. Pairs in excluded folders are dropped here,
so nothing excluded ever reaches verification.
"""
from __future__ import annotations

from .. import paths as P

DEFAULT_K = 50


def _excluded(rel: str, exclude: tuple[str, ...]) -> bool:
    return any(P.is_under(rel, e) for e in exclude)


def candidate_pairs(emb, threshold: float, k: int = DEFAULT_K, exclude=(),
                    device: str = "auto", **kw) -> list[tuple[str, str, float]]:
    """Unordered pairs ``(rel_a, rel_b, cosine)`` with cosine >= ``threshold``.

    ``emb`` is a :class:`shashin.embed.base.EmbeddingSet`; ``k`` is the per-file
    neighbour count. ``exclude`` holds library-relative folders whose files must never
    be paired. Extra keyword arguments go to :func:`shashin.index.pairs_above` (e.g.
    ``device='cpu'`` or ``block=...``).
    """
    from ..index import pairs_above

    ex = tuple(P.rel(e) for e in exclude if e and str(e).strip())
    raw = pairs_above(emb.vectors, threshold, k=k, ok=emb.ok, device=device, **kw)
    out: list[tuple[str, str, float]] = []
    for i, j, cos in raw:
        a, b = P.rel(emb.paths[i]), P.rel(emb.paths[j])
        if _excluded(a, ex) or _excluded(b, ex):
            continue
        out.append((a, b, float(cos)))
    return out
