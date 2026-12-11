"""Fused embedding sets: L2-normalised concatenation of several image embeddings.

A single general embedding (DINOv2, SigLIP, EmbeddingGemma 2, ...) sees content in
its own way; concatenating two or three normalised vectors gives one vector that has
to satisfy all of them at once. Each component is L2-normalised on its own first, so
a 768-d and a 1024-d component contribute equally; the concatenation is normalised
again, so cosine similarity still means "looks alike in every component".

A fused set is a normal ``EmbeddingSet`` under ``<workdir>/embeddings/<name>/``;
every clusterer, evaluation and report works on it unchanged. ``meta`` keeps the
component names, their models and the weights, so a run is reproducible.
"""
from __future__ import annotations

import time
from typing import Sequence

import numpy as np

from ..embed.base import EmbeddingSet

DEFAULT_WEIGHTS = 1.0


def _row_index(es: EmbeddingSet) -> dict[str, int]:
    return {p: i for i, p in enumerate(es.paths)}


def _unit_rows(v: np.ndarray) -> np.ndarray:
    v = v.astype(np.float32)
    return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)


def fuse_sets(sets: Sequence[EmbeddingSet], name: str = "fused",
              weights: Sequence[float] | None = None) -> EmbeddingSet:
    """Fuse loaded embedding sets (pure: no disk access).

    Rows are aligned on the first set's paths; paths missing from any component are
    dropped and reported in ``meta["dropped"]``. A row is valid (``ok``) only when the
    row is valid in every component.
    """
    if not sets:
        raise ValueError("fuse_sets needs at least one embedding set")
    weights = [float(w) for w in (weights or [DEFAULT_WEIGHTS] * len(sets))]
    if len(weights) != len(sets):
        raise ValueError("one weight per embedding set")
    indexes = [_row_index(es) for es in sets]
    paths = [p for p in sets[0].paths if all(p in idx for idx in indexes)]
    if not paths:
        raise ValueError("the embedding sets share no paths")
    rows = [np.fromiter((idx[p] for p in paths), np.int64, len(paths)) for idx in indexes]
    blocks, ok = [], np.ones(len(paths), bool)
    for es, row, weight in zip(sets, rows, weights):
        blocks.append(_unit_rows(es.vectors[row]) * weight)
        ok &= es.ok[row].astype(bool)
    fused = _unit_rows(np.concatenate(blocks, axis=1))
    meta = {
        "backend": "fused",
        "model": "+".join(es.meta.get("model", es.meta.get("backend", "?")) for es in sets),
        "dim": int(fused.shape[1]),
        "components": [es.meta.get("backend", "?") for es in sets],
        "component_models": [es.meta.get("model", "") for es in sets],
        "weights": weights,
        "count": int(len(paths)),
        "dropped": int(len(sets[0].paths) - len(paths)),
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "name": name,
    }
    return EmbeddingSet(fused.astype(np.float16), paths, ok, meta)


def build_fused(cfg, names: Sequence[str], name: str,
                weights: Sequence[float] | None = None) -> EmbeddingSet:
    """Load the named sets, fuse them and save the result as ``<name>``.

    Partial or interrupted sets are refused (``embed.runner.load_complete``).
    """
    from ..embed.runner import load_complete
    sets = [load_complete(cfg, n) for n in names]
    fused = fuse_sets(sets, name=name, weights=weights)
    fused.save(EmbeddingSet.dir_for(cfg, name))
    return fused


def short_name(names: Sequence[str]) -> str:
    """``["dinov2", "siglip"]`` -> ``"ds"``: a short default set name."""
    initials = []
    for n in names:
        letter = n.strip()[:1].lower()
        if letter in initials:
            letter = n.strip()[:2].lower()
        initials.append(letter)
    return "".join(initials)
