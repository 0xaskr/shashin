"""Embedding backends and the on-disk embedding set.

A backend turns images (and, when it can, video frames or text) into L2-normalised
float vectors. Backends register themselves by name; ``get_backend(cfg)`` builds the
one named in ``cfg.embed.backend``. Heavy libraries are imported inside the backend,
never at module import.

An ``EmbeddingSet`` is the result of one run: a float16 matrix, the relative paths of
its rows, a validity mask, and metadata (backend, model, dims, settings). It is stored
under ``<workdir>/embeddings/<name>/`` as ``vectors.npy``, ``ok.npy``, ``paths.txt`` and
``meta.json``, and runs are incremental: files whose (size, mtime) did not change are
not embedded again.
"""
from __future__ import annotations

import abc
import json
import os
from dataclasses import dataclass, field
from typing import Callable, Iterable, Sequence

import numpy as np

from ..config import Config

_REGISTRY: dict[str, Callable[[Config], "EmbeddingBackend"]] = {}


def register(name: str):
    """Class decorator: ``@register("dinov2")``."""
    def deco(cls):
        _REGISTRY[name] = cls
        cls.name = name
        return cls
    return deco


def available() -> list[str]:
    _import_builtin()
    return sorted(_REGISTRY)


def get_backend(cfg: Config, name: str | None = None) -> "EmbeddingBackend":
    _import_builtin()
    n = name or cfg.embed.backend
    if n not in _REGISTRY:
        raise KeyError(f"unknown embedding backend '{n}'; available: {', '.join(sorted(_REGISTRY))}")
    return _REGISTRY[n](cfg)


def _import_builtin() -> None:
    # importing the modules runs their @register decorators
    from . import backends  # noqa: F401


class EmbeddingBackend(abc.ABC):
    """One embedding model. Subclasses set ``dim`` after ``load()``."""

    name: str = ""
    dim: int = 0
    modalities: tuple[str, ...] = ("image",)

    def __init__(self, cfg: Config):
        self.cfg = cfg

    @property
    def model_id(self) -> str:
        return self.cfg.embed.model or self.default_model

    default_model: str = ""

    @abc.abstractmethod
    def load(self) -> None:
        """Load weights (lazy imports here). Must set ``self.dim``."""

    @abc.abstractmethod
    def embed_images(self, images: Sequence["PIL.Image.Image"]) -> np.ndarray:  # noqa: F821
        """RGB PIL images -> (n, dim) float32, L2-normalised rows."""

    def embed_texts(self, texts: Sequence[str]) -> np.ndarray:
        raise NotImplementedError(f"backend '{self.name}' has no text tower")

    def preprocess_size(self) -> int:
        """Short side the loader should decode to (JPEG draft decoding)."""
        return self.cfg.embed.image_size or 448

    def describe(self) -> dict:
        return {"backend": self.name, "model": self.model_id, "dim": self.dim,
                "modalities": list(self.modalities)}


@dataclass
class EmbeddingSet:
    vectors: np.ndarray                  # (n, dim) float16, rows L2-normalised
    paths: list[str]                     # relative paths, row order
    ok: np.ndarray                       # (n,) bool, False = could not be read
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        assert self.vectors.shape[0] == len(self.paths) == self.ok.shape[0], "length mismatch"
        self._index = {p: i for i, p in enumerate(self.paths)}

    def __len__(self) -> int:
        return len(self.paths)

    def row(self, rel: str) -> int | None:
        return self._index.get(rel)

    def subset(self, rels: Iterable[str]) -> "EmbeddingSet":
        idx = [self._index[r] for r in rels if r in self._index]
        return EmbeddingSet(self.vectors[idx], [self.paths[i] for i in idx], self.ok[idx], dict(self.meta))

    def valid(self) -> "EmbeddingSet":
        return self.subset([p for p, k in zip(self.paths, self.ok) if k])

    # ------------------------------------------------------------- io
    @staticmethod
    def dir_for(cfg: Config, name: str) -> str:
        return os.path.join(cfg.work, "embeddings", name)

    def save(self, folder: str) -> None:
        os.makedirs(folder, exist_ok=True)
        np.save(os.path.join(folder, "vectors.npy"), self.vectors.astype(np.float16))
        np.save(os.path.join(folder, "ok.npy"), self.ok.astype(bool))
        with open(os.path.join(folder, "paths.txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(self.paths))
        with open(os.path.join(folder, "meta.json"), "w", encoding="utf-8") as f:
            json.dump(self.meta, f, ensure_ascii=False, indent=1)

    @classmethod
    def load(cls, folder: str) -> "EmbeddingSet":
        v = np.load(os.path.join(folder, "vectors.npy"))
        ok = np.load(os.path.join(folder, "ok.npy")).astype(bool)
        with open(os.path.join(folder, "paths.txt"), encoding="utf-8") as f:
            ps = [ln.rstrip("\n") for ln in f]
        if ps == [""]:
            ps = []
        meta = {}
        mp = os.path.join(folder, "meta.json")
        if os.path.exists(mp):
            with open(mp, encoding="utf-8") as f:
                meta = json.load(f)
        return cls(v, ps, ok, meta)
