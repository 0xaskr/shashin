"""Cheap baseline: a 16x16 grey thumbnail as a vector.

No model, no torch, no downloads: 256 grey levels are enough to tell light from
dark, indoor from outdoor, and to give the test-suite a backend that always
works. It is also a useful floor for the other backends: if a semantic model
does not beat this on same-set vs different-set pairs, something is wrong.
"""
from __future__ import annotations

import numpy as np
from PIL import Image

from ..base import EmbeddingBackend, register
from ._common import l2_normalise

_SIZE = 16


@register("pixels")
class PixelsBackend(EmbeddingBackend):
    """16x16 grey thumbnail, mean-centred then L2-normalised (dim 256)."""

    default_model = "grey-16"
    modalities = ("image",)
    dim = 0

    def load(self) -> None:
        self.dim = _SIZE * _SIZE
        self.model_input = {"thumbnail": [_SIZE, _SIZE], "greyscale": True}

    def preprocess_size(self) -> int:
        # 64 px is plenty for a 16 px thumbnail and keeps JPEG decoding cheap.
        return int(getattr(self.cfg.embed, "image_size", 0) or 64)

    def embed_images(self, images) -> np.ndarray:
        rows = np.zeros((len(images), self.dim or _SIZE * _SIZE), dtype=np.float32)
        for i, im in enumerate(images):
            thumb = im.convert("L").resize((_SIZE, _SIZE), Image.Resampling.BILINEAR)
            vec = np.asarray(thumb, dtype=np.float32).reshape(-1) / 255.0
            vec -= vec.mean()  # remove overall brightness, keep the pattern
            rows[i] = vec
        return l2_normalise(rows)
