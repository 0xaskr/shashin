"""DINOv2 vision embeddings (self-supervised, strong on visual similarity).

Default checkpoint ``facebook/dinov2-base`` (public, 768-d). The embedding is the
CLS token of the last layer; ``--model facebook/dinov2-base@mean`` (or a
``cfg.embed.pooling = "mean"`` key when the core config grows one) means "mean of
the patch tokens" instead. Patch mean often separates near-identical frames a
little better; CLS keeps more global scene information.
"""
from __future__ import annotations

import numpy as np

from ..base import EmbeddingBackend, register
from ._common import l2_normalise, model_ref, size_summary, torch_device, torch_dtype

_MEAN_SUFFIX = "@mean"


@register("dinov2")
class DinoV2Backend(EmbeddingBackend):
    """DINOv2 image tower; CLS token (or patch mean) of the last hidden state."""

    default_model = "facebook/dinov2-base"
    modalities = ("image",)
    dim = 0
    batch = 64

    @property
    def model_id(self) -> str:
        raw = str(getattr(self.cfg.embed, "model", "") or self.default_model)
        return raw[:-len(_MEAN_SUFFIX)] if raw.endswith(_MEAN_SUFFIX) else raw

    @property
    def pooling(self) -> str:
        """'cls' (default) or 'mean'; explicit config key wins over the @mean suffix."""
        explicit = str(getattr(self.cfg.embed, "pooling", "") or "").strip().lower()
        if explicit in ("cls", "mean"):
            return explicit
        raw = str(getattr(self.cfg.embed, "model", "") or "")
        return "mean" if raw.endswith(_MEAN_SUFFIX) else "cls"

    def load(self) -> None:
        from transformers import AutoImageProcessor, AutoModel

        self.device = torch_device(self.cfg)
        self.dtype = torch_dtype(self.cfg, self.device, allow_float16=False)
        ref = model_ref(self.model_id)
        self.processor = AutoImageProcessor.from_pretrained(ref)
        self.model = AutoModel.from_pretrained(ref, dtype=self.dtype).to(self.device).eval()
        self.dim = int(self.model.config.hidden_size)
        self._num_registers = int(getattr(self.model.config, "num_register_tokens", 0) or 0)
        self.model_input = {
            "resize": size_summary(getattr(self.processor, "size", None)),
            "crop": size_summary(getattr(self.processor, "crop_size", None)),
        }

    def preprocess_size(self) -> int:
        return int(getattr(self.cfg.embed, "image_size", 0) or 448)

    def embed_images(self, images) -> np.ndarray:
        import torch

        out = np.zeros((len(images), self.dim), dtype=np.float32)
        with torch.inference_mode():
            for start in range(0, len(images), self.batch):
                part = list(images[start:start + self.batch])
                pixels = self.processor(images=part, return_tensors="pt")["pixel_values"]
                pixels = pixels.to(self.device, dtype=self.dtype)
                hidden = self.model(pixel_values=pixels).last_hidden_state.float()
                if self.pooling == "mean":
                    pooled = hidden[:, 1 + self._num_registers:].mean(dim=1)
                else:
                    pooled = hidden[:, 0]
                out[start:start + len(part)] = pooled.cpu().numpy()
        return l2_normalise(out)
