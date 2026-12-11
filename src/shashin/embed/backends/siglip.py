"""SigLIP 2 image+text embeddings (contrastive image-text model).

Default checkpoint ``google/siglip2-base-patch16-384`` (public). Images use the
vision tower's projected pooler output, texts use the text tower's projected
pooler output, so image and text vectors live in the same space and can be
compared directly. 768-d for the base checkpoints.
"""
from __future__ import annotations

import numpy as np

from ..base import EmbeddingBackend, register
from ._common import l2_normalise, model_ref, size_summary, torch_device, torch_dtype


@register("siglip")
class SiglipBackend(EmbeddingBackend):
    """SigLIP 2 image and text towers (768-d, cosine)."""

    default_model = "google/siglip2-base-patch16-384"
    modalities = ("image", "text")
    dim = 0
    batch = 64

    def load(self) -> None:
        from transformers import AutoModel, AutoProcessor

        self.device = torch_device(self.cfg)
        self.dtype = torch_dtype(self.cfg, self.device, allow_float16=False)
        ref = model_ref(self.model_id)
        self.processor = AutoProcessor.from_pretrained(ref)
        self.model = AutoModel.from_pretrained(ref, dtype=self.dtype).to(self.device).eval()
        # The published base config is minimal and relies on class defaults, so
        # read the projection width defensively; the first batch corrects it.
        vision_cfg = getattr(self.model.config, "vision_config", None)
        self.dim = int(getattr(vision_cfg, "projection_dim", 0)
                       or getattr(vision_cfg, "hidden_size", 0) or 0)
        image_processor = getattr(self.processor, "image_processor", None)
        self.model_input = {
            "resize": size_summary(getattr(image_processor, "size", None)),
            "crop": size_summary(getattr(image_processor, "crop_size", None)),
        }

    def preprocess_size(self) -> int:
        return int(getattr(self.cfg.embed, "image_size", 0) or 448)

    def _pool(self, outputs) -> np.ndarray:
        pooled = getattr(outputs, "pooler_output", None)
        if pooled is None:  # some towers only expose the last hidden state
            pooled = outputs.last_hidden_state[:, 0]
        return pooled.float().cpu().numpy()

    def embed_images(self, images) -> np.ndarray:
        import torch

        if not self.dim:
            self.dim = 768
        out = np.zeros((len(images), self.dim), dtype=np.float32)
        with torch.inference_mode():
            for start in range(0, len(images), self.batch):
                part = list(images[start:start + self.batch])
                pixels = self.processor(images=part, return_tensors="pt")["pixel_values"]
                pixels = pixels.to(self.device, dtype=self.dtype)
                feats = self.model.get_image_features(pixel_values=pixels)
                arr = self._pool(feats)
                if self.dim != arr.shape[1]:
                    self.dim = int(arr.shape[1])
                out[start:start + len(part)] = arr
        return l2_normalise(out)

    def embed_texts(self, texts) -> np.ndarray:
        import torch

        if not self.dim:
            self.dim = 768
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        with torch.inference_mode():
            for start in range(0, len(texts), self.batch):
                part = list(texts[start:start + self.batch])
                tokens = self.processor(text=part, padding="max_length", truncation=True,
                                        max_length=64, return_tensors="pt")
                tokens = {k: v.to(self.device) for k, v in tokens.items()}
                feats = self.model.get_text_features(**tokens)
                arr = self._pool(feats)
                if self.dim != arr.shape[1]:
                    self.dim = int(arr.shape[1])
                out[start:start + len(part)] = arr
        return l2_normalise(out)
