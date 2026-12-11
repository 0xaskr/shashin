"""EmbeddingGemma 2 multimodal embeddings (768-d, MRL, task-steered texts).

The checkpoint ``google/embeddinggemma-2`` is public (Apache-2.0) and transformers
5.27 ships the architecture natively (``embedding_gemma2``), so no
sentence-transformers install is needed. The sentence-transformers pipeline in
the repo is Transformer -> mean Pooling -> Normalize with
``include_prompt = true``; we reproduce it directly:

* images: the processor turns one image into ~280 soft tokens wrapped in
  ``<boi>...</boi>``; the language model's last hidden states are mean-pooled over
  the attention mask and L2-normalised. No task prefix for images (model card).
* texts: the card's task prefix for clustering is prepended, then the same mean
  pooling (the prefix tokens are part of the pooled sequence, as
  ``include_prompt`` asks).
* precision: bfloat16 (CUDA) or float32. float16 is refused: the model's
  activation range exceeds fp16 and it silently returns NaN/degraded vectors.

Only the text and vision towers are loaded; the audio tower (300M params) is
dropped through ``audio_config = None``, which the model card recommends for
image+text use.
"""
from __future__ import annotations

import inspect

import numpy as np

from ..base import EmbeddingBackend, register
from ._common import l2_normalise, model_ref, torch_device, torch_dtype

# The model card's clustering prompt (prefixes apply to text only).
DEFAULT_TEXT_PROMPT = "task: clustering | query: "


@register("embeddinggemma2")
class EmbeddingGemma2Backend(EmbeddingBackend):
    """google/embeddinggemma-2 image+text embeddings, 768-d, bf16/fp32 only."""

    default_model = "google/embeddinggemma-2"
    modalities = ("image", "text")
    dim = 0
    batch = 32

    def load(self) -> None:
        from transformers import AutoConfig, AutoModel, AutoProcessor

        self.device = torch_device(self.cfg)
        # allow_float16=False is a model requirement, not a preference.
        self.dtype = torch_dtype(self.cfg, self.device, allow_float16=False)
        ref = model_ref(self.model_id)
        self.processor = AutoProcessor.from_pretrained(ref)
        config = None
        try:  # image+text only: skip the 300M-param audio tower
            config = AutoConfig.from_pretrained(ref)
            if getattr(config, "audio_config", None) is not None:
                config.audio_config = None
        except Exception:  # noqa: BLE001 - fall back to the full checkpoint
            config = None
        self.model = AutoModel.from_pretrained(ref, config=config, dtype=self.dtype).to(self.device).eval()
        self.dim = int(self.model.config.text_config.embedding_dim)
        image_processor = getattr(self.processor, "image_processor", None)
        self.model_input = {
            "soft_tokens": int(getattr(image_processor, "max_soft_tokens", 280) or 280),
            "patch": int(getattr(image_processor, "patch_size", 16) or 16),
            "pooling_kernel": int(getattr(image_processor, "pooling_kernel_size", 3) or 3),
            "aspect_preserving": True,
        }
        self.text_prompt = str(getattr(self.cfg.embed, "text_prompt", "") or DEFAULT_TEXT_PROMPT)
        self._unused = set()
        try:
            self._unused = set(self.processor.unused_input_names)
        except Exception:  # noqa: BLE001 - property may not exist in other versions
            pass
        self._forward_args = None
        try:
            self._forward_args = set(inspect.signature(self.model.forward).parameters)
        except (TypeError, ValueError):
            pass

    def preprocess_size(self) -> int:
        # The model resizes internally to a ~280-soft-token budget; 448 px keeps
        # JPEG draft decoding cheap without losing the image structure.
        return int(getattr(self.cfg.embed, "image_size", 0) or 448)

    # ------------------------------------------------------------------ plumbing
    def _prepare(self, inputs: dict) -> dict:
        """Keep model inputs, move them to the device and cast float tensors."""
        import torch

        keep = {}
        for key, value in inputs.items():
            if key in self._unused:
                continue
            if self._forward_args is not None and key not in self._forward_args:
                continue
            if torch.is_tensor(value):
                if value.is_floating_point():
                    value = value.to(self.device, dtype=self.dtype)
                else:
                    value = value.to(self.device)
            keep[key] = value
        return keep

    @staticmethod
    def _mean_pool(hidden_state, attention_mask) -> np.ndarray:
        import torch

        mask = attention_mask.to(torch.float32).unsqueeze(-1)
        pooled = (hidden_state.to(torch.float32) * mask).sum(1) / mask.sum(1).clamp(min=1.0)
        return pooled.cpu().numpy()

    def _embed_batch(self, inputs: dict) -> np.ndarray:
        import torch

        model_inputs = self._prepare(inputs)
        with torch.inference_mode():
            outputs = self.model(**model_inputs)
        return self._mean_pool(outputs.last_hidden_state, model_inputs["attention_mask"])

    # ------------------------------------------------------------------ public
    def embed_images(self, images) -> np.ndarray:
        out = np.zeros((len(images), self.dim), dtype=np.float32)
        with_mask = [[im] for im in images]  # one image per sample
        for start in range(0, len(images), self.batch):
            part = with_mask[start:start + self.batch]
            inputs = self.processor(images=part, return_tensors="pt")
            out[start:start + len(part)] = self._embed_batch(inputs)
        return l2_normalise(out)

    def embed_texts(self, texts) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for start in range(0, len(texts), self.batch):
            part = [self.text_prompt + str(t) for t in texts[start:start + self.batch]]
            inputs = self.processor(text=part, return_tensors="pt")
            out[start:start + len(part)] = self._embed_batch(inputs)
        return l2_normalise(out)
