"""SSCD copy-detection descriptor backend (torchscript, 512-d).

SSCD (Pizzi et al. 2022) is trained for near-duplicate retrieval under crop,
resize and re-encode, so its vectors are the best of the built-ins for "same
photograph, different version". The backend is a straight port of the earlier
``tools/embed_sscd.py`` script: short side 288, centre crop 288, ImageNet
normalisation, fp16 autocast on CUDA.

The model is a TorchScript file named in ``cfg.photos.sscd_model``; ``--model``
overrides it. Nothing is downloaded.
"""
from __future__ import annotations

import os

import numpy as np
from PIL import Image

from ..base import EmbeddingBackend, register
from ._common import l2_normalise, torch_device, torch_dtype

_SIDE = 288
# SSCD was trained with ImageNet normalisation.
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)


@register("sscd")
class SscdBackend(EmbeddingBackend):
    """TorchScript SSCD descriptor, 512 dimensions, 288 px input."""

    default_model = "~/shashin-env/models/sscd_disc_mixup.torchscript.pt"
    modalities = ("image",)
    dim = 0
    batch = 64

    @property
    def model_id(self) -> str:
        mid = str(getattr(self.cfg.embed, "model", "") or "")
        return os.path.expanduser(mid or self.cfg.photos.sscd_model)

    def load(self) -> None:
        import torch

        path = self.model_id
        if not os.path.isfile(path):
            raise FileNotFoundError(
                f"sscd model not found: {path} (config: photos.sscd_model, or pass --model)")
        self.device = torch_device(self.cfg)
        dtype = torch_dtype(self.cfg, self.device, allow_float16=True)
        self._torch = torch
        import warnings

        with warnings.catch_warnings():
            # torch.jit is deprecated in Python 3.14 but still the SSCD format.
            warnings.filterwarnings("ignore", message=".*torch.jit.load.*", category=FutureWarning)
            self._model = torch.jit.load(path, map_location=self.device).eval()
        # fp16 autocast is what the model was tuned for on CUDA; bfloat16 also works.
        self._autocast = None
        if str(self.device).startswith("cuda") and dtype in (torch.float16, torch.bfloat16):
            self._autocast = dtype
        self.dim = 512
        self.model_input = {"short_side": _SIDE, "centre_crop": [_SIDE, _SIDE],
                            "normalisation": "imagenet"}

    def preprocess_size(self) -> int:
        return _SIDE

    def _tensor(self, images):
        batch = np.zeros((len(images), 3, _SIDE, _SIDE), dtype=np.float32)
        for i, im in enumerate(images):
            w, h = im.size
            scale = _SIDE / min(w, h)
            nw, nh = max(_SIDE, int(round(w * scale))), max(_SIDE, int(round(h * scale)))
            im = im.resize((nw, nh), Image.Resampling.BILINEAR)
            left, top = (nw - _SIDE) // 2, (nh - _SIDE) // 2
            im = im.crop((left, top, left + _SIDE, top + _SIDE))
            arr = np.asarray(im, dtype=np.float32).copy() / 255.0
            chw = arr.transpose(2, 0, 1)  # HWC -> CHW before the per-channel mean/std
            batch[i] = (chw - _MEAN) / _STD
        return self._torch.from_numpy(batch)

    def embed_images(self, images) -> np.ndarray:
        torch = self._torch
        out = np.zeros((len(images), self.dim), dtype=np.float32)
        with torch.inference_mode():
            for start in range(0, len(images), self.batch):
                part = list(images[start:start + self.batch])
                x = self._tensor(part).to(self.device)
                if self._autocast is not None:
                    with torch.autocast(device_type="cuda", dtype=self._autocast):
                        emb = self._model(x)
                else:
                    emb = self._model(x)
                emb = emb.reshape(emb.shape[0], -1).float()
                out[start:start + len(part)] = emb.cpu().numpy()
        return l2_normalise(out)
