"""Helpers shared by the built-in embedding backends.

The name starts with ``_`` so ``_plugins.import_all`` does not treat it as a
backend to register. Torch and transformers are imported inside functions, in
line with the project rule that importing ``shashin`` must not need them.
"""
from __future__ import annotations

import os

import numpy as np

# Pre-fetched model directories (see ``model_ref``). The root can be moved with
# $SHASHIN_MODEL_ROOT; it never appears in a backend's default model id.
MODEL_ROOT = os.path.expanduser(os.environ.get("SHASHIN_MODEL_ROOT", "~/shashin-env/models/hf"))


def model_ref(model_id: str) -> str:
    """Return a local snapshot directory for ``model_id`` when one exists.

    ``transformers`` accepts a local directory wherever it accepts a hub id, so
    this is transparent on a normal installation. On a machine where the hub
    client cannot transfer weights, the same checkpoints can be pre-fetched into
    ``$SHASHIN_MODEL_ROOT/<org>_<name>`` (or any local path passed as the model)
    and are used from there.
    """
    mid = str(model_id)
    path = os.path.expanduser(mid)
    if os.path.isdir(path):
        return path
    local = os.path.join(MODEL_ROOT, mid.replace("/", "_"))
    return local if os.path.isdir(local) else mid


def torch_device(cfg) -> str:
    """Resolve ``cfg.embed.device`` (auto | cuda | cuda:N | cpu) to a torch device."""
    import torch

    want = str(getattr(cfg.embed, "device", "auto") or "auto").strip()
    if want == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if want.startswith("cuda") and not torch.cuda.is_available():
        return "cpu"
    return want


_DTYPE_ALIASES = {
    "auto": "auto", "": "auto",
    "bf16": "bfloat16", "bfloat16": "bfloat16",
    "fp16": "float16", "float16": "float16", "half": "float16",
    "fp32": "float32", "float32": "float32", "float": "float32",
}


def torch_dtype(cfg, device: str, *, allow_float16: bool = True):
    """Resolve ``cfg.embed.dtype`` to a torch dtype.

    ``auto`` means bfloat16 on CUDA when the GPU supports it (fast, no NaN risk
    for these models) and float32 elsewhere. Backends pass
    ``allow_float16=False`` when the checkpoint must not run in fp16.
    """
    import torch

    raw = str(getattr(cfg.embed, "dtype", "auto") or "auto").strip().lower()
    name = _DTYPE_ALIASES.get(raw)
    if name is None:
        raise ValueError(f"config: unknown embed.dtype '{raw}' (auto | float32 | bfloat16 | float16)")
    if name == "auto":
        if str(device).startswith("cuda"):
            try:
                if torch.cuda.is_bf16_supported():
                    return torch.bfloat16
            except Exception:  # noqa: BLE001 - old drivers, just fall back
                pass
        return torch.float32
    if name == "float16" and not allow_float16:
        raise ValueError("this embedding backend must run in bfloat16 or float32, never float16")
    return getattr(torch, name)


def l2_normalise(rows) -> np.ndarray:
    """Row-wise L2 normalisation to float32; zero rows stay zero."""
    x = np.asarray(rows, dtype=np.float32)
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    return (x / np.maximum(norm, 1e-12)).astype(np.float32)


def chunks(seq, size: int):
    """Yield consecutive slices of at most ``size`` items (never empty)."""
    size = max(1, int(size))
    for i in range(0, len(seq), size):
        yield seq[i:i + size]


def size_summary(size) -> dict | None:
    """A plain JSON-able dict from a transformers size spec (``SizeDict`` etc.).

    ``None`` fields are dropped, so the result is small enough to sit in an
    embedding set's meta as "what the processor is configured to do".
    """
    if size is None:
        return None
    try:
        data = dict(size)
    except Exception:  # noqa: BLE001 - not every version uses a mapping
        data = {k: v for k, v in getattr(size, "__dict__", {}).items()}
    out = {str(k): v for k, v in data.items() if v is not None and not str(k).startswith("_")}
    return out or None

