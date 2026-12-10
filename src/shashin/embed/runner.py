"""Incremental batch embedding over the catalog.

One run turns every selected catalog image into a row of an ``EmbeddingSet``.
Runs are incremental: the per-row ``(size, mtime)`` stamp next to the set decides
which rows can be copied from the previous run, so re-running after adding a few
photos only decodes the new ones.

Image decoding happens in DataLoader workers (the expensive part), the model runs
in the calling process with ``torch.inference_mode``. Backends that need no torch
(``pixels``) still work on machines without it through a plain loop.
"""
from __future__ import annotations

import os
import re
import time

import numpy as np

from .. import paths as P
from ..catalog import Catalog, MediaFile
from ..config import Config
from ..embed.base import EmbeddingBackend, EmbeddingSet
from ..tiers import TierContext, Tiers
from .images import load_image

STAMPS_FILE = "stamps.npy"


# --------------------------------------------------------------------------- names
def _slug(model: str) -> str:
    """A short filesystem-friendly fragment for a model id or path."""
    text = str(model).strip().rstrip("/\\")
    if "/" in text or "\\" in text:
        text = re.split(r"[/\\]", text)[-1]
    text = re.sub(r"\.(pt|pth|bin|safetensors|ckpt)$", "", text, flags=re.I)
    text = re.sub(r"[^A-Za-z0-9._-]+", "-", text).strip("-._")
    return text


def default_name(backend: EmbeddingBackend) -> str:
    """The embedding-set name for a backend with its current model.

    The backend name alone when the default model is used; a model slug is
    appended for a non-default checkpoint (or a local file) so two models of the
    same backend never share cached rows.
    """
    model = str(backend.model_id or "")
    default = str(getattr(backend, "default_model", "") or "")
    name = backend.name
    if model and model != os.path.expanduser(default):
        slug = _slug(model)
        if slug:
            name = f"{name}-{slug}"
    if str(getattr(backend, "pooling", "") or "").lower() == "mean" and not name.endswith("-mean"):
        name += "-mean"
    return name


# --------------------------------------------------------------------------- stamps
def _stamp(cfg: Config, f: MediaFile) -> tuple[float, float]:
    """(size, mtime) of the file on disk; the catalog's when it cannot be stat'ed."""
    try:
        st = os.stat(cfg.lib.abs(f.rel))
        return (float(st.st_size), float(st.st_mtime))
    except OSError:
        return (float(f.size), float(f.mtime))


def _load_previous(folder: str, backend: EmbeddingBackend):
    """The previous set and its stamps, or (None, None) when it cannot be reused."""
    try:
        prev = EmbeddingSet.load(folder)
        stamps = np.load(os.path.join(folder, STAMPS_FILE))
    except Exception:  # noqa: BLE001 - no/invalid previous set just means a full run
        return None, None
    if prev.meta.get("backend") != backend.name or prev.meta.get("model") != backend.model_id:
        return None, None
    if not backend.dim or prev.vectors.shape[1] != backend.dim:
        return None, None
    if stamps.shape != (len(prev.paths), 2):
        return None, None
    return prev, stamps


# --------------------------------------------------------------------------- selection
def _select(cfg: Config, cat: Catalog, rels, limit) -> list[MediaFile]:
    if rels is not None:
        files = []
        for rel in rels:
            f = cat.get(rel)
            if f is not None and f.kind == "image":
                files.append(f)
        seen, unique = set(), []
        for f in files:  # keep caller order, drop duplicates
            if f.rel not in seen:
                seen.add(f.rel)
                unique.append(f)
        files = unique
    else:
        files = [f for f in cat if f.kind == "image"]
    if not files:
        return []
    tiers = Tiers(cfg, TierContext.from_catalog(cat))
    files = [f for f in files if not tiers.excluded(f.folder)]
    files.sort(key=lambda f: f.rel)
    if limit is not None:
        files = files[:max(0, int(limit))]
    return files


# --------------------------------------------------------------------------- decoding
class _ImageRows:
    """Map-style dataset: row index -> (row, RGB PIL image or None).

    Duck-typed on purpose (no torch import at module level); ``DataLoader`` only
    needs ``__len__`` and ``__getitem__``. The class is module-level so it can be
    pickled to worker processes under the forkserver start method.
    """

    def __init__(self, cfg: Config, items: list[tuple[str, int]], short_side: int):
        self.lib = cfg.lib
        self.items = items
        self.short_side = short_side

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int):
        rel, row = self.items[i]
        return row, load_image(self.lib.abs(rel), self.short_side)


def _identity(batch):
    """Collate function: keep the batch a plain list of (row, image) tuples."""
    return batch


def _embed_items(backend: EmbeddingBackend, cfg: Config, items, batch: int, workers: int,
                 progress, start_done: int, total: int):
    """Decode and embed ``items`` (list of (rel, row)); yields (row, ok, vector|None)."""
    torch = None
    try:
        import torch  # noqa: F401
    except Exception:  # noqa: BLE001 - pixels backend must work without torch
        torch = None
    short_side = backend.preprocess_size()
    done = start_done

    if torch is None or items == []:
        for chunk_start in range(0, len(items), max(1, batch)):
            part = items[chunk_start:chunk_start + max(1, batch)]
            imgs = [load_image(cfg.lib.abs(rel), short_side) for rel, _row in part]
            good = [(row, img) for (_rel, row), img in zip(part, imgs) if img is not None]
            if good:
                vecs = backend.embed_images([img for _row, img in good])
                for (row, _img), vec in zip(good, vecs):
                    yield row, True, np.asarray(vec, dtype=np.float32)
            for (_rel, row), img in zip(part, imgs):
                if img is None:
                    yield row, False, None
            done += len(part)
            if progress is not None:
                progress(done, total)
        return

    loader = torch.utils.data.DataLoader(
        _ImageRows(cfg, items, short_side),
        batch_size=max(1, batch), shuffle=False, num_workers=max(0, workers),
        collate_fn=_identity, pin_memory=False,
    )
    for batch_rows in loader:
        good, rows = [], []
        for row, img in batch_rows:
            if img is None:
                yield row, False, None
            else:
                good.append(img)
                rows.append(row)
        if good:
            vecs = backend.embed_images(good)
            for row, vec in zip(rows, vecs):
                yield row, True, np.asarray(vec, dtype=np.float32)
        done += len(batch_rows)
        if progress is not None:
            progress(done, total)


# --------------------------------------------------------------------------- saving
def _write_set(folder: str, backend: EmbeddingBackend, put: list[int], files, rows, ok,
               stamps, meta: dict) -> EmbeddingSet:
    """Save the rows listed in ``put`` (indices into ``files``) as an EmbeddingSet.

    The stamps file always has exactly one row per saved path, so a row that was
    never embedded cannot look finished to the next run.
    """
    dim = backend.dim
    if not dim:
        first = next((rows[i] for i in put if rows[i] is not None), None)
        dim = int(first.shape[0]) if first is not None else 0
    vectors = np.zeros((len(put), dim), dtype=np.float16)
    for k, i in enumerate(put):
        if rows[i] is not None:
            vectors[k] = rows[i].astype(np.float16)
    ok_arr = np.asarray([bool(ok[i]) for i in put], dtype=bool)
    es = EmbeddingSet(vectors, [files[i].rel for i in put], ok_arr, dict(meta))
    es.save(folder)
    np.save(os.path.join(folder, STAMPS_FILE),
            np.asarray(stamps, dtype=np.float64)[put].reshape(len(put), 2))
    return es


# --------------------------------------------------------------------------- run
def embed_catalog(cfg: Config, cat: Catalog, backend: EmbeddingBackend,
                  name: str | None = None, rels: list[str] | None = None,
                  limit: int | None = None, progress=None) -> EmbeddingSet:
    """Embed the selected catalog images with ``backend`` and save the set.

    ``name`` defaults to the backend name (plus a model slug for a non-default
    model). ``rels`` restricts the run to those relative paths; ``limit`` caps the
    selection after filtering. Rows whose ``(size, mtime)`` stamp is unchanged are
    copied from the previous run with the same name. Unreadable files become
    ``ok=False`` zero rows. ``progress(done, total)`` is called per batch.

    A full library is a 10-minute-plus job, so the set is checkpointed every
    ``cfg.embed.checkpoint`` newly embedded rows (default 2000, 0 disables). A
    checkpoint contains only finished rows and exactly their stamps, so rerunning
    the same command after a crash reuses them. If a DataLoader worker dies (the
    usual cause is the OS OOM killer), the run retries the remaining rows in a
    single process, so only the batch the worker was holding is lost; if it
    aborts anyway, it writes a checkpoint and raises ``RuntimeError`` naming it.
    """
    if not backend.dim:
        backend.load()
    set_name = name or default_name(backend)
    folder = EmbeddingSet.dir_for(cfg, set_name)
    files = _select(cfg, cat, rels, limit)
    total = len(files)
    stem = backend.describe()
    if total == 0:
        meta = dict(stem)
        meta.update({"name": set_name, "count": 0, "embedded": 0, "reused": 0, "failed": 0,
                     "seconds": 0.0, "partial": False})
        return EmbeddingSet(np.zeros((0, backend.dim), dtype=np.float16), [], np.zeros(0, dtype=bool), meta)

    t0 = time.time()
    prev, prev_stamps = _load_previous(folder, backend)
    prev_row = {rel: j for j, rel in enumerate(prev.paths)} if prev is not None else {}

    stamps = [_stamp(cfg, f) for f in files]
    rows: list[np.ndarray | None] = [None] * total
    ok = np.zeros(total, dtype=bool)
    finished = np.zeros(total, dtype=bool)
    todo: list[tuple[str, int]] = []
    reused = 0
    for i, f in enumerate(files):
        j = prev_row.get(f.rel)
        if j is not None and tuple(prev_stamps[j]) == stamps[i]:
            reused += 1
            finished[i] = True
            if prev.ok[j]:
                rows[i] = np.asarray(prev.vectors[j], dtype=np.float32)
                ok[i] = True
            continue  # known-bad rows stay ok=False without decoding again
        todo.append((f.rel, i))

    batch = int(getattr(cfg.embed, "batch", 64) or 64)
    workers = int(getattr(cfg.embed, "workers", 8) or 0)
    ckpt_every = int(getattr(cfg.embed, "checkpoint", 2000) or 0)
    embedded = 0

    def meta_for(count: int, partial: bool) -> dict:
        meta = dict(stem)
        meta.update({
            "name": set_name,
            "folder": folder,
            "count": count,
            "embedded": embedded,
            "reused": reused,
            "failed": int(sum(1 for i in range(total) if finished[i] and not ok[i])),
            "seconds": round(time.time() - t0, 2),
            "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "image_size": backend.preprocess_size(),
            "partial": partial,
        })
        if getattr(backend, "pooling", ""):
            meta["pooling"] = backend.pooling
        return meta

    def checkpoint() -> None:
        """Save every finished row; unfinished rows are simply absent."""
        put = [i for i in range(total) if finished[i]]
        if put:
            _write_set(folder, backend, put, files, rows, ok, stamps, meta_for(len(put), True))

    if progress is not None:
        progress(int(finished.sum()), total)

    # A dead worker costs only the batch it held: retry the rest in-process once.
    pending = todo
    workers_now = workers
    attempts = 0
    while True:
        attempts += 1
        start_done = int(finished.sum())
        try:
            for row, good, vec in _embed_items(backend, cfg, pending, batch, workers_now,
                                               progress, start_done, total):
                finished[row] = True
                embedded += 1
                if good and vec is not None:
                    rows[row] = vec
                    ok[row] = True
                if ckpt_every > 0 and embedded % ckpt_every == 0:
                    checkpoint()
            break
        except KeyboardInterrupt:
            checkpoint()
            raise
        except Exception as exc:  # noqa: BLE001 - report, keep the checkpoint, retry once
            checkpoint()
            remaining = [i for i in range(total) if not finished[i]]
            if attempts == 1 and workers_now > 0 and remaining:
                pending = [(files[i].rel, i) for i in remaining]
                workers_now = 0
                continue
            raise RuntimeError(
                f"embedding aborted after {int(finished.sum())}/{total} rows "
                f"({type(exc).__name__}: {exc}); finished rows are checkpointed in "
                f"'{folder}', rerun the same command to resume") from exc

    es = _write_set(folder, backend, list(range(total)), files, rows, ok, stamps,
                    meta_for(total, False))
    if progress is not None:
        progress(total, total)
    return es
