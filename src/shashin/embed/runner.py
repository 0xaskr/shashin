"""Incremental batch embedding over the catalog.

One run turns every selected catalog image into a row of an ``EmbeddingSet``.

Incremental reuse is guarded by a *preprocessing key* (E2): backend, model, dim,
decode size, what the model actually sees, pooling and ``images.LOADER_VERSION``.
Rows are copied from a previous set only when that whole key matches.

A run over the whole library is long, so the runner is crash-safe (E4):
checkpoints go to ``<workdir>/embeddings/<name>.partial/`` in an atomically
swapped directory, and only a completed run is renamed to ``<name>``. Consumers
must load through :func:`load_complete`, which refuses a partial set or a set
with an unfinished rerun next to it.

A subset run (``--folder``/``--limit``/explicit ``rels``) without an explicit
name never replaces the full set (E1): if a complete set exists under the
default name, the subset rows are merged into it and every other row is kept;
if not, the subset is written to a derived name and marked ``partial``.

Rows that cannot be decoded are recorded in ``failed.json`` with a reason and a
try count (E3). They are retried on every run; only a decode failure seen twice
is permanent. ``MemoryError`` and OS I/O errors are not swallowed by the loader,
so they reach the runner's retry/abort path instead of becoming fake rows.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import time

import numpy as np

from .. import paths as P
from ..catalog import Catalog, MediaFile
from ..config import Config
from ..embed.base import EmbeddingBackend, EmbeddingSet
from ..tiers import TierContext, Tiers
from .images import LOADER_VERSION, load_image

STAMPS_FILE = "stamps.npy"
FAILED_FILE = "failed.json"
PARTIAL_SUFFIX = ".partial"
#: A row that failed to decode this many times is treated as permanently broken.
PERMANENT_TRIES = 2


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


def subset_name(backend: EmbeddingBackend, rels, limit) -> str:
    """Deterministic name for a subset run that has no complete set to merge into."""
    base = default_name(backend)
    if rels is not None:
        digest = hashlib.blake2b(
            "\n".join(sorted(P.rel(r) for r in rels)).encode("utf-8"),
            digest_size=8).hexdigest()
        return f"{base}-subset-{digest[:8]}"
    return f"{base}-limit{int(limit)}"


# --------------------------------------------------------------------------- stamps / failures
def _stamp(cfg: Config, f: MediaFile) -> tuple[float, float]:
    """(size, mtime) of the file on disk; the catalog's when it cannot be stat'ed."""
    try:
        st = os.stat(cfg.lib.abs(f.rel))
        return (float(st.st_size), float(st.st_mtime))
    except OSError:
        return (float(f.size), float(f.mtime))


def _read_failed(folder: str) -> dict:
    """rel -> {"reason": str, "tries": int} written next to the stamps."""
    try:
        with open(os.path.join(folder, FAILED_FILE), encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except Exception:  # noqa: BLE001 - no/invalid file means "no known failures"
        return {}


def _write_failed(folder: str, failed: dict) -> None:
    with open(os.path.join(folder, FAILED_FILE), "w", encoding="utf-8") as f:
        json.dump(failed, f, ensure_ascii=False, indent=1)


# --------------------------------------------------------------------------- preprocessing key
def preprocess_key(backend: EmbeddingBackend) -> dict:
    """Everything that changes a row's vector. Reuse is valid only on equality."""
    return {
        "backend": backend.name,
        "model": str(backend.model_id),
        "dim": int(backend.dim),
        "decode_size": int(backend.preprocess_size()),
        "image_size": getattr(backend, "model_input", None) or int(backend.preprocess_size()),
        "pooling": str(getattr(backend, "pooling", "") or ""),
        "loader": LOADER_VERSION,
    }


def _prev_matches(prev_meta: dict, key: dict) -> tuple[bool, bool]:
    """(compatible?, legacy?) for a previous set's meta against the current key.

    Sets written before the key existed are accepted when every fact they did
    record (backend, model, dim, decode size, pooling) matches; they were built
    by the loader that produced the current decode sizes. The run records
    ``legacy_reuse`` in its meta so such a mix is auditable.
    """
    stored = prev_meta.get("preprocess")
    if isinstance(stored, dict):
        return stored == key, False
    legacy = (
        prev_meta.get("backend") == key["backend"]
        and prev_meta.get("model") == key["model"]
        and int(prev_meta.get("dim") or 0) == key["dim"]
        and int(prev_meta.get("image_size") or 0) == key["decode_size"]
        and str(prev_meta.get("pooling") or "") == key["pooling"]
    )
    return legacy, legacy


class _Prev:
    """A previous set from which rows may be reused."""

    def __init__(self, folder, is_partial, es, stamps, failed, legacy):
        self.folder = folder
        self.is_partial = is_partial
        self.es = es
        self.stamps = stamps
        self.failed = failed
        self.legacy = legacy


def _read_previous(cfg: Config, backend: EmbeddingBackend, name: str) -> _Prev | None:
    """Load ``<name>.partial`` (a crashed run) or ``<name>``, if compatible."""
    key = preprocess_key(backend)
    final = EmbeddingSet.dir_for(cfg, name)
    partial = EmbeddingSet.dir_for(cfg, name + PARTIAL_SUFFIX)
    for folder, is_partial in ((partial, True), (final, False)):
        try:
            es = EmbeddingSet.load(folder)
            stamps = np.load(os.path.join(folder, STAMPS_FILE))
            if stamps.shape != (len(es.paths), 2):
                raise ValueError("stamps do not match the set")
        except Exception:  # noqa: BLE001 - missing or broken: nothing to reuse
            if is_partial and os.path.isdir(folder):
                shutil.rmtree(folder, ignore_errors=True)  # stale/corrupt checkpoint
            continue
        ok, legacy = _prev_matches(es.meta, key)
        if not ok:
            if is_partial:
                shutil.rmtree(folder, ignore_errors=True)
            continue
        return _Prev(folder, is_partial, es, stamps.astype(np.float64), _read_failed(folder), legacy)
    return None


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
    """Map-style dataset: row index -> (row, RGB PIL image or None, failure reason).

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
        failure: dict = {}
        img = load_image(self.lib.abs(rel), self.short_side, failure=failure)
        return row, img, str(failure.get("reason") or "")


def _identity(batch):
    """Collate function: keep the batch a plain list of (row, image, reason) tuples."""
    return batch


def _embed_items(backend: EmbeddingBackend, cfg: Config, items, batch: int, workers: int,
                 progress, start_done: int, total: int):
    """Decode and embed ``items`` (list of (rel, row)); yields (row, ok, vector, reason)."""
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
            imgs, reasons = [], []
            for rel, _row in part:
                failure: dict = {}
                imgs.append(load_image(cfg.lib.abs(rel), short_side, failure=failure))
                reasons.append(str(failure.get("reason") or ""))
            good = [(row, img) for (_rel, row), img in zip(part, imgs) if img is not None]
            if good:
                vecs = backend.embed_images([img for _row, img in good])
                for (row, _img), vec in zip(good, vecs):
                    yield row, True, np.asarray(vec, dtype=np.float32), ""
            for (_rel, row), img, reason in zip(part, imgs, reasons):
                if img is None:
                    yield row, False, None, reason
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
        for row, img, reason in batch_rows:
            if img is None:
                yield row, False, None, reason
            else:
                good.append(img)
                rows.append(row)
        if good:
            vecs = backend.embed_images(good)
            for row, vec in zip(rows, vecs):
                yield row, True, np.asarray(vec, dtype=np.float32), ""
        done += len(batch_rows)
        if progress is not None:
            progress(done, total)


# --------------------------------------------------------------------------- atomic saving
def _replace_dir(src: str, dst: str) -> None:
    """Swap a finished directory into place; the old one is removed afterwards."""
    if os.path.isdir(dst):
        old = f"{dst}.old-{os.getpid()}"
        shutil.rmtree(old, ignore_errors=True)
        os.replace(dst, old)  # dir -> new dir: same filesystem
        try:
            os.replace(src, dst)
        finally:
            shutil.rmtree(old, ignore_errors=True)
    else:
        os.replace(src, dst)


def _write_set(folder: str, backend: EmbeddingBackend, put: list[int], entries, rows, ok,
               stamps, failed: dict, meta: dict) -> EmbeddingSet:
    """Write the rows in ``put`` to ``folder`` atomically (temp dir, then swap).

    Stamps and ``failed.json`` are written inside the same temp directory, so a
    killed save cannot leave a set whose files disagree.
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
    es = EmbeddingSet(vectors, [entries[i]["rel"] for i in put], ok_arr, dict(meta))
    tmp = f"{folder}.tmp-{os.getpid()}"
    shutil.rmtree(tmp, ignore_errors=True)
    es.save(tmp)
    np.save(os.path.join(tmp, STAMPS_FILE),
            np.asarray(stamps, dtype=np.float64)[put].reshape(len(put), 2))
    _write_failed(tmp, failed)
    _replace_dir(tmp, folder)
    return es


def load_complete(cfg: Config, name: str) -> EmbeddingSet:
    """Load a finished embedding set, refusing partial or interrupted ones.

    This is the loader that ``cluster``, ``evaluate``, ``cluster.fuse`` and
    ``photos`` should use instead of ``EmbeddingSet.load(EmbeddingSet.dir_for(...))``.
    Raises ``ValueError`` when the set is marked partial or when an unfinished
    rerun (``<name>.partial``) exists next to it, and ``FileNotFoundError`` when
    there is no such set at all.
    """
    final = EmbeddingSet.dir_for(cfg, name)
    partial = EmbeddingSet.dir_for(cfg, name + PARTIAL_SUFFIX)
    es = EmbeddingSet.load(final)
    if es.meta.get("partial"):
        raise ValueError(
            f"embedding set '{name}' is partial ({es.meta.get('count')} rows); "
            f"rerun `shashin embed` to finish it")
    if os.path.isdir(partial):
        raise ValueError(
            f"embedding set '{name}' has an unfinished rerun in '{partial}'; "
            f"rerun `shashin embed` to finish it (or delete that folder)")
    return es


# --------------------------------------------------------------------------- run
def embed_catalog(cfg: Config, cat: Catalog, backend: EmbeddingBackend,
                  name: str | None = None, rels: list[str] | None = None,
                  limit: int | None = None, progress=None) -> EmbeddingSet:
    """Embed the selected catalog images with ``backend`` and save the set.

    ``name`` defaults to the backend name (plus a model slug for a non-default
    model). ``rels``/``limit`` select a subset; a subset run **without** ``name``
    never replaces a complete full set: rows are merged into it (all other rows
    kept), or, when no complete set exists, written to a derived name as a
    ``partial`` set. Rows are reused only when the preprocessing key and their
    ``(size, mtime)`` stamp both match. Unreadable files become ``ok=False``
    rows and are recorded in ``failed.json``; they are retried until a decode
    failure has been seen :data:`PERMANENT_TRIES` times. Checkpoints go to
    ``<name>.partial`` and completed runs are renamed to ``<name>`` atomically.
    """
    if not backend.dim:
        backend.load()
    base_name = name or default_name(backend)
    explicit = name is not None
    subset = rels is not None or limit is not None
    key = preprocess_key(backend)
    stem = backend.describe()

    # --- E1: decide which set this run writes to.
    derived = False
    merged = False
    if not subset or explicit:
        target_name = base_name
        prev = _read_previous(cfg, backend, target_name)
    else:
        prev = _read_previous(cfg, backend, base_name)
        complete = prev is not None and not prev.is_partial and not prev.es.meta.get("partial")
        if complete:
            target_name = base_name
            merged = True
        else:
            target_name = subset_name(backend, rels, limit)
            prev = _read_previous(cfg, backend, target_name)
            derived = True
    final_dir = EmbeddingSet.dir_for(cfg, target_name)
    partial_dir = EmbeddingSet.dir_for(cfg, target_name + PARTIAL_SUFFIX)
    # A resume from <name>.partial still produces a complete set; only a derived
    # subset name (or a merged legacy partial) is partial by nature (E1/E4).
    partial_meta = bool(derived) or bool(
        merged and prev is not None and prev.es.meta.get("partial"))

    selected = _select(cfg, cat, rels, limit)
    selected_by_rel = {f.rel: f for f in selected}
    prev_index = {rel: j for j, rel in enumerate(prev.es.paths)} if prev is not None else {}

    # --- row plan: subset merges keep every row of the existing set.
    if merged and prev is not None:
        union_rels = sorted(set(prev.es.paths) | set(selected_by_rel))
    else:
        union_rels = sorted(selected_by_rel)
    total = len(union_rels)
    if total == 0:
        meta = dict(stem)
        meta.update({"name": target_name, "count": 0, "embedded": 0, "reused": 0, "failed": 0,
                     "seconds": 0.0, "partial": partial_meta, "subset": subset,
                     "preprocess": key, "image_size": key["image_size"],
                     "decode_size": key["decode_size"]})
        return EmbeddingSet(np.zeros((0, backend.dim), dtype=np.float16), [], np.zeros(0, dtype=bool), meta)

    t0 = time.time()
    entries = [{"rel": rel, "file": selected_by_rel.get(rel), "prev": prev_index.get(rel)}
               for rel in union_rels]
    stamps: list[tuple[float, float]] = []
    rows: list[np.ndarray | None] = [None] * total
    ok = np.zeros(total, dtype=bool)
    finished = np.zeros(total, dtype=bool)
    base_tries = np.zeros(total, dtype=np.int64)
    fail_tries = np.zeros(total, dtype=np.int64)
    fail_reason: list[str] = [""] * total
    todo: list[tuple[str, int]] = []
    reused = 0
    for i, entry in enumerate(entries):
        f, j = entry["file"], entry["prev"]
        if f is not None:
            stamp = _stamp(cfg, f)
        elif j is not None:
            stamp = tuple(float(x) for x in prev.stamps[j])
        else:  # pragma: no cover - a union row always has one of the two
            stamp = (0.0, 0.0)
        stamps.append(stamp)
        if j is None:
            todo.append((entry["rel"], i))
            continue
        prev_ok = bool(prev.es.ok[j])
        same = tuple(float(x) for x in prev.stamps[j]) == stamp
        if f is None:  # a row kept only by the merge: it is already finished
            reused += 1
            finished[i] = True
            if prev_ok:
                ok[i] = True
                rows[i] = np.asarray(prev.es.vectors[j], dtype=np.float32)
            else:
                info = prev.failed.get(entry["rel"]) or {}
                base_tries[i] = int(info.get("tries") or 0)
                fail_tries[i] = base_tries[i]
                fail_reason[i] = str(info.get("reason") or "cannot decode")
            continue
        if same and prev_ok:
            reused += 1
            finished[i] = True
            ok[i] = True
            rows[i] = np.asarray(prev.es.vectors[j], dtype=np.float32)
            continue
        if same:  # a row that failed before: retry unless it is known-broken.
            info = prev.failed.get(entry["rel"]) or {}
            tries = int(info.get("tries") or 0)
            base_tries[i] = tries
            fail_tries[i] = tries
            fail_reason[i] = str(info.get("reason") or "")
            if tries >= PERMANENT_TRIES:
                reused += 1
                finished[i] = True  # keep the failed row, no decode attempt
                continue
        todo.append((entry["rel"], i))

    batch = int(getattr(cfg.embed, "batch", 64) or 64)
    workers = int(getattr(cfg.embed, "workers", 8) or 0)
    ckpt_every = int(getattr(cfg.embed, "checkpoint", 2000) or 0)
    embedded = 0

    def failed_map() -> dict:
        out = {}
        for i, entry in enumerate(entries):
            if finished[i] and not ok[i]:
                out[entry["rel"]] = {"reason": fail_reason[i] or "cannot decode",
                                     "tries": int(fail_tries[i]),
                                     "permanent": int(fail_tries[i]) >= PERMANENT_TRIES}
        return out

    def meta_for(count: int, partial: bool) -> dict:
        meta = dict(stem)
        meta.update({
            "name": target_name,
            "folder": final_dir,
            "count": count,
            "embedded": embedded,
            "reused": reused,
            "failed": int(sum(1 for i in range(total) if finished[i] and not ok[i])),
            "seconds": round(time.time() - t0, 2),
            "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "partial": partial,
            "subset": subset,
            "merged": merged,
            "derived_name": derived,
            "base_name": base_name,
            "preprocess": dict(key),
            "image_size": key["image_size"],
            "decode_size": key["decode_size"],
            "legacy_reuse": bool(prev is not None and prev.legacy),
        })
        if subset:
            meta["selection"] = {"limit": limit,
                                 "rels": len(rels) if rels is not None else None,
                                 "rows": len(selected)}
        return meta

    def checkpoint() -> None:
        put = [i for i in range(total) if finished[i]]
        if put:
            _write_set(partial_dir, backend, put, entries, rows, ok, stamps,
                       failed_map(), meta_for(len(put), True))

    if progress is not None:
        progress(int(finished.sum()), total)

    pending = todo
    workers_now = workers
    attempts = 0
    while True:
        attempts += 1
        start_done = int(finished.sum())
        try:
            for row, good, vec, reason in _embed_items(backend, cfg, pending, batch, workers_now,
                                                       progress, start_done, total):
                finished[row] = True
                embedded += 1
                if good and vec is not None:
                    rows[row] = vec
                    ok[row] = True
                else:
                    fail_tries[row] = base_tries[row] + 1
                    fail_reason[row] = reason or "cannot decode"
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
                pending = [(entries[i]["rel"], i) for i in remaining]
                workers_now = 0
                continue
            raise RuntimeError(
                f"embedding aborted after {int(finished.sum())}/{total} rows "
                f"({type(exc).__name__}: {exc}); finished rows are checkpointed in "
                f"'{partial_dir}', rerun the same command to resume") from exc

    es = _write_set(final_dir, backend, list(range(total)), entries, rows, ok, stamps,
                    failed_map(), meta_for(total, partial_meta))
    if os.path.isdir(partial_dir):
        shutil.rmtree(partial_dir, ignore_errors=True)  # the finished set superseded it
    if progress is not None:
        progress(total, total)
    return es
