"""Import the outputs of the earlier scan scripts into a catalog.

The earlier scripts (see docs/LEGACY.md) wrote CSV files keyed by absolute Windows
paths: an inventory with image size and EXIF, full-content hashes, per-image
quality metrics, and video metadata. ``import_legacy`` merges them into a catalog
built from a fresh read-only walk, so every file in the library is present (the
old inventory covered media only) and facts that are expensive to recompute are
reused.

Only files that exist now and whose size still matches get the old facts.
"""
from __future__ import annotations

import csv
import os
from collections import Counter

from .catalog import Catalog, scan
from .config import Config

QUALITY_KEYS = ("resid1", "resid2", "bpp", "real_scale", "jpeg_q", "blockiness", "hf_ratio")


def _rows(path: str):
    if not path or not os.path.exists(path):
        return
    with open(path, encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def _exif_time(s: str) -> str:
    """'2024:04:23 12:00:00' -> '2024-04-23 12:00:00' ('' when unusable)."""
    s = (s or "").strip()
    if len(s) < 19 or not s[:4].isdigit():
        return ""
    return s[:4] + "-" + s[5:7] + "-" + s[8:10] + " " + s[11:19]


def _int(s) -> int:
    try:
        return int(float(s))
    except (TypeError, ValueError):
        return 0


def multi_set_dirs(cfg: Config, legacy_dir: str) -> set[str]:
    """Folders the earlier structure analysis judged to hold several sets."""
    out = set()
    for r in _rows(os.path.join(legacy_dir, "out", "v2", "album_structure.csv")):
        if (r.get("verdict") or "").startswith("multi-set"):
            d = r["dir"]
            rel = cfg.lib.to_rel(d) if (":" in d[:3] or d.startswith("/")) else d.replace("\\", "/")
            if rel is not None:
                out.add(rel)
    return out


def import_sscd_embeddings(cfg: Config, legacy_dir: str, name: str = "sscd-legacy") -> tuple[str, Counter]:
    """Store the earlier SSCD run (out/clusters/sscd_*) as an EmbeddingSet.

    Rows are re-keyed to library-relative paths; rows outside the library are dropped.
    """
    import numpy as np

    from .embed.base import EmbeddingSet
    pre = os.path.join(legacy_dir, "out", "clusters", "sscd")
    v = np.load(pre + "_emb.npy")
    ok = np.load(pre + "_ok.npy").astype(bool)
    with open(pre + "_paths.txt", encoding="utf-8") as f:
        ps = [ln.rstrip("\n") for ln in f]
    stats: Counter = Counter()
    keep, rels = [], []
    for i, p in enumerate(ps):
        r = cfg.lib.to_rel(p)
        if r is None:
            stats["outside_library"] += 1
            continue
        keep.append(i)
        rels.append(r)
    es = EmbeddingSet(v[keep].astype(np.float16), rels, ok[keep],
                      {"backend": "sscd", "model": "sscd_disc_mixup", "dim": int(v.shape[1]),
                       "source": "legacy out/clusters", "resize": 288})
    out = EmbeddingSet.dir_for(cfg, name)
    es.save(out)
    stats["rows"] = len(rels)
    stats["failed"] = int((~es.ok).sum())
    return out, stats


def import_legacy(cfg: Config, legacy_dir: str, cat: Catalog | None = None) -> tuple[Catalog, Counter]:
    """legacy_dir: the old workspace (holding inventory.csv and out/)."""
    cat = cat or scan(cfg)
    lib = cfg.lib
    stats: Counter = Counter()

    def rel_of(p: str) -> str | None:
        if not p:
            return None
        r = lib.to_rel(p) if (":" in p[:3] or p.startswith("/")) else p.replace("\\", "/")
        return r

    out = os.path.join(legacy_dir, "out")
    for r in _rows(os.path.join(legacy_dir, "inventory.csv")):
        f = cat.get(rel_of(r["path"]) or "")
        if not f:
            stats["inventory_missing_now"] += 1
            continue
        if _int(r.get("size")) != f.size:
            stats["inventory_size_changed"] += 1
            continue
        f.width, f.height = _int(r.get("width")), _int(r.get("height"))
        f.taken = _exif_time(r.get("dt_orig") or "")
        f.camera = (r.get("model") or "").strip()
        for k in ("dhash", "phash", "frames", "orient", "make", "software", "dt", "dt_digit"):
            if r.get(k):
                f.extra[k] = r[k]
        stats["inventory"] += 1
    for r in _rows(os.path.join(out, "full_hash.csv")):
        f = cat.get(rel_of(r["path"]) or "")
        h = r.get("blake2b") or ""
        if f and h and not h.startswith("ERROR") and _int(r.get("size")) in (0, f.size):
            f.hash = h
            stats["hash"] += 1
    for r in _rows(os.path.join(out, "quality.csv")):
        f = cat.get(rel_of(r["path"]) or "")
        if not f:
            continue
        q = {k: r[k] for k in QUALITY_KEYS if r.get(k) not in (None, "")}
        if q:
            f.extra["quality"] = q
            stats["quality"] += 1
    for r in _rows(os.path.join(out, "v3", "video_meta.csv")):
        f = cat.get(rel_of(r["path"]) or "")
        if not f:
            continue
        try:
            f.duration = float(r.get("dur") or 0)
        except ValueError:
            pass
        f.width, f.height = _int(r.get("w")) or f.width, _int(r.get("h")) or f.height
        if r.get("ctime"):
            f.taken = f.taken or r["ctime"]
        if r.get("fp"):
            f.extra["mdat_fp"] = r["fp"]
            f.extra["mdat_bytes"] = _int(r.get("mdat"))
        stats["video_meta"] += 1
    for r in _rows(os.path.join(out, "format_audit.csv")):
        if r.get("mismatch"):
            f = cat.get(rel_of(r["path"]) or "")
            if f:
                f.extra["sniffed"] = r.get("sniffed", "")
                stats["format_mismatch"] += 1
    return cat, stats
