"""Quality metrics for version ranking (never trust the declared pixel count).

Why: the library contains files that report 4002x6000 while carrying the detail of a
~500px image (upscaled, then re-compressed at 0.45 bpp). Ranking candidates by
width*height picks those over a smaller lossless original, which is exactly backwards.

The core signal is a multi-scale round-trip residual. Downscale by 2^k and scale back
up, then measure how much the image changed::

    resid_k = rms(img - upscale(downscale(img, 2^-k))) / rms(gradient)

A natively sampled image loses real detail in that round trip, so resid_1 is large. An
already-upscaled image has no detail above its true Nyquist, so the round trip returns
almost the same pixels and resid_1 collapses.

Round 2 correction: the residual is normalised by the gradient energy of **both** axes
and the image is EXIF-transposed before the crop. The earlier validated script normalised
by the vertical gradient only, so the same pixels stored 90° rotated gave a resid1 ratio
down to 0.58 and identical content could be judged "degraded" by storage orientation.
Averaging both axes makes the metric orientation-invariant while keeping its scale.

Secondary signals: ``bpp`` (bits per pixel of the file), ``jpeg_q`` (estimated quality
from the quantisation tables), ``blockiness`` (JPEG 8x8 grid energy), ``hf_ratio``
(top-octave energy share), ``real_scale`` (lower bound on how much the file was
enlarged; 1.0 = not detected) and ``truncated`` (the file has no JPEG EOI / PNG IEND
marker, so it was cut short and must never win as the best version).
"""
from __future__ import annotations

import os
from collections import Counter

import numpy as np
from PIL import Image, ImageFile, ImageOps

from .. import paths as P

ImageFile.LOAD_TRUNCATED_IMAGES = True     # measure what is there; `truncated` reports it
Image.MAX_IMAGE_PIXELS = None

MAX_K = 3                 # probe 1/2, 1/4, 1/8
CROP = 1024               # working window (centre crop, multiple of 8)
RESID_THRESH = 0.30       # residual that marks where genuine detail stops
TAIL = 1 << 16            # bytes read at the end of a file to look for its end marker

# keys that live in MediaFile.extra["quality"] (same names as the earlier scan)
QUALITY_KEYS = ("resid1", "resid2", "bpp", "real_scale", "jpeg_q", "blockiness", "hf_ratio")

_STD_LUMA = np.array([
    16, 11, 10, 16, 24, 40, 51, 61,
    12, 12, 14, 19, 26, 58, 60, 55,
    14, 13, 16, 24, 40, 57, 69, 56,
    14, 17, 22, 29, 51, 87, 80, 62,
    18, 22, 37, 56, 68, 109, 103, 77,
    24, 35, 55, 64, 81, 104, 113, 92,
    49, 64, 78, 87, 103, 121, 120, 101,
    72, 92, 95, 98, 112, 100, 103, 99,
], dtype=np.float64)


def estimate_jpeg_quality(im) -> float:
    """JPEG quality from the luma quantisation table, 0 when the file is not JPEG."""
    q = getattr(im, "quantization", None)
    if not q:
        return 0.0
    tbl = np.asarray(q.get(0, []), dtype=np.float64)
    if tbl.size != 64:
        return 0.0
    scale = float(np.median(tbl / _STD_LUMA)) * 100.0
    if scale <= 0:
        return 0.0
    quality = (200.0 - scale) / 2.0 if scale >= 100 else 5000.0 / scale
    return max(0.0, min(100.0, quality))


def centre_crop(a: np.ndarray, n: int = CROP) -> np.ndarray:
    """Centre square window, size multiple of 8 so the JPEG grid stays aligned."""
    h, w = a.shape
    n = min(n, h, w)
    n -= n % 8
    if n <= 0:
        return a
    top, left = (h - n) // 2, (w - n) // 2
    return a[top:top + n, left:left + n]


def hf_ratio(a: np.ndarray, nb: int = 64) -> float:
    """Share of spectral energy above half Nyquist (ignoring the lowest 10%)."""
    n = a.shape[0]
    x = a.astype(np.float64)
    x -= x.mean()
    win = np.hanning(n)
    x = x * win[:, None] * win[None, :]
    f = np.fft.rfft2(x)
    p = f.real ** 2 + f.imag ** 2
    fy = np.fft.fftfreq(n)[:, None]
    fx = np.fft.rfftfreq(n)[None, :]
    r = np.sqrt(fy ** 2 + fx ** 2) / 0.5
    idx = np.clip((r * nb).astype(np.int32), 0, nb - 1)
    power = np.bincount(idx.ravel(), weights=p.ravel(), minlength=nb)
    count = np.bincount(idx.ravel(), minlength=nb)
    mean_power = np.where(count > 0, power / np.maximum(count, 1), 0.0)
    lo = int(0.1 * nb)
    denom = mean_power[lo:].sum()
    if denom <= 0:
        return 0.0
    return round(float(mean_power[int(0.5 * nb):].sum() / denom), 6)


def roundtrip_residuals(a: np.ndarray, max_k: int = MAX_K) -> list[float]:
    """resid_k for k = 1..max_k, normalised by the image's gradient energy.

    The denominator averages the energy of both gradient axes, so a lossless 90°
    rotation of the same pixels gives the same residual (review P3).
    """
    im = Image.fromarray(a)
    n = a.shape[0]
    base = a.astype(np.float64)
    gx = np.diff(base, axis=1)
    gy = np.diff(base, axis=0)
    denom = float(np.sqrt(((gx ** 2).mean() + (gy ** 2).mean()) / 2.0)) or 1.0
    out = []
    for k in range(1, max_k + 1):
        m = n >> k
        if m < 16:
            out.append(0.0)
            continue
        small = im.resize((m, m), Image.LANCZOS)
        back = np.asarray(small.resize((n, n), Image.LANCZOS), dtype=np.float64)
        out.append(round(float(np.sqrt(((base - back) ** 2).mean()) / denom), 5))
    return out


def real_scale_from_residuals(resids, thresh: float = RESID_THRESH) -> float:
    """Lower bound on the true sampling scale, from leading small residuals.

    JPEG noise inflates resid_1, so a 4x upscale can read as 2x. Treat the result as a
    lower bound on how much the file was enlarged, and compare candidates against each
    other rather than against an absolute threshold.
    """
    scale = 1.0
    for r in resids:
        if r >= thresh:
            break
        scale /= 2.0
    return scale


def blockiness(a: np.ndarray) -> float:
    """Energy on the JPEG 8x8 block boundaries over the energy elsewhere."""
    x = a.astype(np.float64)
    gx = np.abs(np.diff(x, axis=1))
    cols = np.arange(gx.shape[1])
    on, off = gx[:, (cols % 8) == 7], gx[:, (cols % 8) != 7]
    if off.size == 0 or off.mean() == 0:
        return 0.0
    return round(float(on.mean() / off.mean()), 4)


def truncation(path: str) -> int:
    """1 when a JPEG has no EOI marker or a PNG has no IEND marker (file cut short).

    The end marker is looked for in the last 64 KiB, so a missing marker means the
    encoder never finished (or the file was truncated in a download). Files whose
    signature is neither JPEG nor PNG are reported 0 (other formats are not checked).
    """
    try:
        with open(path, "rb") as fh:
            head = fh.read(8)
            fh.seek(0, 2)
            n = fh.tell()
            fh.seek(max(0, n - TAIL))
            tail = fh.read()
    except OSError:
        return 0                       # unreadable: `measure` records the decode error
    if head[:3] == b"\xff\xd8\xff":     # JPEG
        return 0 if b"\xff\xd9" in tail else 1
    if head[:8] == b"\x89PNG\r\n\x1a\n":
        return 0 if b"IEND" in tail else 1
    return 0


def is_truncated(f) -> bool:
    """The truncation fact of a catalog file (extra["truncated"] or the quality dict)."""
    if f is None:
        return False
    extra = f.extra or {}
    if extra.get("truncated"):
        return True
    return as_float(extra.get("quality") or {}, "truncated") > 0


def measure(path: str, crop: int = CROP, resid_thresh: float = RESID_THRESH) -> dict:
    """Measure one image file. Returns the quality keys plus size facts and ``error``."""
    row: dict = {k: "" for k in QUALITY_KEYS}
    row.update({"width": 0, "height": 0, "size": 0, "truncated": 0, "error": ""})
    row["truncated"] = truncation(path)
    try:
        st = os.stat(path)
    except OSError as e:
        row["error"] = f"{type(e).__name__}: {e}"
        return row
    row["size"] = st.st_size
    try:
        with Image.open(path) as im:
            w, h = im.size
            row["width"], row["height"] = w, h
            row["jpeg_q"] = round(estimate_jpeg_quality(im), 1)
            # native-resolution decode is mandatory: pre-scaling would delete the
            # high-frequency evidence these metrics depend on
            a_full = np.asarray(ImageOps.exif_transpose(im).convert("L"))
        a = centre_crop(a_full, crop)
        if a.size and a.shape[0] >= 64:
            res = roundtrip_residuals(a)
            row["resid1"], row["resid2"] = res[0], res[1] if len(res) > 1 else 0.0
            row["real_scale"] = real_scale_from_residuals(res, resid_thresh)
            row["hf_ratio"] = hf_ratio(a)
            row["blockiness"] = blockiness(a)
        row["bpp"] = round(st.st_size * 8 / max(1, w * h), 4)
    except Exception as e:  # noqa: BLE001 - one unreadable file must not stop the run
        row["error"] = f"{type(e).__name__}: {e}"[:200]
    return row


def quality_of(cat, rel: str) -> dict:
    """The measured quality dict of a catalog file, {} when it has none."""
    f = cat.get(rel) if cat is not None else None
    q = (f.extra or {}).get("quality") if f else None
    return q if isinstance(q, dict) else {}


def as_float(q: dict, key: str, default: float = 0.0) -> float:
    """Read a quality value as float; legacy values are strings, new ones numbers."""
    v = (q or {}).get(key)
    if v in (None, ""):
        return default
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def fill_quality(cfg, cat, rels, workers: int = 1, stats: Counter | None = None) -> Counter:
    """Measure quality for catalog images that do not have it yet.

    ``rels`` is any iterable of library-relative paths; files that are missing, not
    images, or already measured are skipped. Measurements are written into
    ``MediaFile.extra["quality"]`` (and width/height when the catalog lacked them);
    the caller decides whether to save the catalog.

    Decoding is I/O and NumPy bound, so the optional parallelism uses threads.
    """
    from concurrent.futures import ThreadPoolExecutor

    stats = stats if stats is not None else Counter()
    todo: list = []
    for rel in rels:
        rel = P.rel(rel)
        f = cat.get(rel)
        if f is None:
            stats["missing"] += 1
            continue
        if f.kind != "image":
            stats["not_image"] += 1
            continue
        if (f.extra or {}).get("quality"):
            stats["already"] += 1
            continue
        todo.append(f)
    if not todo:
        return stats

    def one(f):
        return f, measure(cfg.lib.abs(f.rel))

    rows = [one(f) for f in todo] if workers <= 1 else None
    if rows is None:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            rows = list(ex.map(one, todo))
    for f, row in rows:
        if row["error"]:
            stats["error"] += 1
            continue
        if not f.width or not f.height:
            f.width, f.height = int(row["width"] or 0), int(row["height"] or 0)
        f.extra["truncated"] = int(row.get("truncated") or 0)
        if row["truncated"]:
            stats["truncated"] += 1
        q = {k: row[k] for k in QUALITY_KEYS if row[k] not in (None, "")}
        if q:
            f.extra["quality"] = q
            stats["filled"] += 1
        else:
            stats["no_metrics"] += 1
    return stats


def fill_truncation(cfg, cat, rels, workers: int = 8, stats: Counter | None = None) -> Counter:
    """Record the truncation fact for catalog images that do not have it yet.

    Cheap (reads the last 64 KiB of each file, no decode). The fact is stored in
    ``MediaFile.extra["truncated"]`` (0 or 1); a truncated file must never be chosen as
    the keeper of a photograph. Returns ``checked``/``truncated``/``reused`` counts.
    """
    from concurrent.futures import ThreadPoolExecutor

    stats = stats if stats is not None else Counter()
    todo = []
    for rel in rels:
        f = cat.get(P.rel(rel))
        if f is None or f.kind != "image":
            continue
        if "truncated" in (f.extra or {}):
            stats["reused"] += 1
            continue
        todo.append(f)
    if not todo:
        return stats

    def one(f):
        return f, truncation(cfg.lib.abs(f.rel))

    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        rows = list(ex.map(one, todo))
    for f, bad in rows:
        f.extra["truncated"] = int(bad)
        stats["checked"] += 1
        stats["truncated"] += int(bad)
    return stats

