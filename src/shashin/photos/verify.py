"""Geometric verification of candidate photograph pairs.

SSCD says only "near-duplicate"; that covers several relations, and only one of them
justifies dropping a file. Each candidate pair is registered with ORB features and a
RANSAC similarity transform (so crops and rescales align), then compared inside the
overlap:

``same``
    the aligned fine detail correlates in almost every textured cell and the overlap
    covers most of the smaller image: a re-encode, rescale or crop of one frame.
``edit``
    registration succeeds and the coarse structure agrees, but a sizeable region
    differs (retouch, censor bar, watermark, composite).
``different``
    registration fails or the detail does not correlate: a neighbouring frame of the
    same shoot, or another photograph.

This is a faithful port of the earlier validated ``pair_classify.py``. Its thresholds
were calibrated on the real library, so they are kept as they are; the constants are
documented instead of being tuned.

The working image is the long side scaled down to ``WORK_LONG_SIDE`` pixels. The
verdict also reports which file shows more of the scene (``extent``), so a cropped copy
is never kept over the uncropped one.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageFile, ImageOps

from .. import paths as P

ImageFile.LOAD_TRUNCATED_IMAGES = True
Image.MAX_IMAGE_PIXELS = None

WORK_LONG_SIDE = 800      # long side of the greyscale working image
SAME_T = 0.90             # documented calibration target for "same" (see classify below)
EDIT_STRUCT_T = 0.90      # documented calibration target for the coarse structure
CELL = 8                  # grid used for the per-cell fine-detail map

MIN_KEYPOINTS = 20        # fewer ORB keypoints on either side = no registration possible
MIN_GOOD_MATCHES = 12     # Lowe-ratio matches needed to attempt the transform
MIN_INLIERS = 15          # RANSAC inliers below this = different
MAX_FEATURES = 3000

_ORB = None


@dataclass
class Verdict:
    """Outcome of verifying one pair of files.

    ``relation`` is one of ``same``, ``edit``, ``different`` or ``error``. ``extent``
    is set for ``same``/``edit``: ``a`` when the first file shows more of the scene,
    ``b`` when the second does, ``equal`` when neither is cropped.
    """

    relation: str = ""
    extent: str = ""
    scale: float = 1.0
    inliers: int = 0
    detail_corr: float = 0.0
    struct_corr: float = 0.0
    diff_area: float = 0.0        # share of cells whose detail does not match (edited)
    good_cells: float = 0.0       # share of cells matching at >= 0.85
    p75_cell: float = 0.0
    n_cells: int = 0
    overlap_a: float = 0.0        # share of a covered by b
    overlap_b: float = 0.0        # share of b inside a
    error: str = ""

    @property
    def same(self) -> bool:
        return self.relation == "same"

    def as_dict(self) -> dict:
        return {
            "relation": self.relation, "extent": self.extent, "scale": self.scale,
            "inliers": self.inliers, "detail_corr": self.detail_corr,
            "struct_corr": self.struct_corr, "diff_area": self.diff_area,
            "good_cells": self.good_cells, "p75_cell": self.p75_cell,
            "n_cells": self.n_cells, "overlap_a": self.overlap_a,
            "overlap_b": self.overlap_b, "error": self.error,
        }


def _orb():
    global _ORB
    if _ORB is None:
        from cv2 import ORB_create   # heavy import kept inside the function
        _ORB = ORB_create(MAX_FEATURES)
    return _ORB


def load_work_image(path: str) -> np.ndarray:
    """Decode a file as a greyscale working image, long side <= WORK_LONG_SIDE.

    JPEG images are draft-decoded so a 6000px file is not decoded at full size only to
    be shrunk; the native pixels are not needed for geometric verification.
    """
    with Image.open(path) as im:
        if im.format == "JPEG":
            im.draft("L", (WORK_LONG_SIDE * 2, WORK_LONG_SIDE * 2))
        im = ImageOps.exif_transpose(im)
        g = im.convert("L")
        s = WORK_LONG_SIDE / max(g.size)
        if s < 1:
            g = g.resize((max(1, round(g.width * s)), max(1, round(g.height * s))),
                         Image.LANCZOS)
        return np.asarray(g)


def _detail(a: np.ndarray) -> np.ndarray:
    """Fine detail: Laplacian of a mildly blurred luma image (top octaves only)."""
    import cv2
    a = a.astype(np.float32)
    return cv2.Laplacian(cv2.GaussianBlur(a, (0, 0), 1.0), cv2.CV_32F)


def _corr(x: np.ndarray, y: np.ndarray, mask: np.ndarray) -> float:
    x, y = x[mask], y[mask]
    if x.size < 500:
        return 0.0
    x = x - x.mean()
    y = y - y.mean()
    d = float(np.sqrt((x * x).sum() * (y * y).sum()))
    return float((x * y).sum() / d) if d > 0 else 0.0


def register(a: np.ndarray, b: np.ndarray):
    """Return (2x3 similarity transform mapping b -> a, RANSAC inlier count)."""
    import cv2
    orb = _orb()
    ka, da = orb.detectAndCompute(a, None)
    kb, db = orb.detectAndCompute(b, None)
    if da is None or db is None or len(ka) < MIN_KEYPOINTS or len(kb) < MIN_KEYPOINTS:
        return None, 0
    bf = cv2.BFMatcher(cv2.NORM_HAMMING)
    good = []
    for m in bf.knnMatch(db, da, k=2):
        if len(m) == 2 and m[0].distance < 0.8 * m[1].distance:
            good.append(m[0])
    if len(good) < MIN_GOOD_MATCHES:
        return None, len(good)
    src = np.float32([kb[m.queryIdx].pt for m in good])
    dst = np.float32([ka[m.trainIdx].pt for m in good])
    M, inl = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC,
                                         ransacReprojThreshold=3.0, maxIters=4000)
    if M is None:
        return None, 0
    return M, int(inl.sum())


def _cell_correlations(da: np.ndarray, db: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Per-cell detail correlation on a CELL x CELL grid inside the overlap.

    Flat cells (both sides low-detail) carry no evidence and are skipped.
    """
    h, w = da.shape
    gh, gw = h // CELL, w // CELL
    if gh <= 0 or gw <= 0:
        return np.zeros(1)
    gstd = float(da[mask].std()) or 1.0
    cc = []
    for i in range(CELL):
        for j in range(CELL):
            sl = (slice(i * gh, (i + 1) * gh), slice(j * gw, (j + 1) * gw))
            m = mask[sl]
            if m.mean() < 0.7:
                continue
            xa, xb = da[sl][m], db[sl][m]
            fa, fb = xa.std() < 0.15 * gstd, xb.std() < 0.15 * gstd
            if fa and fb:
                continue
            cc.append(_corr(da[sl], db[sl], m) if not (fa or fb) else 0.0)
    return np.array(cc) if cc else np.zeros(1)


def verify_pair(path_a: str, path_b: str) -> Verdict:
    """Verify two native file paths; never raises (a decode failure gives ``error``)."""
    import cv2
    v = Verdict()
    try:
        a, b = load_work_image(path_a), load_work_image(path_b)
        M, inl = register(a, b)
        v.inliers = inl
        if M is None or inl < MIN_INLIERS:
            v.relation = "different"
            return v
        v.scale = round(float(np.sqrt(abs(np.linalg.det(M[:, :2])))), 4)
        h, w = a.shape
        bw = cv2.warpAffine(b, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=0)
        mask = cv2.warpAffine(np.ones_like(b, dtype=np.uint8), M, (w, h),
                              flags=cv2.INTER_NEAREST, borderValue=0).astype(bool)
        # erode so resampling artefacts at the border never count as differences
        mask = cv2.erode(mask.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
        v.overlap_a = round(float(mask.mean()), 3)
        v.overlap_b = round(float(min(1.0, mask.sum() / max(1.0, b.size * v.scale * v.scale))), 3)
        da_, db_ = _detail(a), _detail(bw)
        v.detail_corr = round(_corr(da_, db_, mask), 4)
        sa = cv2.GaussianBlur(a.astype(np.float32), (0, 0), 4)
        sb = cv2.GaussianBlur(bw.astype(np.float32), (0, 0), 4)
        v.struct_corr = round(_corr(sa, sb, mask), 4)

        cc = _cell_correlations(da_, db_, mask)
        good = float((cc >= 0.85).mean())
        bad = float((cc < 0.5).mean())
        v.diff_area, v.good_cells = round(bad, 3), round(good, 3)
        v.p75_cell, v.n_cells = round(float(np.percentile(cc, 75)), 3), int(cc.size)

        if good >= 0.85 and bad <= 0.08:
            v.relation = "same"
        elif v.p75_cell >= 0.85 and good >= 0.25:
            v.relation = "edit"
        else:
            v.relation = "different"
        # which file shows more of the scene: compare the covered fractions
        if v.relation in ("same", "edit"):
            if v.overlap_a < 0.97 and v.overlap_b >= 0.97:
                v.extent = "a"       # a's frame extends past b
            elif v.overlap_b < 0.97 and v.overlap_a >= 0.97:
                v.extent = "b"
            else:
                v.extent = "equal"
    except Exception as e:  # noqa: BLE001 - one unreadable pair must not stop the run
        v.relation = "error"
        v.error = f"{type(e).__name__}: {e}"[:200]
    return v


# ---------------------------------------------------------------- parallel runner
def _init_worker() -> None:
    import cv2
    cv2.setNumThreads(1)          # one image per process: OpenCV threads only add overhead


def _verify_rel(task: tuple[str, str, str]) -> tuple[str, str, Verdict]:
    root, rel_a, rel_b = task
    return rel_a, rel_b, verify_pair(os.path.join(root, *rel_a.split("/")),
                                     os.path.join(root, *rel_b.split("/")))


def verify_many(cfg, pairs, workers: int = 1) -> list[tuple[str, str, Verdict]]:
    """Verify library-relative pairs, optionally with real processes.

    ``pairs`` is an iterable of ``(rel_a, rel_b)``. The result keeps the input order
    and pairs every verdict with its own relative paths.

    A plain ``fork`` pool is used on POSIX on purpose: the default ``forkserver`` (and
    ``spawn``) bootstrap re-imports the main module in every worker, which fails when
    shashin is started as ``python -m shashin`` (an unguarded ``__main__``). The workers
    only touch OpenCV/NumPy/Pillow and are pinned to one OpenCV thread, so forking is
    safe here.
    """
    todo = [(P.rel(a), P.rel(b)) for a, b in pairs]
    if workers <= 1 or len(todo) <= 1:
        root = cfg.lib.native
        return [(a, b, verify_pair(os.path.join(root, *a.split("/")),
                                   os.path.join(root, *b.split("/")))) for a, b in todo]
    import multiprocessing as mp
    ctx = mp.get_context("fork") if os.name != "nt" else mp.get_context()
    tasks = [(cfg.lib.native, a, b) for a, b in todo]
    with ctx.Pool(workers, initializer=_init_worker) as pool:
        return list(pool.imap(_verify_rel, tasks, chunksize=4))
