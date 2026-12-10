"""Frame sampling and similarity for re-encode detection.

Frames are sampled at given fractions of the duration and compared on
downscaled grey images: SSIM for structure, a 64-bit pHash and dHash for
perceptual identity. This is a direct port of the validated ``v3_video_frames``
comparison (0.85 SSIM / pHash distance 10 at 10/50/90 % of the duration).

OpenCV is imported inside the functions that decode, so importing
:mod:`shashin.video` stays cheap and works without OpenCV until frames are
actually needed. Only small per-frame features are cached (a 320x180 grey
image plus two 64-bit hashes), never the decoded frame: a scan compares
hundreds of videos and must not hold gigabytes of frames in memory.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SSIM_SIZE = (320, 180)   # (w, h); swapped for portrait frames


# ------------------------------------------------------------------ primitives
def grey(img, size=SSIM_SIZE):
    """Downscaled grey version of a BGR frame, orientation preserved."""
    import cv2
    if img.shape[0] > img.shape[1]:
        size = (size[1], size[0])
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return cv2.resize(g, size, interpolation=cv2.INTER_AREA)


def _grey_to(img, w: int, h: int):
    """Downscaled grey image with an exact (w, h) target."""
    import cv2
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return cv2.resize(g, (w, h), interpolation=cv2.INTER_AREA)


def dhash(img) -> np.ndarray:
    """64-bit difference hash: horizontal gradient of a 9x8 grey image."""
    import cv2
    g = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (9, 8),
                   interpolation=cv2.INTER_AREA).astype(np.int16)
    return (g[:, 1:] > g[:, :-1]).flatten()


def phash(img) -> np.ndarray:
    """64-bit perceptual hash: low DCT frequencies of a 32x32 grey image."""
    import cv2
    g = grey(img, (32, 32)).astype(np.float32)
    d = cv2.dct(g)[:8, :8].flatten()
    return d > np.median(d[1:])


def hamming(a: np.ndarray, b: np.ndarray) -> int:
    """Number of differing bits between two hash arrays."""
    return int(np.count_nonzero(np.asarray(a) != np.asarray(b)))


def _ssim_grey(x, y) -> float:
    """SSIM of two grey images of the same shape."""
    import cv2
    x = x.astype(np.float64)
    y = y.astype(np.float64)
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2

    def blur(z):
        return cv2.GaussianBlur(z, (11, 11), 1.5)

    mx, my = blur(x), blur(y)
    sxx, syy, sxy = blur(x * x) - mx * mx, blur(y * y) - my * my, blur(x * y) - mx * my
    m = ((2 * mx * my + c1) * (2 * sxy + c2)) / ((mx * mx + my * my + c1) * (sxx + syy + c2))
    return float(m.mean())


def ssim(a, b, size=SSIM_SIZE) -> float:
    """Mean structural similarity of two frames on downscaled grey images.

    Both frames are resized to the same working size, so a pair whose stored
    orientation differs is compared instead of crashing the scan.
    """
    x = grey(a, size)
    y = _grey_to(b, x.shape[1], x.shape[0])
    return _ssim_grey(x, y)


@dataclass(frozen=True)
class Frame:
    """Small cached facts about one sampled frame."""

    at: float
    ok: bool
    portrait: bool = False
    dhash: np.ndarray | None = None
    phash: np.ndarray | None = None
    grey: np.ndarray | None = None


def features_of(img, at: float = 0.0) -> Frame:
    """Features of one decoded frame (or a failed frame when ``img`` is None)."""
    if img is None:
        return Frame(at, False)
    return Frame(at, True, bool(img.shape[0] > img.shape[1]),
                 dhash(img), phash(img), grey(img))


# ------------------------------------------------------------------ sampling
class VideoFrames:
    """Samples a video at fractions of its duration and caches frame features.

    The capture is opened for each sample and released again: a whole-library
    scan keeps hundreds of these objects alive and must not exhaust file
    handles. A failed open or read never raises from :meth:`features`; the
    frame is marked unreadable so pairs are reported as unverifiable instead of
    aborting the scan.
    """

    def __init__(self, abs_path: str, duration: float = 0.0):
        self.path = abs_path
        self.duration = float(duration or 0.0)
        self._features: dict[float, Frame] = {}
        self._error = ""

    @property
    def error(self) -> str:
        return self._error

    def _read(self, frac: float):
        """Decode one frame; returns the BGR image or None."""
        import cv2
        cap = cv2.VideoCapture(self.path)
        img = None
        try:
            if not cap.isOpened():
                self._error = "cannot open"
                return None
            if not self.duration:
                fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
                n = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
                self.duration = n / fps if fps and n else 0.0
            t = max(0.0, self.duration * frac) * 1000.0
            for back in (0, 300, 1000):        # seek can land on a skipped frame
                try:
                    cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, t - back))
                    ok, img = cap.read()
                except Exception:              # noqa: BLE001 - report as no frame
                    ok, img = False, None
                if ok:
                    return img
                img = None
        finally:
            cap.release()
        return None

    def frame(self, frac: float):
        """Decode the frame at ``frac`` (not cached; use :meth:`features` for scans)."""
        return self._read(frac)

    def features(self, frac: float) -> Frame:
        """Cached small features of the frame at ``frac``."""
        fr = self._features.get(frac)
        if fr is None:
            fr = self._features[frac] = features_of(self._read(frac), frac)
        return fr

    def close(self) -> None:
        """Drop cached features (captures are not kept open)."""
        self._features.clear()

    def __enter__(self) -> "VideoFrames":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


# ------------------------------------------------------------------ comparison
def midpoint(points) -> float:
    """The sample point closest to the middle of the clip (cheap prefilter)."""
    return min(points, key=lambda p: abs(p - 0.5))


def compare_point(a: VideoFrames, b: VideoFrames, frac: float,
                  min_ssim: float = 0.85, max_phash: int = 10) -> dict:
    """Compare one sample point; returns hashes, SSIM and whether it passes."""
    fa, fb = a.features(frac), b.features(frac)
    if not fa.ok or not fb.ok:
        return {"at": frac, "dhash": None, "phash": None, "ssim": None, "match": False}
    dh = hamming(fa.dhash, fb.dhash)
    ph = hamming(fa.phash, fb.phash)
    if fa.portrait != fb.portrait:
        # same max/min aspect but stored sideways differently: not the same clip
        return {"at": frac, "dhash": dh, "phash": ph, "ssim": 0.0, "match": False,
                "orientation": "differs"}
    ss = _ssim_grey(fa.grey, fb.grey)
    return {"at": frac, "dhash": dh, "phash": ph, "ssim": ss,
            "match": bool(ss >= min_ssim and ph <= max_phash)}


def compare(a: VideoFrames, b: VideoFrames, points, min_ssim: float = 0.85,
            max_phash: int = 10) -> dict:
    """Compare a pair at every sample point.

    Returns ``{"match", "points", "reason", "worst_ssim", "max_phash"}``; a pair
    matches only when every point passes both thresholds.
    """
    pts = [compare_point(a, b, frac, min_ssim, max_phash) for frac in points]
    missing = [p for p in pts if p["ssim"] is None]
    worst = min((p["ssim"] for p in pts if p["ssim"] is not None), default=0.0)
    worst_ph = max((p["phash"] for p in pts if p["phash"] is not None), default=0)
    match = not missing and all(p["match"] for p in pts)
    if match:
        reason = "all sample points match"
    elif missing:
        reason = "no frame at " + ", ".join(f"{int(p['at'] * 100)}%" for p in missing)
    else:
        bad = [p for p in pts if not p["match"]]
        reason = (f"{len(bad)}/{len(pts)} sample points fail "
                  f"(worst SSIM {worst:.3f}, max pHash {worst_ph})")
    return {"match": match, "points": pts, "reason": reason,
            "worst_ssim": worst, "max_phash": worst_ph}
