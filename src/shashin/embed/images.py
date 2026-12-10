"""Image loading for the embedding backends.

The loader is deliberately forgiving: the library has broken downloads, odd
formats and huge originals. A file that cannot be decoded becomes a zero row
(``ok=False``) rather than an exception, so one bad file never stops a run over
70k images.

Cost matters as much as correctness, and so does memory. A full-library run keeps
one 64-image batch alive in every DataLoader worker before pickling it to the
main process, so a format that ignores the requested size costs gigabytes: the
real library has 504 PNGs of 10-28 MP (32-83 MB decoded each), and one batch of
them is 5 GB. Therefore ``load_image`` guarantees a small result:

* JPEG (and MPO) is decoded with ``Image.draft`` - libjpeg decodes at a reduced
  DCT scale for free. Decoding can only jump by powers of two, so the drafted
  short side is between ``short_side`` and ``2 * short_side``; those sizes are
  left untouched so embeddings produced before this cap existed stay identical.
* Anything larger than that (all PNG/WebP/GIF, plus the rare JPEG whose draft
  still lands above twice the target) is reduced in the worker: an integer box
  ``reduce`` first (one C loop), then one exact bilinear resize if needed.
* Non-JPEG formats are cut to exactly ``short_side`` (no power-of-two tolerance)
  because their embeddings change anyway once the full-resolution decode is gone.
"""
from __future__ import annotations

import os

from PIL import Image, ImageFile, ImageOps

# Truncated files: salvage what libjpeg has rather than raising.
ImageFile.LOAD_TRUNCATED_IMAGES = True
# A few very large images exist; a decompression-bomb limit would reject them.
Image.MAX_IMAGE_PIXELS = None

#: JPEG draft can only pick 1/1, 1/2, 1/4 or 1/8 scale, so the result may be up
#: to this much larger than requested on the short side. Left untouched so that
#: images embedded before the cap was added keep the same pixels (and vectors).
_JPEG_DRAFT_OVERSHOOT = 2.0
_JPEG_FORMATS = ("JPEG", "MPO")


def _exif_orientation(im) -> int | None:
    """EXIF orientation (1 = normal), or None when the file has no usable EXIF."""
    try:
        return int(im.getexif().get(0x0112, 1) or 1)
    except Exception:  # noqa: BLE001 - not every format has EXIF
        return None


def _fit_short_side(img: Image.Image, short_side: int, tolerance: float) -> Image.Image:
    """Downscale in place-free steps so the short side is <= ``tolerance*short_side``.

    ``short_side <= 0`` disables the cap. The first step is ``Image.reduce(k)``,
    an integer box filter (cheap, and it keeps colours sane for RGB/RGBA), then a
    single bilinear resize only when the integer factor did not land low enough.
    Never enlarges.
    """
    if not short_side or short_side <= 0:
        return img
    w, h = img.size
    small = min(w, h)
    if small <= short_side * tolerance:
        return img
    k = max(1, small // short_side)
    if k >= 2:
        img = img.reduce(k)
        w, h = img.size
        small = min(w, h)
    if small > short_side:
        scale = short_side / small
        img = img.resize(
            (max(1, round(w * scale)), max(1, round(h * scale))),
            Image.Resampling.BILINEAR,
        )
    return img


def load_image(abs_path: str, short_side: int = 448) -> Image.Image | None:
    """Read one image as a small RGB PIL image, never raising.

    ``short_side`` is the intended short side the model will see (0 disables the
    size cap). JPEG is drafted to about that size in the decoder; every other
    format is still shrunk here, inside the worker, so a worker batch never holds
    full-resolution images. EXIF orientation is applied, animations use their
    first frame. Returns ``None`` when the file cannot be opened or decoded.
    """
    try:
        path = os.fspath(abs_path)
        if not path:
            return None
        with Image.open(path) as im:
            im.seek(0)  # first frame of GIF/WebP animations
            fmt = (im.format or "").upper()
            if short_side and short_side > 0:
                # Cheap for JPEG/MPO; a no-op (AttributeError) for other formats.
                try:
                    im.draft("RGB", (short_side, short_side))
                except Exception:
                    pass
            orientation = _exif_orientation(im)
            if orientation is None or orientation != 1:
                try:
                    oriented = ImageOps.exif_transpose(im)
                except Exception:  # noqa: BLE001
                    oriented = None
                img = oriented if oriented is not None else im
            else:
                # Orientation 1: transposing would only copy the pixels.
                img = im
            if img.mode == "P":  # palette indices must not be averaged
                img = img.convert("RGB")
            tolerance = _JPEG_DRAFT_OVERSHOOT if fmt in _JPEG_FORMATS else 1.0
            fitted = _fit_short_side(img, short_side, tolerance)
            if fitted.mode != "RGB":
                fitted = fitted.convert("RGB")
            elif fitted is img:
                fitted = fitted.copy()  # small: detach from the file that is closing
            fitted.load()  # decode now, so closing the file cannot matter
            return fitted
    except Exception:  # noqa: BLE001 - a broken file is data, not a crash
        return None
