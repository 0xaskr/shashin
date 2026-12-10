"""MP4/QuickTime container facts: duration, capture time, frame size, mdat payload.

Only the container structure is read; no frame is decoded. That keeps the facts
deterministic and replayable, which is what duplicate decisions depend on. The
parsing follows the earlier validated ``video_meta.py`` scanner, including its
private timestamp epoch (1904) and the 16.16 fixed-point ``tkhd`` frame size.
"""
from __future__ import annotations

import hashlib
import os
import struct
from dataclasses import dataclass
from datetime import datetime, timedelta

CHUNK = 256 * 1024           # sampled fingerprint window per probe point
READ = 1 << 22               # read block for full payload hashing
_MOOV_LIMIT = 8 << 20        # moov headers are small; cap the read defensively
_CTIME_FLOOR = 86400 * 365 * 50   # timestamps below ~50 years are 0/epoch noise


@dataclass(frozen=True)
class VideoMeta:
    """Facts read from one MP4/MOV file without decoding it."""

    duration: float = 0.0     # seconds, rounded to milliseconds like the legacy scan
    ctime: str = ""           # 'YYYY-MM-DD HH:MM:SS' from mvhd, '' when unset
    width: int = 0            # largest video track, display size
    height: int = 0
    mdat_bytes: int = 0       # payload size of the largest mdat box
    fingerprint: str = ""     # sampled blake2b of that payload; '' when no mdat


def _boxes(f, start: int, end: int):
    """Yield ``(type, body_offset, stop_offset)`` for top-level boxes."""
    pos = start
    while pos + 8 <= end:
        f.seek(pos)
        hdr = f.read(8)
        if len(hdr) < 8:
            return
        size, typ = struct.unpack(">I4s", hdr)
        head = 8
        if size == 1:                      # 64-bit extended size
            ext = f.read(8)
            if len(ext) < 8:
                return
            size = struct.unpack(">Q", ext)[0]
            head = 16
        elif size == 0:                    # box runs to the end of the file
            size = end - pos
        if size < head:
            return
        yield typ, pos + head, pos + size
        pos += size


def mdat_extent(abs_path: str) -> tuple[int, int] | None:
    """Offset and payload size of the largest top-level ``mdat``, or None."""
    end = os.path.getsize(abs_path)
    best = None
    with open(abs_path, "rb") as f:
        for typ, body, stop in _boxes(f, 0, end):
            if typ == b"mdat" and (best is None or stop - body > best[1]):
                best = (body, stop - body)
    return best


def payload_hash(abs_path: str) -> str:
    """Full blake2b of the largest ``mdat`` payload ('' when there is none).

    Metadata atom rewrites change the outer file bytes but not the media payload,
    so equal payload hashes mean the frames and audio are identical.
    """
    extent = mdat_extent(abs_path)
    if not extent:
        return ""
    body, size = extent
    h = hashlib.blake2b(digest_size=20)
    left = size
    with open(abs_path, "rb") as f:
        f.seek(body)
        while left:
            b = f.read(min(READ, left))
            if not b:
                break
            h.update(b)
            left -= len(b)
    return h.hexdigest()


def _mvhd(data: bytes) -> tuple[float, str]:
    """Duration (seconds) and creation time from the movie header."""
    k = data.find(b"mvhd")
    if k < 0 or k + 8 > len(data):
        return 0.0, ""
    try:
        v = data[k + 4]
        if v == 1:
            ct = struct.unpack(">Q", data[k + 8:k + 16])[0]
            ts = struct.unpack(">I", data[k + 24:k + 28])[0]
            du = struct.unpack(">Q", data[k + 28:k + 36])[0]
        else:
            ct, ts, du = struct.unpack(">III", data[k + 8:k + 12] + data[k + 16:k + 24])
    except struct.error:
        return 0.0, ""
    duration = du / ts if ts else 0.0
    ctime = ""
    if ct and ct > _CTIME_FLOOR:
        ctime = (datetime(1904, 1, 1) + timedelta(seconds=ct)).strftime("%Y-%m-%d %H:%M:%S")
    return round(duration, 3), ctime


def _frame_size(data: bytes) -> tuple[int, int]:
    """Width/height of the largest video track (``tkhd``, 16.16 fixed point)."""
    best = (0, 0)
    i = 0
    while True:
        i = data.find(b"tkhd", i)
        if i < 0:
            break
        if i + 4 >= len(data):
            break
        v = data[i + 4]
        # after the box header (size+type at i-4..i+4): version/flags 4 bytes,
        # v0 times 20 / v1 times 32, reserved 8, layer..reserved 8, matrix 36,
        # then width and height as 16.16 fixed point.
        off = i + 4 + (88 if v == 1 else 76)
        if off + 8 <= len(data):
            w, h = struct.unpack(">II", data[off:off + 8])
            if w * h > best[0] * best[1]:
                best = (w >> 16, h >> 16)
        i += 4
    return best


def _fingerprint(f, body: int, size: int) -> str:
    """Sampled hash of a payload: length plus start, middle and end windows."""
    h = hashlib.blake2b(digest_size=16)
    h.update(str(size).encode())
    for off in (0, max(0, size // 2 - CHUNK // 2), max(0, size - CHUNK)):
        f.seek(body + off)
        h.update(f.read(min(CHUNK, size)))
    return h.hexdigest()


def probe(abs_path: str) -> VideoMeta:
    """Read duration, capture time, display size and payload facts of one file.

    Raises OSError when the file cannot be opened and ValueError when it has no
    ``moov`` box (so callers can count and report unreadable videos).
    """
    end = os.path.getsize(abs_path)
    mdats: list[tuple[int, int]] = []      # (body, size)
    moov: bytes | None = None
    with open(abs_path, "rb") as f:
        for typ, body, stop in _boxes(f, 0, end):
            if typ == b"mdat":
                mdats.append((body, stop - body))
            elif typ == b"moov" and moov is None:
                f.seek(body)
                moov = f.read(min(stop - body, _MOOV_LIMIT))
        if moov is None:
            raise ValueError("no moov box")
        duration, ctime = _mvhd(moov)
        width, height = _frame_size(moov)
        if mdats:
            body, size = max(mdats, key=lambda t: t[1])
            return VideoMeta(duration=duration, ctime=ctime, width=width, height=height,
                             mdat_bytes=size, fingerprint=_fingerprint(f, body, size))
    return VideoMeta(duration=duration, ctime=ctime, width=width, height=height)
