"""Synthetic unit tests for the video package: MP4 box parsing, payload hashing,
duplicate classification and frame similarity.

No real library files are used; tiny MP4-shaped files are built in ``tmp_path``.
Frame verification is monkeypatched in the duplicate tests, so they run without
OpenCV; the similarity primitives use ``pytest.importorskip("cv2")``.
"""
import os
import struct

import pytest

from shashin.catalog import Catalog, MediaFile
from shashin.config import Config
from shashin.video import (VideoMeta, find_duplicates, hamming, media_bitrate, mdat_extent,
                           payload_hash, phash, probe, quality_rank)
from shashin.video import dedup as dedup_mod


# ------------------------------------------------------------------ helpers
def _box(typ: bytes, payload: bytes = b"") -> bytes:
    return struct.pack(">I4s", 8 + len(payload), typ) + payload


def _mvhd(ctime: int = 0, timescale: int = 1000, duration: int = 5000) -> bytes:
    body = b"\x00" + b"\x00\x00\x00"              # version 0, flags
    body += struct.pack(">IIII", ctime, ctime, timescale, duration)
    body += b"\x00" * 80
    return _box(b"mvhd", body)


def _tkhd(width: int = 1920, height: int = 1080) -> bytes:
    body = b"\x00" + b"\x00\x00\x00"              # version 0, flags
    body += b"\x00" * 20                           # creation/modification/track id/reserved/duration
    body += b"\x00" * 8                            # reserved
    body += b"\x00" * 8                            # layer/group/volume/reserved
    body += b"\x00" * 36                           # matrix
    body += struct.pack(">II", width << 16, height << 16)
    return _box(b"tkhd", body)


def make_mp4(path, mdat: bytes = b"", width: int = 1920, height: int = 1080,
             ctime: int = 0, duration_ms: int = 5000, moov_pad: bytes = b"",
             extra_mdat: bytes = b"") -> str:
    """Write a minimal but structurally valid MP4/MOV-shaped file."""
    moov = _box(b"moov", _mvhd(ctime=ctime, duration=duration_ms)
                + b"\x00" * len(moov_pad) + _tkhd(width, height))
    data = _box(b"ftyp", b"isom" + b"\x00" * 4) + moov
    data += _box(b"mdat", mdat)
    if extra_mdat:
        data += _box(b"mdat", extra_mdat)
    with open(path, "wb") as fh:
        fh.write(data)
    return str(path)


def _mediafile(cat, rel, path, width=1920, height=1080, duration=5.0):
    cat.add(MediaFile(rel=rel, size=os.path.getsize(path), kind="video",
                      width=width, height=height, duration=duration))


def _put(cat, tmp_path, rel, mdat=b"", **kw):
    """Create a valid MP4-shaped file at the catalog relative path and add it."""
    p = tmp_path / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    make_mp4(p, mdat=mdat, **kw)
    _mediafile(cat, rel, str(p), width=kw.get("width", 1920), height=kw.get("height", 1080))
    return str(p)


def _cfg(tmp_path) -> Config:
    return Config(library=str(tmp_path))


# ------------------------------------------------------------------ meta
def test_probe_reads_container_facts(tmp_path):
    p = make_mp4(tmp_path / "a.mp4", mdat=b"media" * 100, width=1280, height=720,
                 duration_ms=1500)
    m = probe(p)
    assert isinstance(m, VideoMeta)
    assert m.duration == 1.5
    assert (m.width, m.height) == (1280, 720)
    assert m.mdat_bytes == 500
    assert len(m.fingerprint) == 32
    assert m.ctime == ""


def test_probe_reads_creation_time(tmp_path):
    # seconds between the 1904 QuickTime epoch and 2020-01-01
    from datetime import datetime
    ct = int((datetime(2020, 1, 1) - datetime(1904, 1, 1)).total_seconds())
    p = make_mp4(tmp_path / "b.mov", mdat=b"x", ctime=ct)
    assert probe(p).ctime == "2020-01-01 00:00:00"


def test_probe_rejects_non_mp4(tmp_path):
    p = tmp_path / "nope.bin"
    p.write_bytes(b"not a movie at all")
    with pytest.raises(ValueError):
        probe(str(p))


def test_mdat_extent_picks_the_largest_box(tmp_path):
    p = make_mp4(tmp_path / "c.mp4", mdat=b"small", extra_mdat=b"y" * 4096)
    body, size = mdat_extent(p)
    assert size == 4096
    assert probe(p).mdat_bytes == 4096
    assert payload_hash(p) == payload_hash(make_mp4(tmp_path / "d.mp4", mdat=b"z" * 10,
                                                    extra_mdat=b"y" * 4096))


# ------------------------------------------------------------------ duplicates
def test_payload_hash_ignores_metadata_rewrites(tmp_path):
    a = make_mp4(tmp_path / "a.mp4", mdat=b"payload" * 300)
    b = make_mp4(tmp_path / "b.mp4", mdat=b"payload" * 300, moov_pad=b"tag" * 40)
    assert os.path.getsize(a) != os.path.getsize(b)
    assert probe(a).mdat_bytes == probe(b).mdat_bytes
    assert probe(a).fingerprint == probe(b).fingerprint
    assert payload_hash(a) == payload_hash(b)


def test_find_duplicates_identical(tmp_path):
    cfg = _cfg(tmp_path)
    cat = Catalog()
    data = b"same media" * 500
    for rel in ("CoserA/one.mp4", "CoserA/two.mp4"):
        _put(cat, tmp_path, rel, mdat=data)
    dups = find_duplicates(cfg, cat, with_frames=False)
    assert [d.kind for d in dups] == ["identical"]
    assert {dups[0].a, dups[0].b} == {"CoserA/one.mp4", "CoserA/two.mp4"}
    assert dups[0].keeper in (dups[0].a, dups[0].b)


def test_find_duplicates_metadata_only(tmp_path):
    cfg = _cfg(tmp_path)
    cat = Catalog()
    data = b"same payload" * 700
    _put(cat, tmp_path, "CoserA/a.mp4", mdat=data)
    _put(cat, tmp_path, "CoserA/b.mp4", mdat=data, moov_pad=b"tag" * 50)
    dups = find_duplicates(cfg, cat, with_frames=False)
    assert [d.kind for d in dups] == ["metadata-only"]
    assert dups[0].evidence["delta"] == os.path.getsize(tmp_path / "CoserA/b.mp4") - \
        os.path.getsize(tmp_path / "CoserA/a.mp4")


def test_find_duplicates_reencode_needs_frame_match(tmp_path, monkeypatch):
    cfg = _cfg(tmp_path)
    cat = Catalog()
    _put(cat, tmp_path, "CoserA/a.mp4", mdat=b"payload one" * 900)
    _put(cat, tmp_path, "CoserA/b.mp4", mdat=b"payload two" * 780)
    calls = {"points": 0, "full": 0}

    def fake_point(*args, **kwargs):
        calls["points"] += 1
        return {"at": 0.5, "dhash": 2, "phash": 3, "ssim": 0.99, "match": True}

    def fake_compare(*args, **kwargs):
        calls["full"] += 1
        return {"match": True, "points": [{"at": 0.1, "dhash": 1, "phash": 2, "ssim": 0.98},
                                          {"at": 0.5, "dhash": 2, "phash": 3, "ssim": 0.99},
                                          {"at": 0.9, "dhash": 1, "phash": 2, "ssim": 0.97}],
                "reason": "all sample points match", "worst_ssim": 0.97, "max_phash": 3}

    monkeypatch.setattr(dedup_mod, "compare_point", fake_point)
    monkeypatch.setattr(dedup_mod, "compare", fake_compare)
    dups = find_duplicates(cfg, cat)
    assert [d.kind for d in dups] == ["reencode"]
    assert calls == {"points": 1, "full": 1}
    assert dups[0].evidence["points"]


def test_find_duplicates_reencode_rejects_frame_mismatch(tmp_path, monkeypatch):
    cfg = _cfg(tmp_path)
    cat = Catalog()
    _put(cat, tmp_path, "CoserA/a.mp4", mdat=b"one" * 1500)
    _put(cat, tmp_path, "CoserA/b.mp4", mdat=b"two" * 1500)
    monkeypatch.setattr(dedup_mod, "compare_point",
                        lambda *a, **k: {"at": 0.5, "dhash": 40, "phash": 30,
                                         "ssim": 0.1, "match": False})
    monkeypatch.setattr(dedup_mod, "compare", lambda *a, **k: {"match": False})
    assert find_duplicates(cfg, cat) == []


def test_find_duplicates_limits_frame_pairs(tmp_path, monkeypatch):
    cfg = _cfg(tmp_path)
    cat = Catalog()
    for i, rel in enumerate(("CoserA/a.mp4", "CoserA/b.mp4", "CoserA/c.mp4")):
        _put(cat, tmp_path, rel, mdat=bytes([i + 1]) * 5000)
    stats = {}
    monkeypatch.setattr(dedup_mod, "compare_point",
                        lambda *a, **k: {"at": 0.5, "dhash": 1, "phash": 2, "ssim": 0.99,
                                         "match": True})
    monkeypatch.setattr(dedup_mod, "compare",
                        lambda *a, **k: {"match": True, "points": [], "reason": "ok",
                                         "worst_ssim": 1.0, "max_phash": 0})
    dups = find_duplicates(cfg, cat, max_frame_pairs=1, stats=stats)
    assert len(dups) == 1
    assert stats["frame_checked"] == 1
    assert stats["frame_skipped"] >= 1


def test_keeper_ranking_prefers_pixels_then_bitrate(tmp_path):
    cfg = _cfg(tmp_path)
    cat = Catalog()
    hi = MediaFile(rel="a/hi.mp4", size=1000, kind="video", width=3840, height=2160,
                   duration=10.0, extra={"mdat_bytes": 500_000})
    lo = MediaFile(rel="a/lo.mp4", size=500, kind="video", width=1920, height=1080,
                   duration=10.0, extra={"mdat_bytes": 250_000})
    assert quality_rank(hi) > quality_rank(lo)
    fast = MediaFile(rel="a/fast.mp4", size=2_000_000, kind="video", width=1920, height=1080,
                     duration=10.0, extra={"mdat_bytes": 1_000_000})
    assert quality_rank(fast) > quality_rank(lo)
    assert media_bitrate(fast) == pytest.approx(0.8)


# ------------------------------------------------------------------ frames
def test_frame_hashes_and_ssim():
    pytest.importorskip("cv2")
    import numpy as np
    rng = np.random.default_rng(7)
    img = np.zeros((90, 160, 3), dtype=np.uint8)
    img[:, :80] = (255, 255, 255)
    assert hamming(phash(img), phash(img)) == 0
    assert hamming(phash(img), phash(rng.integers(0, 256, img.shape, dtype=np.uint8))) > 10
    from shashin.video.frames import dhash, ssim
    assert ssim(img, img) > 0.99
    assert len(dhash(img)) == 64


def test_frame_comparison_handles_orientation_mismatch():
    pytest.importorskip("cv2")
    import numpy as np
    from shashin.video.frames import compare_point, features_of, ssim
    landscape = np.zeros((90, 160, 3), dtype=np.uint8)
    portrait = np.zeros((160, 90, 3), dtype=np.uint8)

    class Dummy:
        def __init__(self, img):
            self.img = img

        def features(self, frac):
            return features_of(self.img, frac)

    assert isinstance(ssim(landscape, portrait), float)     # resized, never a shape error
    point = compare_point(Dummy(landscape), Dummy(portrait), 0.5)
    assert point["match"] is False
    assert point["orientation"] == "differs"
