"""Tests for the read-only audit: format mismatches, archives, adverts.

Synthetic libraries in pytest tmp directories; the real library and config are
never touched. Tests that need 7zz are skipped when the binary is missing.
"""
from __future__ import annotations

import csv
import io
import subprocess
import zipfile

import pytest
from PIL import Image

from shashin import audit
from shashin.catalog import Catalog, MediaFile, scan
from shashin.cli import main
from shashin.config import Config


# ---------------------------------------------------------------- helpers
def _png(path, color=(255, 0, 0), size=(8, 8)):
    Image.new("RGB", size, color).save(path, format="PNG")


def _jpg(path, color=(0, 128, 0), size=(24, 24), quality=90):
    Image.new("RGB", size, color).save(path, format="JPEG", quality=quality)


def _jpeg_bytes(color=(0, 128, 0), size=(24, 24), quality=90) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def _has_7zz() -> bool:
    try:
        audit._sevenzip_path()
        return True
    except FileNotFoundError:
        return False


needs_7zz = pytest.mark.skipif(not _has_7zz(), reason="7zz is not installed")


def _cfg(tmp_path, lib, **kwargs) -> Config:
    return Config(library=str(lib), workdir=str(tmp_path / "work"), **kwargs)


def _cat(cfg) -> Catalog:
    return scan(cfg)


def _make_zip(zip_path, members: dict[str, bytes]) -> None:
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, data in members.items():
            zf.writestr(name, data)


# ---------------------------------------------------------------- formats
def test_format_mismatch_reports_true_container(tmp_path):
    lib = tmp_path / "lib"
    lib.mkdir()
    _png(lib / "real.png")
    _png(lib / "actually_png.jpg")          # PNG bytes, .jpg name
    _jpg(lib / "real.jpg")
    (lib / "notes.txt").write_text("not media", encoding="utf-8")
    cfg = _cfg(tmp_path, lib)

    rows = audit.format_mismatches(cfg, _cat(cfg))

    assert [r["rel"] for r in rows] == ["actually_png.jpg"]
    assert rows[0]["ext"] == ".jpg"
    assert rows[0]["sniffed"] == "PNG"
    assert rows[0]["fix_ext"] == ".png"


def test_format_mismatch_unknown_container_has_no_rename(tmp_path):
    lib = tmp_path / "lib"
    lib.mkdir()
    (lib / "truncated.png").write_bytes(b"\x89PNG")       # header cut short
    (lib / "empty.jpg").write_bytes(b"")
    _png(lib / "fine.png")
    cfg = _cfg(tmp_path, lib)

    rows = audit.format_mismatches(cfg, _cat(cfg))
    by_rel = {r["rel"]: r for r in rows}

    assert by_rel["truncated.png"]["sniffed"] == "UNKNOWN"
    assert by_rel["truncated.png"]["fix_ext"] == ""
    assert by_rel["empty.jpg"]["sniffed"] == "EMPTY"
    assert by_rel["empty.jpg"]["fix_ext"] == ""
    assert "fine.png" not in by_rel


def test_excluded_folders_never_appear(tmp_path):
    lib = tmp_path / "lib"
    (lib / "skip").mkdir(parents=True)
    _png(lib / "skip" / "hidden.jpg")                     # PNG named .jpg, but excluded
    (lib / "skip" / "banner_123.jpg").write_bytes(_jpeg_bytes())
    cfg = _cfg(tmp_path, lib, exclude=["skip"], ad_patterns=[r"^banner_[0-9]+\.jpg$"])
    cat = _cat(cfg)

    assert audit.format_mismatches(cfg, cat) == []
    assert audit.advert_images(cfg, cat) == []


# ---------------------------------------------------------------- adverts
def test_advert_images_follow_config_patterns(tmp_path):
    lib = tmp_path / "lib"
    lib.mkdir()
    _jpg(lib / "banner_1704796400047.jpg")
    _jpg(lib / "banner_not_a_timestamp.jpg")
    _jpg(lib / "photo.jpg")
    cfg = _cfg(tmp_path, lib, ad_patterns=[r"^banner_[0-9]{10,}\.jpg$"])

    assert audit.advert_images(cfg, _cat(cfg)) == ["banner_1704796400047.jpg"]


# ---------------------------------------------------------------- archives
@needs_7zz
def test_archive_contained_when_every_member_is_byte_identical(tmp_path):
    lib = tmp_path / "lib"
    lib.mkdir()
    _jpg(lib / "a.jpg")
    _png(lib / "b.png")
    _make_zip(lib / "library.zip", {
        "a.jpg": (lib / "a.jpg").read_bytes(),
        "b.png": (lib / "b.png").read_bytes(),
    })
    cfg = _cfg(tmp_path, lib)
    rows = audit.audit_archives(cfg, _cat(cfg))

    assert len(rows) == 1
    row = rows[0]
    assert row["rel"] == "library.zip"
    assert row["status"] == "CONTAINED"
    assert row["members"] == 2
    assert row["matched"] == 2
    assert row["frac"] == 1.0


@needs_7zz
def test_archive_partial_when_one_member_is_not_in_library(tmp_path):
    lib = tmp_path / "lib"
    lib.mkdir()
    _jpg(lib / "a.jpg")
    _make_zip(lib / "mixed.zip", {
        "a.jpg": (lib / "a.jpg").read_bytes(),
        "unknown.jpg": _jpeg_bytes(color=(0, 0, 255)),
    })
    cfg = _cfg(tmp_path, lib)
    rows = audit.audit_archives(cfg, _cat(cfg))

    assert rows[0]["status"] == "PARTIAL"
    assert rows[0]["members"] == 2
    assert rows[0]["matched"] == 1
    assert rows[0]["frac"] == 0.5


@needs_7zz
def test_archive_needs_byte_equality_not_pixel_equality(tmp_path):
    """The CONTAINED rule: same pixels but different bytes is NOT contained.

    This is the case that decides whether an archive may be quarantined: a
    member that only differs by metadata (here a JPEG comment segment) still
    has the library's exact pixels, yet it is a different file.
    """
    lib = tmp_path / "lib"
    lib.mkdir()
    data = _jpeg_bytes()
    (lib / "a.jpg").write_bytes(data)
    comment = b"\xff\xfe" + (len(b"shashin") + 2).to_bytes(2, "big") + b"shashin"
    variant = data[:2] + comment + data[2:]
    _make_zip(lib / "variant.zip", {"a.jpg": variant})

    with Image.open(lib / "a.jpg") as im:
        lib_pixels = im.tobytes()
    with Image.open(io.BytesIO(variant)) as im:
        archive_pixels = im.tobytes()
    assert lib_pixels == archive_pixels and variant != data

    cfg = _cfg(tmp_path, lib)
    rows = audit.audit_archives(cfg, _cat(cfg))

    assert rows[0]["status"] == "PARTIAL"
    assert rows[0]["members"] == 1
    assert rows[0]["matched"] == 0


@needs_7zz
def test_archive_same_size_different_bytes_is_not_matched(tmp_path):
    lib = tmp_path / "lib"
    lib.mkdir()
    data = _jpeg_bytes(color=(10, 20, 30))
    (lib / "a.jpg").write_bytes(data)
    changed = bytearray(data)
    changed[len(changed) // 2] ^= 0xFF                  # same size, different CRC
    _make_zip(lib / "changed.zip", {"a.jpg": bytes(changed)})
    cfg = _cfg(tmp_path, lib)
    rows = audit.audit_archives(cfg, _cat(cfg))

    assert rows[0]["members"] == 1
    assert rows[0]["matched"] == 0
    assert rows[0]["status"] == "PARTIAL"


@needs_7zz
def test_encrypted_archive_is_reported_unverified(tmp_path):
    lib = tmp_path / "lib"
    lib.mkdir()
    _jpg(lib / "a.jpg")
    zip_path = lib / "secret.zip"
    proc = subprocess.run(
        [audit._sevenzip_path(), "a", "-tzip", "-pSECRET", "-mem=AES256", str(zip_path), "a.jpg"],
        cwd=str(lib), capture_output=True, stdin=subprocess.DEVNULL)
    if proc.returncode != 0:
        pytest.skip("this 7zz cannot create an AES zip")
    cfg = _cfg(tmp_path, lib)
    rows = audit.audit_archives(cfg, _cat(cfg))

    assert rows[0]["rel"] == "secret.zip"
    assert rows[0]["status"] == "ENCRYPTED"
    assert rows[0]["matched"] == 0


@needs_7zz
def test_member_without_header_crc_is_extracted_and_hashed(tmp_path):
    """The fallback path: a member with no CRC in the header is extracted to scratch."""
    lib = tmp_path / "lib"
    lib.mkdir()
    _jpg(lib / "a.jpg")
    data = (lib / "a.jpg").read_bytes()
    _make_zip(lib / "bundle.zip", {"a.jpg": data})
    cfg = _cfg(tmp_path, lib)
    z = audit._sevenzip_path()
    scratch = tmp_path / "scratch"
    scratch.mkdir()

    entry = {"path": "a.jpg", "size": len(data), "crc": "", "encrypted": False}
    matched = audit._count_matched(
        [entry], {len(data): ["a.jpg"]}, cfg, z, str(lib / "bundle.zip"), str(scratch), {}, {})

    assert matched == 1
    assert audit._extract_member(z, str(lib / "bundle.zip"), "a.jpg", str(scratch)) == data


@needs_7zz
def test_missing_archive_is_an_error_row(tmp_path):
    cfg = _cfg(tmp_path, tmp_path / "lib")
    (tmp_path / "lib").mkdir()
    cat = Catalog([MediaFile(rel="gone.zip", kind="archive", size=123)])
    rows = audit.audit_archives(cfg, cat)

    assert rows[0]["status"] == "ERROR"
    assert "missing" in rows[0]["note"]


# ---------------------------------------------------------------- command
def test_command_writes_csvs(tmp_path):
    lib = tmp_path / "lib"
    lib.mkdir()
    _png(lib / "pic.jpg")                                 # a mismatch
    _jpg(lib / "banner_1704796400047.jpg")
    work = tmp_path / "work"
    cfgfile = tmp_path / "shashin.toml"
    cfgfile.write_text(
        f"library = {lib.as_posix()!r}\n"
        f"workdir = {work.as_posix()!r}\n"
        "ad_patterns = ['^banner_[0-9]{10,}\\.jpg$']\n",
        encoding="utf-8")
    cfg = Config.load(str(cfgfile))
    scan(cfg).save(Catalog.default_path(cfg))

    assert main(["--config", str(cfgfile), "audit", "--formats", "--ads"]) == 0

    with open(work / "audit" / "formats.csv", encoding="utf-8", newline="") as fh:
        formats = list(csv.DictReader(fh))
    with open(work / "audit" / "ads.csv", encoding="utf-8", newline="") as fh:
        ads = list(csv.DictReader(fh))
    assert [r["rel"] for r in formats] == ["pic.jpg"]
    assert formats[0]["fix_ext"] == ".png"
    assert [r["rel"] for r in ads] == ["banner_1704796400047.jpg"]
