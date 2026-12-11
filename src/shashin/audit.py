"""Audit: the container behind the extension, redundant archives, advert images.

Three read-only checks that decide whether a later plan may *move* a file: a
rename fix, an archive or an advert going to quarantine:

* ``format_mismatches`` -- the extension lies about the container. A rename is
  the fix, but only when the real container is known; an unreadable or unknown
  file is reported for a human and never renamed. A partial download
  (``.part``, ``.crdownload``, ``.tmp``) is never renamed either.
* ``audit_archives`` -- is an archive redundant? **CONTAINED** means *every*
  non-directory member, of any file type, is byte-identical to a library file:
  the same size and the same CRC32 (read from the archive header; if a member
  has no CRC it is extracted to ``<workdir>/audit/tmp`` and hashed). Only then
  may a plan quarantine the archive. A small explicit junk list (``Thumbs.db``,
  ``desktop.ini``, ``.DS_Store``, ``__MACOSX/``) is ignored and counted. An
  archive with a nested archive (``.zip``/``.rar``/``.7z`` member) or with an
  unknown member whose bytes are not in the library is PARTIAL: the content of
  a nested container is not verified as files, and an unmatched member of any
  type may be the only copy of something.
* ``advert_images`` -- advert / QR images named by ``cfg.ad_patterns``.

Why byte equality and nothing weaker
------------------------------------
The audit is the evidence for moving the archive's actual bytes out of the
library, so it must prove that the files it contains are already there. A
similarity score (perceptual hash, SSCD cosine) proves the same *scene* or
*photograph*, not the same file:

* identical pixels with different metadata is a different file (one may carry
  EXIF/XMP/ICC the other lacks);
* a re-encoded or rescaled member is a different version; if the library copy
  is not the same bytes, the archive may be the only copy of that encode;
* the earlier pipeline called one archive CONTAINED from SSCD scores alone
  (648/648 members above the cosine threshold). A later probe of the same
  archive found all 648 members differed in size, 356 were pixel-identical and
  292 were not (252 of those with the same dimensions). The old report's "506
  pixel-identical" came from the SSCD score, not from pixels. That archive
  must not be quarantined on that verdict.

The trade-off is deliberate: a false PARTIAL only costs disk space, while a
false CONTAINED can move content out of the library. The library is never
written; listing is cheap (archive headers) and only members without a header
CRC are extracted, into scratch under the work directory, which is deleted.

Everything here works on library-relative paths; absolute paths are built at
the I/O edge through ``cfg.lib``. Folders named in ``cfg.exclude`` never appear
in a result.
"""
from __future__ import annotations

import hashlib
import os
import re
import shutil
import subprocess
import tempfile
import zlib
from collections import defaultdict
from typing import Iterable

from . import paths as P
from .catalog import Catalog, MediaFile
from .config import Config

# ---------------------------------------------------------------- containers
# A detected container, and the extensions it may legitimately carry.
ALLOWED_EXT: dict[str, set[str]] = {
    "JPEG": {".jpg", ".jpeg", ".jpe", ".jfif"},
    "PNG": {".png"},
    "GIF": {".gif"},
    "WEBP": {".webp"},
    "BMP": {".bmp"},
    "TIFF": {".tif", ".tiff"},
    "PSD": {".psd"},
    "AVIF": {".avif"},
    "HEIC": {".heic", ".heif"},
    # A generic HEIF brand is not enough to choose a name (AVIF shares it), so
    # such a file is reported without a rename suggestion (no FIX_EXT entry).
    "HEIF": {".heic", ".heif", ".avif", ".hif"},
    "MP4": {".mp4", ".m4v", ".mov"},
    "QUICKTIME": {".mov", ".mp4"},
    "AVI": {".avi"},
    "MATROSKA": {".mkv", ".webm"},
    "ASF": {".wmv", ".asf"},
    "RAR": {".rar"},
    "ZIP": {".zip"},
    "7Z": {".7z"},
}

# The extension a rename should give, by detected container.
FIX_EXT: dict[str, str] = {
    "JPEG": ".jpg", "PNG": ".png", "GIF": ".gif", "WEBP": ".webp", "BMP": ".bmp",
    "TIFF": ".tif", "PSD": ".psd", "AVIF": ".avif", "HEIC": ".heic",
    "MP4": ".mp4", "QUICKTIME": ".mov", "AVI": ".avi", "MATROSKA": ".mkv",
    "ASF": ".wmv", "RAR": ".rar", "ZIP": ".zip", "7Z": ".7z",
}

# Containers with no known extension: reported, but no rename is suggested.
_UNKNOWN_CONTAINERS = {"UNKNOWN", "EMPTY", "UNREADABLE"}

# Media extensions not covered by ``MediaCfg`` but seen in a library and worth
# checking (a Photoshop document, an iPhone still, a partial download).
_EXTRA_MEDIA_EXT = {".psd", ".avif", ".heic", ".heif", ".part", ".crdownload", ".tmp"}

# A partial download keeps its own extension: renaming "photo.jpg.part" to
# "photo.jpg" would publish a truncated image and make the name
# "photo.jpg.jpg" (stem + fix extension).
_PARTIAL_DOWNLOAD_EXT = {".part", ".crdownload", ".tmp"}

# Members that belong to the operating system or the packaging tool, not to the
# content. They are ignored for CONTAINED but counted and reported.
_JUNK_BASENAMES = {"thumbs.db", "ehthumbs.db", "desktop.ini", ".ds_store"}
_JUNK_DIR = "__macosx/"

_SEVENZIP_DEFAULT = "~/shashin-env/bin/7zz"
_SEVENZIP_ENV = "SHASHIN_7ZZ"
_DUMMY_PASSWORD = "shashin-no-password"  # so 7zz never prompts; encrypted files stay unverified
_KEY_LINE = re.compile(r"^([A-Za-z0-9 ]+?) = (.*)$")
# Anchored on whole words: the bare "aes" also matches a path such as
# "Caesar.zip" in a 7zz error line and would mislabel an ERROR as ENCRYPTED.
_PASSWORD_HINT = re.compile(r"(?i)\b(?:password|encrypted)\b")


# ---------------------------------------------------------------- helpers
def _excluded(cfg: Config, relpath: str) -> bool:
    """True when the path lies in a folder the config excludes."""
    return any(P.is_under(relpath, e) for e in cfg.exclude)


def _sevenzip_path(sevenzip: str | None = None) -> str:
    """Locate the 7zz binary; ``SHASHIN_7ZZ`` overrides the default."""
    cand = sevenzip or os.environ.get(_SEVENZIP_ENV) or os.path.expanduser(_SEVENZIP_DEFAULT)
    if os.path.isfile(cand) or shutil.which(cand):
        return cand
    raise FileNotFoundError(
        f"7zz not found ({cand!r}); install 7-Zip or set ${_SEVENZIP_ENV} to the binary")


def _ftyp_container(head: bytes) -> str:
    """Container of an ISO-BMFF file from its ``ftyp`` box.

    The major brand alone is not enough: an AVIF file may carry the generic HEIF
    major brand ``mif1`` with ``avif`` among its compatible brands, and a HEIF
    sequence uses ``msf1``. The compatible brands decide. A file identified only
    by a generic HEIF brand is ``HEIF``; it has no ``FIX_EXT`` entry, so it is
    reported but never renamed on the brand alone.
    """
    size = int.from_bytes(head[0:4], "big") if len(head) >= 8 else 0
    end = min(size if size >= 16 else len(head), len(head))
    brands = {head[8:12]}
    off = 16
    while off + 4 <= end:
        brands.add(head[off:off + 4])
        off += 4
    if brands & {b"avif", b"avis"}:
        return "AVIF"
    if brands & {b"heic", b"heix", b"hevc", b"hevx", b"heim", b"heis"}:
        return "HEIC"
    if brands & {b"mif1", b"msf1", b"mif2", b"heif"}:
        return "HEIF"
    if b"qt  " in brands:
        return "QUICKTIME"
    return "MP4"


def sniff(path: str) -> str:
    """Identify a container from its leading bytes ('UNKNOWN'/'EMPTY'/'UNREADABLE')."""
    try:
        with open(path, "rb") as fh:
            head = fh.read(64)  # enough for ftyp + several compatible brands
    except OSError:
        return "UNREADABLE"
    if head[:3] == b"\xff\xd8\xff":
        return "JPEG"
    if head[:8] == b"\x89PNG\r\n\x1a\n":
        return "PNG"
    if head[:6] in (b"GIF87a", b"GIF89a"):
        return "GIF"
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return "WEBP"
    if head[:2] == b"BM":
        return "BMP"
    if head[:4] in (b"II*\x00", b"MM\x00*"):
        return "TIFF"
    if head[:4] == b"8BPS":
        return "PSD"
    if head[4:8] == b"ftyp":
        return _ftyp_container(head)
    if head[:4] == b"RIFF" and head[8:12] == b"AVI ":
        return "AVI"
    if head[:4] == b"\x1a\x45\xdf\xa3":
        return "MATROSKA"
    if head[:4] == b"0&\xb2u":
        return "ASF"
    if head[:7] == b"Rar!\x1a\x07\x00" or head[:8] == b"Rar!\x1a\x07\x01\x00":
        return "RAR"
    if head[:2] == b"PK":
        return "ZIP"
    if head[:6] == b"7z\xbc\xaf\x27\x1c":
        return "7Z"
    if not head:
        return "EMPTY"
    return "UNKNOWN"


def format_mismatches(cfg: Config, cat: Catalog) -> list[dict]:
    """Files whose extension disagrees with the real container.

    Returns ``[{rel, ext, sniffed, fix_ext}]``, sorted by path. ``fix_ext`` is
    the extension a rename should give, or ``''`` when no rename is safe: the
    container is unknown/empty/unreadable, the identification rests on a generic
    HEIF brand alone, or the file is a partial download (``.part``,
    ``.crdownload``, ``.tmp``) that must not be published under a media name.

    Only files that claim to be media (or archives) are inspected, and folders
    in ``cfg.exclude`` are skipped.
    """
    exts = (set(cfg.media.image_exts) | set(cfg.media.video_exts)
            | set(cfg.media.archive_exts) | _EXTRA_MEDIA_EXT)
    out: list[dict] = []
    for f in sorted(cat, key=lambda m: m.rel):
        if f.ext not in exts or _excluded(cfg, f.rel):
            continue
        detected = sniff(cfg.lib.abs(f.rel))
        allowed = ALLOWED_EXT.get(detected)
        mismatch = detected in _UNKNOWN_CONTAINERS or (allowed is not None and f.ext not in allowed)
        if not mismatch:
            continue
        fix_ext = ""
        if detected not in _UNKNOWN_CONTAINERS and f.ext not in _PARTIAL_DOWNLOAD_EXT:
            fix_ext = FIX_EXT.get(detected, "")
        out.append({"rel": f.rel, "ext": f.ext, "sniffed": detected, "fix_ext": fix_ext})
    return out


def advert_images(cfg: Config, cat: Catalog) -> list[str]:
    """Library-relative paths of advert images named by ``cfg.ad_patterns``.

    The patterns are file-name regexes (the local config names them); folders in
    ``cfg.exclude`` are skipped.
    """
    rx = cfg.ad_rx
    if not rx:
        return []
    return sorted(f.rel for f in cat
                  if not _excluded(cfg, f.rel) and any(r.search(f.name) for r in rx))


# ---------------------------------------------------------------- archives
def _parse_listing(text: str) -> list[dict]:
    """Parse ``7zz l -slt`` output into media-neutral entry dicts."""
    entries: list[dict] = []
    for block in text.split("\n\n"):
        d: dict[str, str] = {}
        for line in block.splitlines():
            m = _KEY_LINE.match(line)
            if m:
                d[m.group(1)] = m.group(2)
        if "Path" not in d or "Size" not in d:
            continue
        if d.get("Folder") == "+" or (d.get("Attributes") or "").startswith("D"):
            continue  # a directory entry
        try:
            size = int(d["Size"])
        except ValueError:
            size = 0
        entries.append({
            "path": d["Path"].replace("\\", "/"),
            "size": size,
            "crc": (d.get("CRC") or "").strip().lower(),
            "encrypted": (d.get("Encrypted") or "").strip() == "+",
        })
    return entries


def list_archive(sevenzip: str, path: str, timeout: float = 600) -> tuple[list[dict] | None, str]:
    """List an archive read-only. Returns ``(entries, '')`` or ``(None, note)``.

    A dummy password is always supplied and stdin is closed, so an encrypted
    archive can never turn the listing into an interactive prompt. On failure
    the whole *diagnostics* text is returned (whitespace-collapsed, truncated):
    a header-encrypted archive reports "Cannot open encrypted archive. Wrong
    password?" on stderr, after which 7zz only prints a summary such as
    "Errors: 1". The stdout listing is not used for the diagnosis: it carries a
    normal "Encrypted = -" field for every plain member and would mislabel a
    merely truncated archive as encrypted. When 7zz prints no stderr at all, the
    non-field lines of stdout are used instead.
    """
    try:
        proc = subprocess.run(
            [sevenzip, "l", "-slt", "-sccUTF-8", f"-p{_DUMMY_PASSWORD}", "--", path],
            capture_output=True, stdin=subprocess.DEVNULL, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return None, f"{type(exc).__name__}: {exc}"
    text = proc.stdout.decode("utf-8", "replace")
    if proc.returncode not in (0, 1):
        diagnostics = proc.stderr.decode("utf-8", "replace")
        line = " ".join(diagnostics.split())
        if not line:  # some 7zz builds report only a summary on stdout
            plain = [ln for ln in text.splitlines() if " = " not in ln and ln.strip()]
            line = " ".join(" ".join(plain).split())
        return None, f"7zz rc={proc.returncode}: {line[:600]}"
    return _parse_listing(text), ""


def _crc32_file(path: str) -> str:
    h = 0
    try:
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h = zlib.crc32(chunk, h)
    except OSError:
        return ""
    return f"{h & 0xFFFFFFFF:08x}"


def _blake2b_file(path: str) -> str:
    h = hashlib.blake2b(digest_size=32)
    try:
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
    except OSError:
        return ""
    return h.hexdigest()


def _extract_member(sevenzip: str, archive: str, entry: str, tmpdir: str) -> bytes | None:
    """Extract one member into ``tmpdir`` and return its bytes (None on failure).

    Used only for members whose archive header has no CRC. 7zz is given the
    entry path as a positional argument: an ``-i!*.jpg`` include filter matched
    nothing in archives whose entries sit under a folder.
    """
    dest = tempfile.mkdtemp(prefix="member-", dir=tmpdir)
    try:
        proc = subprocess.run(
            [sevenzip, "x", "-y", "-sccUTF-8", f"-p{_DUMMY_PASSWORD}", f"-o{dest}", "--",
             archive, entry],
            capture_output=True, stdin=subprocess.DEVNULL, timeout=1800)
        if proc.returncode not in (0, 1):
            return None
        for dp, _dn, fn in os.walk(dest):
            for name in fn:
                p = os.path.join(dp, name)
                with open(p, "rb") as fh:
                    return fh.read()
        return None
    except (OSError, subprocess.TimeoutExpired):
        return None
    finally:
        shutil.rmtree(dest, ignore_errors=True)


def _cached(cache: dict[str, str], abspath: str, fn) -> str:
    """Memoise a file digest by absolute path (an unreadable file hashes to '')."""
    if abspath not in cache:
        cache[abspath] = fn(abspath)
    return cache[abspath]


def _count_matched(entries: Iterable[dict], by_size: dict[int, list[str]], cfg: Config,
                   sevenzip: str, archive_abs: str, tmpdir: str,
                   crc_cache: dict[str, str], hash_cache: dict[str, str]) -> int:
    """How many of these member entries have a byte-identical library file."""
    matched = 0
    for e in entries:
        candidates = by_size.get(e["size"])
        if not candidates:
            continue
        if e["crc"]:
            if any(_cached(crc_cache, cfg.lib.abs(rel), _crc32_file) == e["crc"]
                   for rel in candidates):
                matched += 1
        else:
            data = _extract_member(sevenzip, archive_abs, e["path"], tmpdir)
            if data is None:
                continue
            digest = hashlib.blake2b(data, digest_size=32).hexdigest()
            if any(_cached(hash_cache, cfg.lib.abs(rel), _blake2b_file) == digest
                   for rel in candidates):
                matched += 1
    return matched


def _entry_ext(path: str) -> str:
    """Lower-case extension of an archive member path ('' when it has none)."""
    return os.path.splitext(path.replace("\\", "/"))[1].lower()


def _is_junk(path: str) -> bool:
    """True for OS/packaging droppings, which are not archive content."""
    p = path.replace("\\", "/").casefold()
    base = p.rsplit("/", 1)[-1]
    return (base in _JUNK_BASENAMES or p.startswith(_JUNK_DIR)
            or ("/" + _JUNK_DIR) in p)


def _short(text: str, limit: int = 400) -> str:
    """Whitespace-collapsed, truncated text safe for a CSV/note field."""
    return " ".join(text.split())[:limit]


def _audit_one(cfg: Config, f: MediaFile, by_size: dict[int, list[str]], sevenzip: str,
               archive_exts: set[str], tmpdir: str, crc_cache: dict[str, str],
               hash_cache: dict[str, str]) -> dict:
    row = {"rel": f.rel, "status": "ERROR", "members": 0, "matched": 0,
           "frac": 0.0, "size": f.size, "junk": 0, "note": ""}
    archive_abs = cfg.lib.abs(f.rel)
    if not os.path.isfile(archive_abs):
        row["note"] = "archive file is missing"
        return row
    entries, note = list_archive(sevenzip, archive_abs)
    if entries is None:
        if _PASSWORD_HINT.search(note):
            row["status"] = "ENCRYPTED"
            row["note"] = _short("header encrypted or password-protected; contents unverified: "
                                 + note)
        else:
            row["status"] = "ERROR"
            row["note"] = _short(note)
        return row

    junk = [e for e in entries if _is_junk(e["path"])]
    members = [e for e in entries if not _is_junk(e["path"])]
    row["junk"] = len(junk)
    row["members"] = len(members)
    junk_note = f"; {len(junk)} junk entries ignored" if junk else ""
    if not members:
        row["status"] = "PARTIAL"
        row["note"] = "archive holds no content members" + junk_note
        return row

    locked = [e for e in members if e["encrypted"]]
    readable = [e for e in members if not e["encrypted"]]
    matched = _count_matched(readable, by_size, cfg, sevenzip, archive_abs, tmpdir,
                             crc_cache, hash_cache)
    row["matched"] = matched
    if locked:
        row["status"] = "ENCRYPTED"
        row["frac"] = round(matched / len(readable), 4) if readable else 0.0
        row["note"] = _short(f"{len(locked)} of {len(members)} members are password-protected; "
                             "contents unverified" + junk_note)
        return row

    nested = [e for e in members if _entry_ext(e["path"]) in archive_exts]
    if nested:
        row["status"] = "PARTIAL"
        row["frac"] = round(matched / len(members), 4)
        row["note"] = _short(f"{len(nested)} nested archive member(s); container content is "
                             "not verified as files" + junk_note)
        return row

    row["frac"] = round(matched / len(members), 4)
    missing = len(members) - matched
    if missing:
        row["status"] = "PARTIAL"
        row["note"] = _short(f"{missing} of {len(members)} members have no byte-identical "
                             "library file" + junk_note)
    else:
        row["status"] = "CONTAINED"
        row["note"] = _short(f"all {len(members)} members byte-identical to library files"
                             + junk_note)
    return row


def audit_archives(cfg: Config, cat: Catalog, sevenzip: str | None = None) -> list[dict]:
    """Archive redundancy, decided by byte equality (see the module docstring).

    Returns one row per archive, sorted by path::

        {rel, status: CONTAINED|PARTIAL|ENCRYPTED|ERROR,
         members, matched, frac, size, junk, note}

    ``members`` is the number of non-directory, non-junk entries of **any**
    extension. ``matched`` is how many of those have a byte-identical library
    file (same size and same CRC32, or same content hash when the header carries
    no CRC), against the whole catalog, not only media. ``junk`` counts ignored
    OS/packaging droppings. ``CONTAINED`` requires ``matched == members`` with
    at least one member, no password-protected member and no nested archive;
    then **every** member is already in the library byte for byte. A nested
    archive or an unmatched member of an unknown type is ``PARTIAL``: its
    content is not verified. ``ENCRYPTED`` means the contents (or the member
    names, for a header-encrypted archive) cannot be verified without the
    password, so the archive is never contained. ``ERROR`` is a listing failure.
    """
    sevenzip = _sevenzip_path(sevenzip)
    archive_exts = set(cfg.media.archive_exts)

    # Any catalog file can be the counterpart of an archive member: a RAW file,
    # a sidecar or a text file in an archive must be provably present too.
    by_size: dict[int, list[str]] = defaultdict(list)
    for mf in cat:
        if not _excluded(cfg, mf.rel):
            by_size[mf.size].append(mf.rel)

    archives = sorted((mf for mf in cat
                       if mf.kind == "archive" and not _excluded(cfg, mf.rel)),
                      key=lambda mf: mf.rel)
    crc_cache: dict[str, str] = {}
    hash_cache: dict[str, str] = {}
    rows: list[dict] = []
    os.makedirs(os.path.join(cfg.work, "audit", "tmp"), exist_ok=True)
    tmpdir = tempfile.mkdtemp(prefix="archives-", dir=os.path.join(cfg.work, "audit", "tmp"))
    try:
        for mf in archives:
            rows.append(_audit_one(cfg, mf, by_size, sevenzip, archive_exts, tmpdir,
                                   crc_cache, hash_cache))
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)
    return rows
