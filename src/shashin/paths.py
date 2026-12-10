"""Path conventions.

Inside shashin every library file is named by its *relative path*: relative to the
library root, ``/``-separated, NFC-normalised, original case kept. Native absolute
paths appear only at the edges (scan, embed, apply) and are built through ``Root``.

The library lives on NTFS, so two names collide when they are equal after NFC and
case folding; ``key()`` gives that comparison key.
"""
from __future__ import annotations

import os
import re
import unicodedata
from dataclasses import dataclass

_DRIVE = re.compile(r"^([A-Za-z]):[\\/]")


def nfc(s: str) -> str:
    return unicodedata.normalize("NFC", s)


def rel(p: str) -> str:
    """Normalise a relative path: '/' separators, NFC, no leading/trailing '/'."""
    p = nfc(p.replace("\\", "/")).strip("/")
    while "//" in p:
        p = p.replace("//", "/")
    return p


def key(p: str) -> str:
    """Collision key on a case-insensitive, NFC filesystem (NTFS)."""
    return rel(p).casefold()


_RESERVED = re.compile(r"^(con|prn|aux|nul|com[1-9¹²³]|lpt[1-9¹²³])(\..*)?$", re.I)
_ILLEGAL = re.compile(r'[<>:"|?*\x00-\x1f]')


class UnsafePath(ValueError):
    """A relative path that could leave its root or is not a valid NTFS name."""


def check_rel(p: str, strict: bool = True) -> str:
    """Validate a relative path from a plan or a log; return it normalised.

    Always rejected, because the path could leave its root or name something else:
    empty paths, absolute paths (leading '/', drive letters, UNC), '.' and '..'
    components, ':' anywhere (drive prefixes and NTFS alternate data streams), NUL.

    ``strict`` (for names a plan *creates*) also rejects what NTFS cannot store or
    silently changes: other illegal characters, a component ending in '.' or ' ',
    and reserved device names (CON, NUL, COM1, LPT1, ... with or without extension).
    Sources (existing files) are checked with ``strict=False``.
    """
    if not isinstance(p, str) or not p:
        raise UnsafePath("unsafe path: empty path")
    raw = p.replace("\\", "/")
    if raw.startswith("/") or _DRIVE.match(p) or ":" in raw or "\x00" in raw:
        raise UnsafePath(f"unsafe path: not a plain relative path: {p!r}")
    r = rel(raw)
    if not r:
        raise UnsafePath("unsafe path: empty path")
    for c in r.split("/"):
        if c in (".", ".."):
            raise UnsafePath(f"unsafe path: '{c}' component in {p!r}")
        if strict:
            if _ILLEGAL.search(c):
                raise UnsafePath(f"unsafe path: illegal character in {p!r}")
            if c != c.rstrip(". "):
                raise UnsafePath(f"unsafe path: component ends in '.' or space in {p!r}")
            if _RESERVED.match(c):
                raise UnsafePath(f"unsafe path: reserved device name in {p!r}")
    return r


def parent(p: str) -> str:
    p = rel(p)
    i = p.rfind("/")
    return p[:i] if i >= 0 else ""


def name(p: str) -> str:
    p = rel(p)
    return p[p.rfind("/") + 1:]


def stem(p: str) -> str:
    n = name(p)
    i = n.rfind(".")
    return n[:i] if i > 0 else n


def suffix(p: str) -> str:
    """Lower-case extension with the dot, '' when there is none."""
    n = name(p)
    i = n.rfind(".")
    return n[i:].lower() if i > 0 else ""


def join(*parts: str) -> str:
    return rel("/".join(x for x in parts if x))


def parts(p: str) -> list[str]:
    p = rel(p)
    return p.split("/") if p else []


def ancestors(p: str) -> list[str]:
    """'a/b/c' -> ['a', 'a/b'] (proper ancestors, outermost first)."""
    ps = parts(p)
    return ["/".join(ps[:i]) for i in range(1, len(ps))]


def is_under(p: str, folder: str) -> bool:
    """True when p is folder itself or inside it (case-insensitive)."""
    kp, kf = key(p), key(folder)
    return kf == "" or kp == kf or kp.startswith(kf + "/")


def native(path: str) -> str:
    """Native form of an absolute path given in Windows or POSIX form.

    Under WSL/Linux a Windows path 'C:\\x\\y' becomes '/mnt/c/x/y'; on Windows a
    '/mnt/c/x' path becomes 'C:\\x'. Other paths are returned unchanged.
    """
    if os.name == "nt":
        m = re.match(r"^/mnt/([a-zA-Z])/(.*)$", path)
        if m:
            return f"{m.group(1).upper()}:\\" + m.group(2).replace("/", "\\")
        return path
    m = _DRIVE.match(path)
    if m:
        return f"/mnt/{m.group(1).lower()}/" + path[3:].replace("\\", "/")
    return path


@dataclass(frozen=True)
class Root:
    """A tree on disk (the library or the quarantine) addressed by relative paths."""

    path: str  # as configured, Windows or POSIX form

    @property
    def native(self) -> str:
        return native(self.path).rstrip("\\/")

    def abs(self, relpath: str) -> str:
        """Native absolute path of a relative path; never outside the root.

        Raises ``UnsafePath`` for '..', absolute paths, drive prefixes and ':'
        (see ``check_rel``), so a hand-edited plan cannot address other files.
        """
        if rel(relpath) == "":
            return self.native
        r = check_rel(relpath, strict=False)
        sep = "\\" if os.name == "nt" else "/"
        out = self.native + sep + r.replace("/", sep)
        base = os.path.normpath(self.native)
        if os.path.commonpath([base, os.path.normpath(out)]) != base:  # belt and braces
            raise UnsafePath(f"unsafe path: {relpath!r} resolves outside {self.path!r}")
        return out

    def to_rel(self, abspath: str) -> str | None:
        """Relative path of a native or foreign absolute path, None when outside."""
        a = native(abspath)
        base = self.native
        if os.name == "nt":
            a_cmp, b_cmp = a.lower(), base.lower()
        else:
            a_cmp, b_cmp = a, base
        if a_cmp == b_cmp:
            return ""
        for sep in ("/", "\\"):
            if a_cmp.startswith(b_cmp + sep):
                return rel(a[len(base) + 1:])
        return None
