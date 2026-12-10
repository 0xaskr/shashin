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
        """Native absolute path of a relative path."""
        r = rel(relpath)
        if not r:
            return self.native
        sep = "\\" if os.name == "nt" else "/"
        return self.native + sep + r.replace("/", sep)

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
