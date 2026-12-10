"""The catalog: one record per library file, and folder-level views.

Build it by scanning the library (``scan``) or by importing the legacy scan outputs
(``shashin.legacy``). It is saved as ``<workdir>/catalog.jsonl`` and is the single
source of per-file facts for every later step.
"""
from __future__ import annotations

import json
import os
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from functools import cached_property
from typing import Iterable, Iterator

from . import paths as P
from .config import Config


@dataclass
class MediaFile:
    rel: str                     # library-relative path, '/'-separated, NFC
    size: int = 0
    mtime: float = 0.0
    kind: str = "other"          # image | video | sidecar | archive | other
    width: int = 0
    height: int = 0
    taken: str = ""              # capture time 'YYYY-MM-DD HH:MM:SS' (EXIF DateTimeOriginal / video ctime)
    camera: str = ""             # EXIF model
    hash: str = ""               # full-content hash (blake2b), '' when unknown
    duration: float = 0.0        # videos, seconds
    extra: dict = field(default_factory=dict)  # anything else (quality metrics, format audit ...)

    @property
    def folder(self) -> str:
        return P.parent(self.rel)

    @property
    def name(self) -> str:
        return P.name(self.rel)

    @property
    def stem(self) -> str:
        return P.stem(self.rel)

    @property
    def ext(self) -> str:
        return P.suffix(self.rel)

    @property
    def pixels(self) -> int:
        return self.width * self.height

    @property
    def day(self) -> str:
        return self.taken[:10]


class Catalog:
    """All files of one library, keyed by relative path."""

    def __init__(self, files: Iterable[MediaFile] = ()):
        self.files: dict[str, MediaFile] = {}
        for f in files:
            self.add(f)

    # ------------------------------------------------------------- building
    def add(self, f: MediaFile) -> None:
        f.rel = P.rel(f.rel)
        self.files[f.rel] = f
        self.__dict__.pop("by_folder", None)
        self.__dict__.pop("_keys", None)

    def __len__(self) -> int:
        return len(self.files)

    def __iter__(self) -> Iterator[MediaFile]:
        return iter(self.files.values())

    def __contains__(self, rel: str) -> bool:
        return P.rel(rel) in self.files

    def get(self, rel: str) -> MediaFile | None:
        return self.files.get(P.rel(rel))

    def __getitem__(self, rel: str) -> MediaFile:
        return self.files[P.rel(rel)]

    # ------------------------------------------------------------- views
    @cached_property
    def by_folder(self) -> dict[str, list[MediaFile]]:
        d: dict[str, list[MediaFile]] = defaultdict(list)
        for f in self.files.values():
            d[f.folder].append(f)
        for v in d.values():
            v.sort(key=lambda f: f.rel)
        return dict(d)

    @cached_property
    def _keys(self) -> dict[str, str]:
        return {P.key(r): r for r in self.files}

    def lookup(self, rel: str) -> MediaFile | None:
        """Case-insensitive lookup (NTFS semantics)."""
        r = self._keys.get(P.key(rel))
        return self.files.get(r) if r else None

    def images(self, folder: str | None = None) -> list[MediaFile]:
        src = self.by_folder.get(folder, []) if folder is not None else self.files.values()
        return [f for f in src if f.kind == "image"]

    def videos(self, folder: str | None = None) -> list[MediaFile]:
        src = self.by_folder.get(folder, []) if folder is not None else self.files.values()
        return [f for f in src if f.kind == "video"]

    def folders(self) -> list[str]:
        """Every folder that holds files, plus all their ancestors (not the root)."""
        out = set()
        for d in self.by_folder:
            if d:
                out.add(d)
                out.update(P.ancestors(d + "/x"))
        out.discard("")
        return sorted(out)

    def subfolders(self, folder: str) -> list[str]:
        k = P.key(folder)
        return [d for d in self.folders() if P.key(P.parent(d)) == k]

    def sidecar_of(self, media_rel: str) -> MediaFile | None:
        """The 'X.xmp' next to 'X.jpg' (same folder, same stem, case-insensitive)."""
        f = self.get(media_rel)
        if not f:
            return None
        for s in self.by_folder.get(f.folder, []):
            if s.kind == "sidecar" and s.stem.casefold() == f.stem.casefold():
                return s
        return None

    # ------------------------------------------------------------- io
    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            for f in sorted(self.files.values(), key=lambda f: f.rel):
                fh.write(json.dumps(asdict(f), ensure_ascii=False) + "\n")
        os.replace(tmp, path)

    @classmethod
    def load(cls, path: str) -> "Catalog":
        c = cls()
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    c.add(MediaFile(**json.loads(line)))
        return c

    @classmethod
    def default_path(cls, cfg: Config) -> str:
        return os.path.join(cfg.work, "catalog.jsonl")


def scan(cfg: Config, with_hash: bool = False) -> Catalog:
    """Walk the library read-only and record every file (no image decoding).

    Image size and EXIF come from ``shashin.catalog_meta`` (optional, slower); the
    legacy importer fills them from earlier scans.
    """
    root = cfg.lib
    base = root.native
    cat = Catalog()
    for d, _dirs, files in os.walk(base):
        for n in files:
            ap = os.path.join(d, n)
            relp = root.to_rel(ap)
            if relp is None:
                continue
            try:
                st = os.stat(ap)
            except OSError:
                continue
            cat.add(MediaFile(rel=relp, size=st.st_size, mtime=st.st_mtime, kind=cfg.kind_of(relp)))
    if with_hash:
        from .hashing import fill_hashes  # lazy: hashing reads every byte
        fill_hashes(cfg, cat)
    return cat
