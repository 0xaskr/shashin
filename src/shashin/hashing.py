"""Full-content hashes for duplicate candidates.

Byte-identical files are the strongest duplicate evidence, but hashing a 233 GiB
library in full is slow. Only files that could have a byte-identical twin are
hashed: two files can only be identical when they have the same size, so the
candidates are the files of a kind (image, video, archive) whose size occurs more
than once. Hashes already present in the catalog are kept unless the file's size
or mtime changed since they were recorded.

The digest is BLAKE2b with a 20-byte digest, the same as the earlier scripts, so
imported legacy hashes and new hashes compare directly.
"""
from __future__ import annotations

import hashlib
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

from .catalog import Catalog
from .config import Config

DIGEST_SIZE = 20
CHUNK = 1 << 22
HASHED_KINDS = ("image", "video", "archive")


def blake(path: str) -> str:
    """Hex BLAKE2b-160 of a file, or 'ERROR:<type>' when it cannot be read."""
    h = hashlib.blake2b(digest_size=DIGEST_SIZE)
    try:
        with open(path, "rb") as f:
            while True:
                b = f.read(CHUNK)
                if not b:
                    break
                h.update(b)
    except OSError as e:
        return f"ERROR:{type(e).__name__}"
    return h.hexdigest()


def candidates(cat: Catalog, kinds: tuple[str, ...] = HASHED_KINDS) -> list[str]:
    """Files that share their (kind, size) with another file, sorted."""
    by_size: dict[tuple[str, int], list[str]] = defaultdict(list)
    for f in cat:
        if f.kind in kinds and f.size > 0:
            by_size[(f.kind, f.size)].append(f.rel)
    return sorted(r for v in by_size.values() if len(v) > 1 for r in v)


def fill_hashes(cfg: Config, cat: Catalog, rels: list[str] | None = None,
                workers: int = 8, force: bool = False) -> dict[str, int]:
    """Hash candidates lacking a hash (all of ``rels`` when given). Read-only.

    Stores the digest in ``MediaFile.hash`` and the stamp it belongs to in
    ``extra["hash_stamp"] = [size, mtime]`` so a later run can tell stale hashes.
    Returns counts: hashed, reused, errors.
    """
    todo, reused = [], 0
    for r in (rels if rels is not None else candidates(cat)):
        f = cat.get(r)
        if f is None:
            continue
        stamp = f.extra.get("hash_stamp")
        fresh = f.hash and (stamp is None or list(stamp) == [f.size, f.mtime])
        if fresh and not force:
            reused += 1
            continue
        todo.append(f)
    root = cfg.lib
    with ThreadPoolExecutor(max(1, workers)) as ex:
        digests = list(ex.map(lambda f: blake(root.abs(f.rel)), todo))
    errors = 0
    for f, h in zip(todo, digests):
        if h.startswith("ERROR"):
            errors += 1
            f.extra["hash_error"] = h
            continue
        f.hash = h
        f.extra["hash_stamp"] = [f.size, f.mtime]
        f.extra.pop("hash_error", None)
    return {"hashed": len(todo) - errors, "reused": reused, "errors": errors}


def identical_groups(cat: Catalog, kinds: tuple[str, ...] = HASHED_KINDS) -> list[list[str]]:
    """Groups (size >= 2) of files with equal kind, size and full hash, sorted."""
    g: dict[tuple[str, int, str], list[str]] = defaultdict(list)
    for f in cat:
        if f.kind in kinds and f.hash and not f.hash.startswith("ERROR"):
            g[(f.kind, f.size, f.hash)].append(f.rel)
    return sorted(sorted(v) for v in g.values() if len(v) > 1)
