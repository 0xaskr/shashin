"""shashin hash: full-content hashes of duplicate candidates, stored in the catalog.

Reads only the files that share their (kind, size) with another file and lack a
fresh hash; the library is only read. Unlike ``scan --hash`` this keeps every fact
already in the catalog (legacy import, quality metrics).
"""
from __future__ import annotations

import os
import sys


def add_parser(sub) -> None:
    p = sub.add_parser("hash", help="hash same-size duplicate candidates in full and store the hashes in the catalog")
    p.add_argument("--catalog", help="catalog path (default <workdir>/catalog.jsonl)")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--force", action="store_true", help="rehash candidates that already have a hash")
    p.set_defaults(func=run)


def run(cfg, args) -> int:
    from ..catalog import Catalog
    from ..hashing import candidates, fill_hashes, identical_groups

    path = args.catalog or Catalog.default_path(cfg)
    if not os.path.exists(path):
        print(f"hash: no catalog at {path}; run 'shashin scan' first", file=sys.stderr)
        return 1
    cat = Catalog.load(path)
    cand = candidates(cat)
    todo = sum(1 for r in cand if not cat[r].hash or args.force)
    print(f"{len(cand)} candidates, {todo} to hash "
          f"({sum(cat[r].size for r in cand if not cat[r].hash or args.force) / 2**30:.2f} GiB)")
    n = fill_hashes(cfg, cat, cand, workers=args.workers, force=args.force)
    cat.save(path)
    groups = identical_groups(cat)
    by_kind: dict[str, list[int]] = {}
    for g in groups:
        k = cat[g[0]].kind
        by_kind.setdefault(k, [0, 0])
        by_kind[k][0] += 1
        by_kind[k][1] += len(g) - 1
    print(f"hashed {n['hashed']}, reused {n['reused']}, errors {n['errors']} -> {path}")
    for k, (ng, extra) in sorted(by_kind.items()):
        print(f"  {k:8} {ng} identical groups, {extra} extra copies")
    return 1 if n["errors"] else 0
