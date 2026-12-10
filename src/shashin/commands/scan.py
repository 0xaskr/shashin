"""shashin scan: walk the library (read-only) and write the catalog."""
from __future__ import annotations

from collections import Counter


def add_parser(sub) -> None:
    p = sub.add_parser("scan", help="walk the library read-only and write <workdir>/catalog.jsonl")
    p.add_argument("--hash", action="store_true", help="also compute full-content hashes (reads every byte)")
    p.add_argument("--out", help="catalog path (default <workdir>/catalog.jsonl)")
    p.set_defaults(func=run)


def run(cfg, args) -> int:
    from ..catalog import Catalog, scan
    cat = scan(cfg, with_hash=args.hash)
    out = args.out or Catalog.default_path(cfg)
    cfg.workpath()
    cat.save(out)
    kinds = Counter(f.kind for f in cat)
    print(f"{len(cat)} files -> {out}")
    for k, n in sorted(kinds.items()):
        print(f"  {k:8} {n}")
    return 0
