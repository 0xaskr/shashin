"""shashin import-legacy: build the catalog from a fresh walk plus old scan outputs."""
from __future__ import annotations


def add_parser(sub) -> None:
    p = sub.add_parser("import-legacy", help="catalog = read-only walk + facts from the earlier scan CSVs")
    p.add_argument("legacy_dir", help="old workspace holding inventory.csv and out/")
    p.add_argument("--out", help="catalog path (default <workdir>/catalog.jsonl)")
    p.set_defaults(func=run)


def run(cfg, args) -> int:
    from collections import Counter

    from ..catalog import Catalog
    from ..legacy import import_legacy
    cat, stats = import_legacy(cfg, args.legacy_dir)
    out = args.out or Catalog.default_path(cfg)
    cfg.workpath()
    cat.save(out)
    print(f"{len(cat)} files -> {out}")
    for k, n in sorted(Counter(f.kind for f in cat).items()):
        print(f"  {k:8} {n}")
    for k, n in sorted(stats.items()):
        print(f"  legacy {k:24} {n}")
    return 0
