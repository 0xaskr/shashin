"""shashin import-legacy: build the catalog from a fresh walk plus old scan outputs."""
from __future__ import annotations

import os


def add_parser(sub) -> None:
    p = sub.add_parser("import-legacy",
                       help="catalog = read-only walk + facts from the earlier scan CSVs; "
                            "also imports the earlier SSCD embeddings and multi-set folder list")
    p.add_argument("legacy_dir", nargs="?", help="old workspace holding inventory.csv and out/ "
                                                 "(default: config legacy_dir)")
    p.add_argument("--out", help="catalog path (default <workdir>/catalog.jsonl)")
    p.add_argument("--no-embeddings", action="store_true", help="skip the SSCD embedding import")
    p.set_defaults(func=run)


def run(cfg, args) -> int:
    from collections import Counter

    from ..catalog import Catalog
    from ..legacy import import_legacy, import_sscd_embeddings, multi_set_dirs
    src = args.legacy_dir or cfg.legacy_dir
    if not src:
        print("no legacy_dir given (argument or config)")
        return 2
    cat, stats = import_legacy(cfg, src)
    out = args.out or Catalog.default_path(cfg)
    cfg.workpath()
    cat.save(out)
    print(f"{len(cat)} files -> {out}")
    for k, n in sorted(Counter(f.kind for f in cat).items()):
        print(f"  {k:8} {n}")
    for k, n in sorted(stats.items()):
        print(f"  legacy {k:24} {n}")
    ms = sorted(multi_set_dirs(cfg, src))
    mp = os.path.join(cfg.work, "multi_set_dirs.txt")
    with open(mp, "w", encoding="utf-8") as f:
        f.write("\n".join(ms))
    print(f"{len(ms)} multi-set folders -> {mp}")
    if not args.no_embeddings:
        d, st = import_sscd_embeddings(cfg, src)
        print(f"sscd embeddings -> {d}: {dict(st)}")
    return 0
