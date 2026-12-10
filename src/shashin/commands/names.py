"""shashin names: find garbled (mojibake) names and suggest decoded names (read-only)."""
from __future__ import annotations

import csv

FIELDS = ["kind", "path", "component", "decoded", "method", "confidence",
          "sibling_conflict", "decoded_path", "fragments", "markers", "detected_by",
          "evidence", "alternatives"]


def add_parser(sub) -> None:
    p = sub.add_parser("names", help="find garbled names and suggest decodes, writing "
                                    "<workdir>/names/fixes.csv; read-only")
    p.add_argument("--catalog", help="catalog path (default <workdir>/catalog.jsonl)")
    p.add_argument("--out", help="CSV output (default <workdir>/names/fixes.csv)")
    p.set_defaults(func=run)


def run(cfg, args) -> int:
    from ..catalog import Catalog
    from ..naming import scan_names
    path = args.catalog or Catalog.default_path(cfg)
    cat = Catalog.load(path)
    stats: dict = {}
    rows = scan_names(cfg, cat, stats)
    out = args.out or cfg.workpath("names", "fixes.csv")
    with open(out, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({f: getattr(r, f) for f in FIELDS})
    print(f"scanned {stats.get('dirs', 0)} dirs, {stats.get('files', 0)} files"
          f" (excluded {stats.get('excluded', 0)}); flagged {stats.get('flagged', 0)}; "
          f"written {len(rows)} rows -> {out}")
    print(f"  by confidence: {stats.get('by_confidence', {})}")
    print(f"  by kind: {stats.get('by_kind', {})}")
    print(f"  by method: {stats.get('by_method', {})}")
    print(f"  rows with sibling conflicts: {stats.get('conflicts', 0)}")
    print(f"  dropped weak/utf8 candidates (decode not corroborated): {stats.get('dropped', 0)}")
    return 0
