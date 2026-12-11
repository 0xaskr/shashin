"""shashin audit: read-only format, archive and advert checks.

Writes CSVs under ``<workdir>/audit`` and prints counts. Nothing is renamed or
moved here: a plan applies the fixes after review.
"""
from __future__ import annotations

import csv
import os
from collections import Counter


def add_parser(sub) -> None:
    p = sub.add_parser(
        "audit", help="read-only: extension vs container, redundant archives, advert images")
    p.add_argument("--formats", action="store_true", help="extension/container mismatches")
    p.add_argument("--archives", action="store_true",
                   help="archives whose whole content is already in the library (needs 7zz)")
    p.add_argument("--ads", action="store_true", help="advert images named by cfg.ad_patterns")
    p.add_argument("--catalog", help="catalog path (default <workdir>/catalog.jsonl)")
    p.set_defaults(func=run)


def _write_csv(path: str, columns: list[str], rows: list[dict]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=columns)
        w.writeheader()
        for row in rows:
            w.writerow({c: row.get(c, "") for c in columns})


def run(cfg, args) -> int:
    from .. import audit
    from ..catalog import Catalog

    cat_path = args.catalog or Catalog.default_path(cfg)
    if not os.path.exists(cat_path):
        print(f"catalog not found: {cat_path}")
        print("run 'shashin scan' or 'shashin import-legacy' first")
        return 2
    cat = Catalog.load(cat_path)

    formats = args.formats or not (args.formats or args.archives or args.ads)
    do_archives = args.archives or not (args.formats or args.archives or args.ads)
    ads = args.ads or not (args.formats or args.archives or args.ads)
    outdir = os.path.join(cfg.work, "audit")
    os.makedirs(outdir, exist_ok=True)

    if formats:
        rows = audit.format_mismatches(cfg, cat)
        out = os.path.join(outdir, "formats.csv")
        _write_csv(out, ["rel", "ext", "sniffed", "fix_ext"], rows)
        renames = sum(1 for r in rows if r["fix_ext"])
        print(f"format mismatches: {len(rows)} ({renames} renamable) -> {out}")

    if ads:
        rels = audit.advert_images(cfg, cat)
        out = os.path.join(outdir, "ads.csv")
        _write_csv(out, ["rel"], [{"rel": r} for r in rels])
        print(f"advert images: {len(rels)} -> {out}")

    if do_archives:
        try:
            rows = audit.audit_archives(cfg, cat)
        except FileNotFoundError as exc:
            print(f"archives: skipped ({exc})")
            return 2
        out = os.path.join(outdir, "archives.csv")
        _write_csv(out, ["rel", "status", "members", "matched", "frac", "size", "junk", "note"],
                   rows)
        counts = Counter(r["status"] for r in rows)
        print(f"archives: {len(rows)} -> {out}")
        for status, n in sorted(counts.items()):
            print(f"  {status:10} {n}")
        contained = [r for r in rows if r["status"] == "CONTAINED"]
        if contained:
            gb = sum(r["size"] for r in contained) / 2**30
            print(f"  quarantine candidates: {len(contained)} archives, {gb:.2f} GiB "
                  "(every member byte-identical)")
        partial = [r for r in rows if r["status"] == "PARTIAL"]
        if partial:
            print(f"  {len(partial)} archive(s) PARTIAL: keep them; similarity or pixel equality "
                  "does not authorize quarantine")
    return 0
