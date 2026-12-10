"""shashin video: duplicate-video report (read-only)."""
from __future__ import annotations

import csv
import json
from collections import Counter

FIELDS = ["kind", "a", "b", "keeper", "size_a", "size_b", "delta", "duration_a",
          "duration_b", "evidence"]


def add_parser(sub) -> None:
    p = sub.add_parser("video", help="find duplicate videos (identical / metadata-only / "
                                    "re-encode) and write <workdir>/video/dups.csv; read-only")
    p.add_argument("--catalog", help="catalog path (default <workdir>/catalog.jsonl)")
    p.add_argument("--out", help="CSV output (default <workdir>/video/dups.csv)")
    p.add_argument("--no-frames", action="store_true",
                   help="skip the re-encode frame verification (much faster)")
    p.add_argument("--max-frame-pairs", type=int, default=None,
                   help="stop after this many re-encode candidate pairs (runtime limit)")
    p.set_defaults(func=run)


def run(cfg, args) -> int:
    from ..catalog import Catalog
    from ..video import find_duplicates
    path = args.catalog or Catalog.default_path(cfg)
    cat = Catalog.load(path)
    stats: dict = {}
    dups = find_duplicates(cfg, cat, with_frames=not args.no_frames,
                           max_frame_pairs=args.max_frame_pairs, stats=stats)
    out = args.out or cfg.workpath("video", "dups.csv")
    counts = Counter(d.kind for d in dups)
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        for d in dups:
            a, b = cat.get(d.a), cat.get(d.b)
            row = {"kind": d.kind, "a": d.a, "b": d.b, "keeper": d.keeper,
                   "size_a": a.size if a else "", "size_b": b.size if b else "",
                   "delta": (b.size - a.size) if a and b else "",
                   "duration_a": a.duration if a else "", "duration_b": b.duration if b else "",
                   "evidence": json.dumps(d.evidence, ensure_ascii=False, sort_keys=True)}
            w.writerow(row)
    print(f"{stats.get('videos', len(cat.videos()))} videos; {len(dups)} duplicate pairs -> {out}")
    for kind in ("identical", "metadata-only", "reencode"):
        print(f"  {kind:14} {counts.get(kind, 0)}")
    print(f"  identical groups {stats.get('identical_groups', 0)}; "
          f"near-size candidate pairs {stats.get('near_size_pairs', 0)}")
    print(f"  re-encode candidates {stats.get('reencode_candidates', 0)}; "
          + ("frames skipped (--no-frames)" if args.no_frames else
             f"frame-checked {stats.get('frame_checked', 0)}, "
             f"skipped {stats.get('frame_skipped', 0)}"))
    if stats.get("unreadable"):
        print(f"  unreadable files {stats['unreadable']}")
    return 0
