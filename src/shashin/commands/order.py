"""shashin order: series-aware order report and renumber suggestions (read-only)."""
from __future__ import annotations

import csv
import os
from collections import Counter, defaultdict

from .. import paths as P

FIELDS = ["dir", "n_images", "decision", "has_prefix", "series", "decisions", "notes"]
RENAME_FIELDS = ["dir", "old", "new"]


def add_parser(sub) -> None:
    p = sub.add_parser("order", help="check per-folder image order (series aware), suggest "
                                    "renumbering and write <workdir>/order/; read-only")
    p.add_argument("--catalog", help="catalog path (default <workdir>/catalog.jsonl)")
    p.add_argument("--out", help="output directory (default <workdir>/order)")
    p.add_argument("--min-images", type=int, default=4, help="skip smaller folders (default 4)")
    p.set_defaults(func=run)


def _excluded(cfg, folder: str) -> bool:
    return any(P.is_under(folder, p) for p in (getattr(cfg, "exclude", None) or []) if P.rel(p))


def _series(s) -> str:
    return "; ".join(f"{label}={n}@{day or '-'}[{kind}]" for label, n, day, kind in s)


def _decisions(ds) -> str:
    return "; ".join(f"{label}={verdict}" + (f"({why})" if why else "")
                     for label, verdict, _, _, why in ds)


def run(cfg, args) -> int:
    from ..catalog import Catalog
    from ..order import analyze, renumber
    path = args.catalog or Catalog.default_path(cfg)
    cat = Catalog.load(path)
    folders: dict[str, list] = defaultdict(list)
    for f in cat.images():
        if not _excluded(cfg, f.folder):
            folders[f.folder].append(f)
    outdir = args.out or os.path.join(cfg.work, "order")
    os.makedirs(outdir, exist_ok=True)
    rows, renames = [], []
    for folder in sorted(folders):
        imgs = sorted(folders[folder], key=lambda f: f.rel)
        if len(imgs) < args.min_images:
            continue
        names = [f.name for f in imgs]
        meta = {f.name: {"w": f.width, "h": f.height, "model": f.camera,
                         "dt": f.taken, "ext": f.ext} for f in imgs}
        res = analyze(names, meta, cfg)
        rows.append({"dir": folder, "n_images": len(names), "decision": res.decision,
                     "has_prefix": int(res.has_prefix), "series": _series(res.series),
                     "decisions": _decisions(res.decisions), "notes": " | ".join(res.notes)})
        if res.decision == "fix":
            for old, new in renumber(res.order, cfg.plan.prefix_digits).items():
                if old != new:
                    renames.append({"dir": folder, "old": old, "new": new})
    order_csv = os.path.join(outdir, "order.csv")
    with open(order_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    rename_csv = os.path.join(outdir, "renumber.csv")
    with open(rename_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=RENAME_FIELDS)
        w.writeheader()
        w.writerows(renames)
    counts = Counter(r["decision"] for r in rows)
    print(f"{len(rows)} folders analysed, {len(renames)} renames suggested -> {outdir}")
    for decision in ("fix", "gated", "review", "ambiguous", "ok"):
        print(f"  {decision:10} {counts.get(decision, 0)}")
    return 0
