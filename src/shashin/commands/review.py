"""shashin review: check a plan against the eleven plan invariants (read-only)."""
from __future__ import annotations

import csv
import json
import os


def add_parser(sub) -> None:
    p = sub.add_parser(
        "review", help="check a plan against the plan invariants (read-only, no file changes)")
    p.add_argument("--plan", help="plan directory (default <workdir>/plan)")
    p.add_argument("--catalog", help="catalog path (default <workdir>/catalog.jsonl when present)")
    p.add_argument("--groups", help="PhotoGroups directory (default <workdir>/photos when present)")
    p.add_argument("--units", help="units table (CSV or JSONL: folder,mode); default <plan>/units.csv")
    p.add_argument("--order", help="order decisions table (CSV or JSONL: folder,decision); "
                                   "default <plan>/order.csv")
    p.add_argument("--write", action="store_true",
                   help="write review_report.txt and review_report.json into the plan dir")
    p.add_argument("--json", action="store_true", help="print the report as JSON")
    p.set_defaults(func=run)


def _load_table(path: str) -> list[dict]:
    """Read a small table: JSONL (one object per line) or CSV with a header."""
    rows: list[dict] = []
    if path.lower().endswith((".jsonl", ".json")):
        with open(path, encoding="utf-8") as f:
            text = f.read().strip()
        if not text:
            return []
        if text.startswith("["):
            return list(json.loads(text))
        for line in text.splitlines():
            if line.strip():
                rows.append(json.loads(line))
        return rows
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rows.append({(k or "").strip(): (v or "").strip() for k, v in row.items()})
    return rows


def _maybe(path: str) -> str | None:
    return path if path and os.path.isfile(path) else None


def _units_from(path: str | None) -> list[dict] | None:
    if not path:
        return None
    out: list[dict] = []
    for row in _load_table(path):
        folder = row.get("folder") or row.get("dir") or row.get("path") or ""
        mode = row.get("mode") or row.get("state") or ""
        out.append({"folder": folder, "mode": mode})
    return out


def _order_from(path: str | None) -> dict[str, str] | None:
    if not path:
        return None
    out: dict[str, str] = {}
    for row in _load_table(path):
        folder = row.get("folder") or row.get("dir") or row.get("path") or ""
        if folder:
            out[folder] = row.get("decision") or row.get("mode") or row.get("order") or ""
    return out


def run(cfg, args) -> int:
    import os as _os

    from ..catalog import Catalog
    from ..photos.base import PhotoGroups
    from ..plan.model import Plan
    from ..plan.review import ReviewContext, review

    plan_dir = args.plan or _os.path.join(cfg.work, "plan")
    if not _os.path.isdir(plan_dir):
        print(f"no plan directory at {plan_dir}")
        return 2
    plan = Plan.load(plan_dir)

    catalog = None
    cat_path = args.catalog or Catalog.default_path(cfg)
    if _maybe(cat_path):
        catalog = Catalog.load(cat_path)
    else:
        print(f"note: no catalog at {cat_path}; op-level checks will be n/a")

    groups = None
    groups_dir = args.groups or _os.path.join(cfg.work, "photos")
    if _os.path.isfile(_os.path.join(groups_dir, "groups.csv")):
        groups = PhotoGroups.load(groups_dir)

    units_path = args.units or next(
        (p for p in (_os.path.join(plan_dir, "units.csv"),
                     _os.path.join(plan_dir, "units.jsonl"),
                     _os.path.join(cfg.work, "units.csv")) if _os.path.isfile(p)), None)
    order_path = args.order or next(
        (p for p in (_os.path.join(plan_dir, "order.csv"),
                     _os.path.join(plan_dir, "order.jsonl"),
                     _os.path.join(cfg.work, "order.csv")) if _os.path.isfile(p)), None)
    units = _units_from(units_path)
    order = _order_from(order_path)
    series = None
    meta = getattr(plan, "meta", None) or {}
    # a plan written by plan.builder carries its units/order/series in plan_meta.json
    if units is None and isinstance(meta.get("units"), list):
        units = [dict(u) for u in meta["units"] if isinstance(u, dict)]
    if order is None and isinstance(meta.get("order"), dict):
        # builder meta: {folder: {"decision", "series"}}; plan.review unwraps it
        order = dict(meta["order"])
    if isinstance(meta.get("series"), list):
        series = [list(s) for s in meta["series"] if isinstance(s, (list, tuple))]

    ctx = ReviewContext.from_cfg(cfg, plan, catalog=catalog, groups=groups,
                                 units=units, order=order, series=series)
    report = review(ctx)
    if args.json:
        print(json.dumps(report.to_json(), ensure_ascii=False, indent=1))
    else:
        print(report.to_text())
    if args.write:
        txt, js = report.save(plan_dir)
        print(f"written: {txt}")
        print(f"written: {js}")
    return 0 if report.ok else 1
