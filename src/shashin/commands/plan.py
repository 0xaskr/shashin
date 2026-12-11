"""shashin plan: decisions -> plan -> simulation -> review, all read-only.

Loads whatever inputs exist under the work directory (catalog, photo groups,
clustering, video duplicates, audit rows, name fixes), runs every optional input
it finds, and says which inputs are missing. The plan is saved under
``<workdir>/plan/<name>/`` together with:

* ``plan.jsonl`` / ``review.jsonl`` / ``plan_meta.json`` (the plan model),
* ``review_report.txt`` / ``review_report.json`` (the eleven invariants),
* ``review.txt`` / ``review.json`` (the same report, the names the spec asks for),
* ``summary.json`` / ``review_items.json`` / ``examples.json`` (report data),
* ``file_manifest.csv`` / ``folders.csv`` / ``units.csv`` / ``order.csv``.

Nothing here writes to the library; only ``shashin apply --apply`` ever does.
"""
from __future__ import annotations

import csv
import json
import os

from .. import paths as P


def add_parser(sub) -> None:
    p = sub.add_parser(
        "plan", help="build, simulate and review a plan (read-only, no file changes)")
    p.add_argument("--clustering", metavar="NAME", required=True,
                   help="saved clustering under <workdir>/clusterings/")
    p.add_argument("--photos", metavar="DIR",
                   help="PhotoGroups directory (default <workdir>/photos)")
    p.add_argument("--out", metavar="DIR",
                   help="plan directory (default <workdir>/plan/<clustering>)")
    p.add_argument("--catalog", help="catalog path (default <workdir>/catalog.jsonl)")
    p.add_argument("--video-dups", help="video duplicates CSV "
                                        "(default <workdir>/video/dups.csv)")
    p.add_argument("--audit", metavar="DIR",
                   help="audit CSV directory (default <workdir>/audit)")
    p.add_argument("--names", help="name fixes CSV (default <workdir>/names/fixes.csv)")
    p.add_argument("--affinity", metavar="DIR",
                   help="folder/image affinity data (calibration.json + folder_affinity.csv "
                        "+ image_match.csv, written by `shashin cluster`)")
    p.add_argument("--resolve", metavar="FILE",
                   help="owner-approved resolve.csv for residual clustering errors")
    p.set_defaults(func=run)


# --------------------------------------------------------------------------- loading
def _read_csv(path: str) -> list[dict]:
    with open(path, newline="", encoding="utf-8-sig") as fh:
        return [{(k or "").strip(): (v or "").strip() for k, v in row.items()}
                for row in csv.DictReader(fh)]


def _existing(*paths: str) -> str | None:
    for p in paths:
        if p and os.path.isfile(p):
            return p
    return None


def load_inputs(cfg, args) -> tuple[dict, list[str]]:
    """Load every optional input that exists; return it plus the missing ones."""
    data: dict = {}
    missing: list[str] = []
    cat_path = _existing(args.catalog or "", os.path.join(cfg.work, "catalog.jsonl"))
    if cat_path:
        from ..catalog import Catalog
        data["cat"] = Catalog.load(cat_path)
        data["catalog_path"] = cat_path
    photos_dir = args.photos or os.path.join(cfg.work, "photos")
    if os.path.isfile(os.path.join(photos_dir, "groups.csv")):
        from ..photos.base import PhotoGroups
        data["groups"] = PhotoGroups.load(photos_dir)
        data["photos_dir"] = photos_dir
    else:
        missing.append(f"photo groups ({photos_dir}/groups.csv)")
    cl_folder = None
    try:
        from ..cluster.base import Clustering
        cl_folder = Clustering.dir_for(cfg, args.clustering)
    except Exception:  # noqa: BLE001
        cl_folder = os.path.join(cfg.work, "clusterings", args.clustering)
    if os.path.isdir(cl_folder):
        from ..cluster.base import Clustering
        data["clustering"] = Clustering.load(cl_folder)
        data["cluster_dir"] = cl_folder
    else:
        missing.append(f"clustering {args.clustering!r} ({cl_folder})")

    vpath = _existing(args.video_dups or "", os.path.join(cfg.work, "video", "dups.csv"))
    if vpath:
        data["video_dups"] = _read_csv(vpath)
        data["video_path"] = vpath
    else:
        missing.append("video duplicates (<workdir>/video/dups.csv; empty)")

    audit_dir = args.audit or os.path.join(cfg.work, "audit")
    audit = {"adverts": [], "formats": [], "archives": []}
    found_audit = False
    for key, names in (("adverts", ("ads.csv",)), ("formats", ("formats.csv",)),
                       ("archives", ("archives.csv",))):
        path = _existing(*(os.path.join(audit_dir, n) for n in names))
        if path:
            audit[key] = _read_csv(path)
            found_audit = True
    if found_audit:
        data["audit"] = audit
        data["audit_dir"] = audit_dir
    else:
        missing.append(f"audit rows ({audit_dir}/formats.csv, ads.csv, archives.csv)")

    npath = _existing(args.names or "", os.path.join(cfg.work, "names", "fixes.csv"))
    if npath:
        data["names"] = _read_csv(npath)
        data["names_path"] = npath
    else:
        missing.append("name fixes (<workdir>/names/fixes.csv; empty)")
    return data, missing


def _label_fn():
    """A set-label function for `decide`, or None when naming has not landed."""
    try:
        from .. import naming
    except Exception:  # noqa: BLE001
        return None
    fn = getattr(naming, "english_label", None)
    if fn is None:
        return None

    def label(rels: list[str]) -> str | None:
        try:
            names = [P.name(r) for r in rels]
            coser = P.parts(rels[0])[0] if rels else ""
            return fn(names, coser)
        except Exception:  # noqa: BLE001
            return None
    return label


# --------------------------------------------------------------------------- output
def _write_rows(path: str, columns: list[str], rows: list[dict]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=columns)
        w.writeheader()
        for row in rows:
            w.writerow({c: row.get(c, "") for c in columns})


def _write_tables(plan, out_dir: str) -> list[str]:
    meta = plan.meta or {}

    def decision(value) -> str:
        return str(value.get("decision", "")) if isinstance(value, dict) else str(value or "")

    units_path = os.path.join(out_dir, "units.csv")
    _write_rows(units_path, ["folder", "mode", "target"],
                [{"folder": u.get("folder", ""), "mode": u.get("mode", ""),
                  "target": u.get("target", "")}
                 for u in (meta.get("units") or []) if isinstance(u, dict)])
    order_path = os.path.join(out_dir, "order.csv")
    _write_rows(order_path, ["folder", "decision"],
                [{"folder": f, "decision": decision(d)}
                 for f, d in sorted((meta.get("order") or {}).items())])
    decision_path = os.path.join(out_dir, "order_decision.csv")
    _write_rows(decision_path, ["folder", "decision"],
                [{"folder": f, "decision": d}
                 for f, d in sorted((meta.get("order_decision") or {}).items())])
    twins = [row for row in (meta.get("video_name_twins") or [])
             if isinstance(row, dict)]
    twins_path = os.path.join(out_dir, "video_name_twins.csv")
    _write_rows(twins_path,
                ["source", "target_folder", "occupant", "cause", "source_size",
                 "occupant_size", "source_duration", "occupant_duration"], twins)
    return [units_path, order_path, decision_path, twins_path]


def _print_summary(plan, report, out_dir: str) -> None:
    from ..plan.model import KINDS

    summary = (plan.meta or {}).get("summary") or {}
    print(f"plan dir: {out_dir}")
    print(f"actions: {summary.get('plan_actions', len(plan.actions))}, "
          f"ops: {summary.get('plan_ops', sum(len(a.ops) for a in plan.actions))}")
    per_kind = summary.get("per_kind") or {}
    for kind in sorted(per_kind, key=lambda k: KINDS[k]):
        row = per_kind[kind]
        print(f"  {kind:20} {row['actions']:6} actions {row['ops']:7} ops")
    print(f"quarantine: {summary.get('files_in_quarantine', 0)} files, "
          f"{summary.get('quarantine_gib', 0)} GiB")
    print(f"folders: {summary.get('folders_created', 0)} created, "
          f"{summary.get('folders_renumbered', 0)} renumbered, "
          f"{summary.get('folders_absorbed', 0)} absorbed, "
          f"{summary.get('folders_relocated', 0)} relocated, "
          f"{summary.get('empty_folders', 0)} left empty")
    print(f"review items: {len(plan.review)}")
    meta = plan.meta or {}
    if meta.get("clusters_split_by_coser"):
        print(f"clusters split by coser: {meta['clusters_split_by_coser']}")
    res = meta.get("resolve") or {}
    if res.get("enabled"):
        print(f"resolve: {res.get('parts')} parts ({res.get('images')} images), "
              f"unusable {res.get('unusable_parts', 0)}, "
              f"uncovered {res.get('uncovered', {}).get('parts', 0)}")
    aff = meta.get("affinity_gate") or {}
    if aff.get("enabled"):
        print(f"affinity gate: {aff.get('files_left', 0)} files left, "
              f"{aff.get('folders_flagged', 0)} folders flagged "
              f"(tau {aff.get('tau')})")
        if aff.get("pair"):
            print(f"  pair affinity: {aff['pair']} "
                  f"({aff.get('weak_set_match', 0)} weak parts)")
    twins = [r for r in (meta.get("video_name_twins") or ())
             if isinstance(r, dict)]
    if twins:
        by_cause: dict[str, int] = {}
        for row in twins:
            by_cause[row.get("cause", "?")] = by_cause.get(row.get("cause", "?"), 0) + 1
        print(f"video name twins: {len(twins)} (" + ", ".join(
            f"{k}: {v}" for k, v in sorted(by_cause.items())) + ")")
    by_cat: dict[str, int] = {}
    for item in plan.review:
        by_cat[item.category] = by_cat.get(item.category, 0) + 1
    for cat, n in sorted(by_cat.items()):
        print(f"  {cat:24} {n}")
    print("")
    print(report.to_text())


# --------------------------------------------------------------------------- command
def run(cfg, args) -> int:
    from ..plan.model import Plan
    from ..plan.report import write_report_data
    from ..plan.builder import build, write_tables
    from ..plan.review import ReviewContext, review
    from ..tiers import TierContext, Tiers

    data, missing = load_inputs(cfg, args)
    for note in missing:
        print(f"note: missing input: {note}")
    cat = data.get("cat")
    if cat is None:
        print("no catalog; run 'shashin scan' or 'shashin import-legacy' first")
        return 2
    clustering = data.get("clustering")
    if clustering is None:
        print(f"no clustering {args.clustering!r}; run 'shashin cluster' first")
        return 2
    groups = data.get("groups")
    if groups is None:
        print("warning: no PhotoGroups; version/duplicate handling is disabled")

    from ..tiers import require_excludes
    try:
        require_excludes(cfg, cat)      # M10: a typo in `exclude` must stop the run
    except ValueError as exc:
        print(f"config error: {exc}")
        return 2
    tiers = Tiers(cfg, TierContext.load(cfg, cat))
    from ..decide import Decider
    from ..plan.builder import duplicate_folder_fixes

    names = data.get("names") or []
    # a garbled folder that is a byte-identical duplicate is quarantined: no set
    # may choose it as its target, the clean sibling is the target
    dup_folders = duplicate_folder_fixes(cat, names) if names else {}
    affinity = None
    if getattr(args, "affinity", None):
        from ..decide import Affinity
        aff_dir = os.path.expanduser(args.affinity)
        affinity = Affinity.load(aff_dir)
        print(f"affinity: {aff_dir} (tau {affinity.tau}, {len(affinity.folders)} "
              f"folders, {len(affinity.images)} images, {len(affinity.pairs)} pairs)")
    resolve = None
    if getattr(args, "resolve", None):
        from ..decide import Resolve
        resolve = Resolve.load(os.path.expanduser(args.resolve))
        print(f"resolve: {len(resolve.rows)} (folder, cluster) parts")
    decider = Decider(cat, tiers, groups, clustering, label_fn=_label_fn(),
                      skip_targets=set(dup_folders), affinity=affinity,
                      resolve=resolve)
    decisions = decider.decide()
    if decisions.split_clusters:
        print(f"clusters split by coser: {decisions.split_clusters}")
    if decisions.resolve_stats.get("enabled"):
        rs = decisions.resolve_stats
        print(f"resolve parts: {rs.get('parts')} | images: {rs.get('images')} | "
              f"unusable: {rs.get('unusable_parts', 0)} | "
              f"uncovered: {rs.get('uncovered', {}).get('parts', 0)}")
    if decisions.affinity_stats.get("enabled"):
        stats = decisions.affinity_stats
        print(f"affinity gate: {stats.get('files_left', 0)} files left in place, "
              f"{stats.get('sets_affected', 0)} sets, "
              f"{stats.get('folders_flagged', 0)} folders flagged")
        if stats.get("pair"):
            print(f"  pair affinity: {stats['pair']} "
                  f"({stats.get('weak_set_match', 0)} weak parts)")

    plan = build(cfg, cat, tiers, decisions, groups, clustering=clustering,
                 video_dups=data.get("video_dups") or (),
                 audit=data.get("audit"), names=names)
    out_dir = args.out or os.path.join(cfg.work, "plan", args.clustering)
    plan.save(out_dir)
    table_paths = _write_tables(plan, out_dir)

    from ..plan.simulate import simulate
    sim = simulate(plan, cat)
    meta = plan.meta or {}
    ctx = ReviewContext.from_cfg(
        cfg, plan, catalog=cat, groups=groups,
        units=list(meta.get("units") or []),
        order=meta.get("order") or {},
        series=list(meta.get("series") or []))
    report = review(ctx)
    txt, js = report.save(out_dir)
    with open(os.path.join(out_dir, "review.txt"), "w", encoding="utf-8") as fh:
        fh.write(report.to_text())
    with open(os.path.join(out_dir, "review.json"), "w", encoding="utf-8") as fh:
        json.dump(report.to_json(), fh, ensure_ascii=False, indent=1)
    data_paths = write_report_data(plan, sim, report, out_dir)
    manifest, folders = write_tables(plan, sim, cat, out_dir)

    print(f"catalog: {len(cat)} files ({data.get('catalog_path')})")
    if groups is not None:
        print(f"photo groups: {len(groups.group_of)} files in "
              f"{len(groups.multi())} multi-file photographs")
    print(f"clustering: {args.clustering} ({len(clustering.clusters)} clusters)")
    print(f"video dups: {len(data.get('video_dups') or [])} pairs")
    audit = data.get("audit") or {}
    print(f"audit: {len(audit.get('formats') or [])} format mismatches, "
          f"{len(audit.get('adverts') or [])} adverts, "
          f"{len(audit.get('archives') or [])} archives")
    print(f"name fixes: {len(data.get('names') or [])}")
    _print_summary(plan, report, out_dir)
    for path in [txt, js, manifest, folders] + table_paths + list(data_paths.values()):
        print(f"written: {path}")
    return 0 if report.ok else 1
