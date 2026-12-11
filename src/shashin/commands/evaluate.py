"""shashin evaluate: score a clustering against the owner's own folders.

Two modes:

* ``--clustering NAME`` scores a saved ``Clustering``;
* ``--embeddings NAME --algo X [--sweep key=v1,v2]`` runs the clusterer first and
  scores every parameter combination, reusing one kNN graph per sweep.

The metrics go to the terminal; the full report, with the real folder names, is
written under ``<workdir>/eval/<name>/`` (never into the repository).
"""
from __future__ import annotations

import csv
import os
import re

from .cluster import (apply_overrides, available, combo_name, parse_overrides,
                      sweep_combos)


def add_parser(sub) -> None:
    p = sub.add_parser("evaluate", help="score a clustering, or a fresh run, against the user folders")
    p.add_argument("--clustering", metavar="NAME",
                   help="saved clustering under <workdir>/clusterings/")
    p.add_argument("--embeddings", metavar="NAME",
                   help="embedding set to cluster first (needs --algo)")
    p.add_argument("--algo", default="graph", help="clusterer name used with --embeddings")
    p.add_argument("--sweep", action="append", default=[], metavar="KEY=v1,v2[,v3]",
                   help="parameter sweep (repeatable; cartesian product)")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                   help="fixed option override (repeatable)")
    p.add_argument("--truth-min", type=int, default=5,
                   help="minimum images for a folder to count as a true set (default 5)")
    p.add_argument("--split-days", type=int, metavar="GAP", default=None,
                   help="split a user folder into one truth set per capture-day group "
                        "(days more than GAP apart); default: one folder = one set")
    p.add_argument("--no-parents", action="store_true",
                   help="do not label user folders whose only subfolders are downloads")
    p.add_argument("--holdout", type=float, default=0.0, metavar="FRACTION",
                   help="honest C1 check: hide this seeded share of each owner folder from "
                        "the must-link and score where the held-out images land (e.g. 0.2)")
    p.add_argument("--holdout-seed", type=int, default=0,
                   help="seed of the holdout split (default 0)")
    p.add_argument("--raw-count", action="store_true",
                   help="count every image instead of once per photograph group")
    p.add_argument("--out", metavar="DIR", help="report directory (default <workdir>/eval/<name>)")
    p.set_defaults(func=run)


# --------------------------------------------------------------- report rows
def _row(name: str, res: dict, folder: str = "") -> dict:
    m = res.get("metrics", {})
    il = res.get("identity_links", {})
    ho = res.get("holdout", {})
    meta = res.get("clustering_meta", {})
    units = max(1, int(meta.get("units", 1)))
    edges = int(meta.get("edges", 0))
    return {
        "combo": name,
        "clusters": res.get("clusters", {}).get("total", 0),
        "items": res.get("items", 0),
        "noise_rate": res.get("noise", {}).get("item_noise_rate", 0.0),
        "b3_precision": m.get("precision", 0.0),
        "b3_recall": m.get("recall", 0.0),
        "b3_f1": m.get("f1", 0.0),
        "pair_precision": m.get("pairwise_precision", 0.0),
        "pair_recall": m.get("pairwise_recall", 0.0),
        "pair_f1": m.get("pairwise_f1", 0.0),
        "ari": m.get("ari", 0.0),
        "nmi": m.get("nmi", 0.0),
        "purity": res.get("purity", {}).get("mean", 0.0),
        "split_90": res.get("split_budget", {}).get("mean_clusters_90", 0.0),
        "edges": edges,
        "edge_share": round(edges / units, 3),
        "id_same": il.get("same_cluster_share", 0.0) if il.get("available") else "",
        "id_majority": il.get("majority_folder_share", 0.0) if il.get("available") else "",
        "holdout_own": ho.get("own_cluster_share", "") if ho else "",
        "holdout_majority": ho.get("majority_folder_share", "") if ho else "",
        "report": folder,
    }


TABLE_COLUMNS = ["combo", "clusters", "noise_rate", "b3_precision", "b3_recall", "b3_f1",
                 "pair_f1", "ari", "nmi", "purity", "split_90", "edge_share",
                 "id_same", "id_majority", "holdout_own", "holdout_majority"]


def print_table(rows: list[dict]) -> None:
    if not rows:
        return
    cols = TABLE_COLUMNS
    widths = {c: max(len(c), *(len(_fmt(r.get(c))) for r in rows)) for c in cols}
    header = "  ".join(c[:widths[c]].rjust(widths[c]) if c != "combo" else c.ljust(widths[c])
                       for c in cols)
    print(header)
    print("  ".join("-" * widths[c] for c in cols))
    for r in rows:
        print("  ".join(_fmt(r.get(c)).ljust(widths[c]) if c == "combo"
                        else _fmt(r.get(c)).rjust(widths[c]) for c in cols))


def _fmt(v) -> str:
    if isinstance(v, float):
        return f"{v:.4f}"
    return str(v)


def _safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name)[:120]


# --------------------------------------------------------------- run
def run(cfg, args) -> int:
    from ..catalog import Catalog
    from ..cluster.evaluate import evaluate, summary_text, write_reports
    from ..cluster.truth import load_truth

    if not args.clustering and not args.embeddings:
        print("evaluate: give --clustering NAME or --embeddings NAME [--algo X]")
        return 2
    cat = Catalog.load(Catalog.default_path(cfg))
    truth = load_truth(cfg, cat, min_images=args.truth_min,
                       include_parents=not args.no_parents,
                       split_days_gap=args.split_days)
    mode = f", split by {args.split_days}-day groups" if args.split_days is not None else ""
    print(f"truth: {truth.summary()}{mode}")

    groups: dict[str, str] = {}
    if not args.raw_count:
        from ..cluster.constraints import load_photo_groups
        groups = load_photo_groups(cfg, cat)
        print(f"identity: counting {len(groups)} images once per photograph group")

    holdout = None
    if args.holdout and args.holdout > 0:
        from ..cluster.constraints import holdout_split
        holdout = holdout_split(truth.sets, args.holdout, args.holdout_seed)
        held = sum(len(v) for v in holdout.values())
        print(f"holdout: hiding {held} images ({args.holdout:.0%}, seed {args.holdout_seed}) "
              f"out of the owner-folder must-link")

    if args.clustering:
        from ..cluster.base import Clustering
        folder = Clustering.dir_for(cfg, args.clustering)
        if not os.path.isdir(folder):
            print(f"evaluate: no clustering at {folder}")
            return 2
        cl = Clustering.load(folder)
        res = evaluate(cl, truth, cat, groups or None, holdout=holdout,
                       holdout_meta={"fraction": args.holdout, "seed": args.holdout_seed} if holdout else None)
        out = args.out or os.path.join(cfg.work, "eval", _safe(args.clustering))
        files = write_reports(res, out)
        print(summary_text(res))
        print(f"report -> {out}/ ({len(files)} files)")
        return 0

    # embeddings mode: run the clusterer (once per sweep combination)
    from ..cluster.base import get_clusterer
    from ..embed.base import EmbeddingSet

    emb_dir = EmbeddingSet.dir_for(cfg, args.embeddings)
    if not os.path.isdir(emb_dir):
        print(f"evaluate: no embedding set at {emb_dir}")
        return 2
    if args.algo not in available():
        print(f"evaluate: unknown algo {args.algo!r}; available: {', '.join(sorted(available()))}")
        return 2
    from ..embed.runner import load_complete
    try:
        emb = load_complete(cfg, args.embeddings)
    except ValueError as e:
        print(f"evaluate: {e}")
        return 2
    cc = get_clusterer(cfg, args.algo)
    known = cc.known_options()
    try:
        fixed = parse_overrides(args.set, known)
        combos = sweep_combos(args.sweep, known)
    except ValueError as e:
        print(f"evaluate: {e}")
        return 2
    if args.sweep and len(combos) == 1 and not combos[0]:
        combos = [fixed]
    else:
        combos = [{**fixed, **c} for c in combos]

    # Units (identity, exclusion, time, must-link) do not depend on the swept parameters
    # except these; build them once through the clusterer and reuse the cached kNN.
    unit_keys = {"fake_time_span", "fake_time_files", "owner_must_link",
                 "holdout", "holdout_seed", "max_day_gap"}
    rebuild_units = any(unit_keys & set(c) for c in combos)
    base_dir = args.out or os.path.join(cfg.work, "eval", _safe(f"{args.embeddings}-{args.algo}"))
    single = len(combos) == 1
    rows: list[dict] = []
    apply_overrides(cfg, fixed)
    units = None if rebuild_units else cc.make_units(emb, cat, groups or None)
    for i, combo in enumerate(combos):
        name = combo_name(combo)
        apply_overrides(cfg, combo)
        try:
            if units is None:
                units = cc.make_units(emb, cat, groups or None)
            cl = cc.fit_units(units, cat)
            res = evaluate(cl, truth, cat, groups or None, holdout=holdout,
                           holdout_meta={"fraction": args.holdout, "seed": args.holdout_seed}
                           if holdout else None)
        except Exception as e:  # noqa: BLE001 - one bad combo must not kill the sweep
            print(f"[{i + 1}/{len(combos)}] {name}: FAILED {type(e).__name__}: {e}")
            if rebuild_units:
                units = None
            continue
        folder = base_dir if single else os.path.join(base_dir, _safe(name))
        write_reports(res, folder)
        row = _row(name, res, folder)
        rows.append(row)
        if single:
            print(summary_text(res))
            print(f"report -> {folder}/")
        else:
            print(f"[{i + 1}/{len(combos)}] {name}: B3 {row['b3_f1']:.4f}  ARI {row['ari']:.4f}  "
                  f"clusters {row['clusters']}  noise {row['noise_rate']:.1%}  "
                  f"holdout {row['holdout_own']}")
    if not single:
        print()
        print_table(rows)
        os.makedirs(base_dir, exist_ok=True)
        path = os.path.join(base_dir, "sweep.csv")
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["combo"])
            w.writeheader()
            w.writerows(rows)
        print(f"\nsweep table -> {path}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit("run `shashin evaluate` instead")
