"""Machine-readable inputs for the report.

The lead writes the prose (in Chinese); this module produces the numbers and the
examples that prose quotes, so a number can never disagree with the plan:

* ``summary.json`` -- every number: per-kind actions/ops/files, quarantine bytes,
  folder counts, review items per category, plus the simulated outcome and the
  per-invariant review status.
* ``review_items.json`` -- the review items for the user, confirmations and
  collisions first, capped so the file stays readable.
* ``examples.json`` -- up to ten examples per kind with their before/after paths
  (``lib:a/b.jpg`` -> ``lib:C/001_b.jpg`` or ``quar:a/b.jpg``), taken from the
  simulated plan.

Everything is derived from the plan and the simulation; nothing is recomputed
from the disk.
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict
from collections import defaultdict

from .. import paths as P
from .model import KINDS, LIB, QUAR

#: review categories that need a human before anything is applied
CONFIRM_FIRST = (
    "collision", "name-collision", "order-conflict", "simulation-refused",
    "keeper-lost", "unit-not-empty", "relocate-conflict", "video-needs-home",
    "path-too-long", "excluded", "duplicate-without-keeper", "split-suggestion",
    "set-needs-name", "archive-encrypted", "archive-partial", "archive-error",
)
MAX_REVIEW_ITEMS = 200
MAX_EXAMPLES_PER_KIND = 10
MAX_OPS_PER_EXAMPLE = 6


def _dump(path: str, data) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(data, fh, ensure_ascii=False, indent=1)
        fh.write("\n")
    return path


def _final_str(sim, op) -> str:
    """Where a file op ends: ``area:rel`` (directories: the folders of their files).

    Identity-based: the op's *origin* file is looked up in the simulation's
    provenance and its final place is read from ``final_all``. A path-based lookup
    (``final_of(op.src)``) would be wrong for a replacement, where the better file
    takes the path of the copy it replaced: the path then belongs to the replaced
    file (quarantined), not to the incoming one.
    """
    if op.role == "dir":
        folders = set()
        for (_area, origin), (dst_area, dst_rel) in getattr(sim, "final_all", {}).items():
            if origin and P.is_under(origin, op.src) and dst_area == LIB:
                folders.add(P.parent(dst_rel))
        return ", ".join(f"{LIB}:{f}" for f in sorted(folders)[:MAX_OPS_PER_EXAMPLE]) or \
            f"{op.dst_area}:{op.dst}"
    if sim is not None:
        origin = None
        try:
            origin = sim.op_origin(op)
        except Exception:  # noqa: BLE001 - older simulations have no provenance
            origin = None
        if origin is not None:
            place = getattr(sim, "final_all", {}).get(origin)
            if place is not None:
                return f"{place[0]}:{place[1]}"
    place = sim.final_of(op.src) if sim is not None else None
    if place is not None:
        return f"{place[0]}:{place[1]}"
    return f"{op.dst_area}:{op.dst}"


def _review_rows(plan) -> list[dict]:
    rows = [asdict(r) if hasattr(r, "__dataclass_fields__") else dict(r)
            for r in plan.review]
    rank = {c: i for i, c in enumerate(CONFIRM_FIRST)}

    def key(row):
        return (rank.get(str(row.get("category", "")), len(CONFIRM_FIRST)),
                str(row.get("where", "")), str(row.get("detail", "")))
    return sorted(rows, key=key)


def _examples(plan, sim) -> dict[str, list[dict]]:
    by_kind: dict[str, list[dict]] = defaultdict(list)
    for action in plan.actions:
        kind = action.kind
        if len(by_kind[kind]) >= MAX_EXAMPLES_PER_KIND:
            continue
        ops = []
        for op in action.ops[:MAX_OPS_PER_EXAMPLE]:
            ops.append({"op": op.op, "role": op.role,
                        "before": f"{op.src_area}:{op.src}",
                        "after": _final_str(sim, op),
                        "keeper": op.keeper or ""})
        by_kind[kind].append({
            "action": action.id,
            "severity": action.severity,
            "folder": action.folder,
            "reason": action.reason,
            "ops": ops,
        })
    return {kind: by_kind[kind] for kind in sorted(by_kind, key=lambda k: KINDS[k])}


def write_report_data(plan, sim, review_report, out_dir: str) -> dict[str, str]:
    """Write ``summary.json``, ``review_items.json`` and ``examples.json``."""
    os.makedirs(out_dir, exist_ok=True)
    summary = dict((plan.meta or {}).get("summary") or {})
    summary.update(plan.counts())
    if review_report is not None:
        summary["review"] = review_report.summary()
        summary["invariants"] = [{"id": c.id, "title": c.title, "status": c.status,
                                  "detail": c.detail, "counts": c.counts}
                                 for c in review_report.checks]
    else:
        summary["review"] = {}
        summary["invariants"] = []
    summary["simulation"] = sim.summary() if sim is not None else {}
    summary["plan"] = {
        "actions": len(plan.actions),
        "ops": sum(len(a.ops) for a in plan.actions),
        "kinds": sorted({a.kind for a in plan.actions}, key=lambda k: KINDS[k]),
    }
    summary_path = _dump(os.path.join(out_dir, "summary.json"), summary)

    items = _review_rows(plan)
    review_path = _dump(os.path.join(out_dir, "review_items.json"),
                        {"total": len(items), "shown": min(len(items), MAX_REVIEW_ITEMS),
                         "items": items[:MAX_REVIEW_ITEMS]})

    examples_path = _dump(os.path.join(out_dir, "examples.json"),
                          {"per_kind": _examples(plan, sim),
                           "max_per_kind": MAX_EXAMPLES_PER_KIND})
    return {"summary": summary_path, "review_items": review_path,
            "examples": examples_path}
