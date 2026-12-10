"""Import the earlier verified pair verdicts.

The earlier scan wrote ``out/pairs/pairs_out.csv``: one row per non-identical candidate
pair inside an SSCD cluster, with the relation verdict (``same``/``edit``/``different``),
the extent (which side shows more of the scene) and all verification metrics. Reusing
them means the baseline photograph grouping needs no re-verification at all.

Paths in the CSV are library-relative with backslashes. Rows touching an excluded folder
are dropped here (the current config excludes the AI folder, which the earlier run did
not exclude), and the count of dropped pairs is reported through ``stats``.
"""
from __future__ import annotations

import csv
import os
from collections import Counter

from .. import paths as P
from .verify import Verdict


def _row_path(cfg, raw: str) -> str | None:
    """Legacy CSV path -> library-relative path (None when outside the library)."""
    raw = (raw or "").strip()
    if not raw:
        return None
    if raw[1:3] in (":\\", ":/") or raw.startswith("/mnt/"):
        rel = cfg.lib.to_rel(raw)
        return P.rel(rel) if rel is not None else None
    return P.rel(raw)


def _f(s, default: float = 0.0) -> float:
    try:
        return float(s)
    except (TypeError, ValueError):
        return default


def _i(s, default: int = 0) -> int:
    try:
        return int(float(s))
    except (TypeError, ValueError):
        return default


def load_legacy_verdicts(cfg, legacy_dir: str | None = None,
                         stats: Counter | None = None) -> list[tuple[str, str, Verdict]]:
    """Verified legacy pairs as ``(rel_a, rel_b, Verdict)``, excluded folders dropped.

    ``stats`` (when given) receives ``rows``, ``excluded_pairs``, ``outside`` and
    ``unknown_relation`` counters. An empty list is returned when the file is absent.
    """
    stats = stats if stats is not None else Counter()
    base = legacy_dir or cfg.legacy_dir
    if not base:
        return []
    path = os.path.join(base, "out", "pairs", "pairs_out.csv")
    if not os.path.exists(path):
        return []
    exclude = tuple(P.rel(e) for e in (cfg.exclude or ()) if e and str(e).strip())
    out: list[tuple[str, str, Verdict]] = []
    with open(path, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            stats["rows"] += 1
            a, b = _row_path(cfg, r.get("a", "")), _row_path(cfg, r.get("b", ""))
            if a is None or b is None:
                stats["outside"] += 1
                continue
            if any(P.is_under(a, e) or P.is_under(b, e) for e in exclude):
                stats["excluded_pairs"] += 1
                continue
            relation = (r.get("relation") or "").strip()
            if relation not in ("same", "edit", "different", "error"):
                stats["unknown_relation"] += 1
                relation = "different"
            out.append((a, b, Verdict(
                relation=relation,
                extent=(r.get("extent") or "").strip(),
                scale=_f(r.get("scale"), 1.0),
                inliers=_i(r.get("inliers")),
                detail_corr=_f(r.get("detail_corr")),
                struct_corr=_f(r.get("struct_corr")),
                diff_area=_f(r.get("diff_area")),
                good_cells=_f(r.get("good_cells")),
                p75_cell=_f(r.get("p75_cell")),
                n_cells=_i(r.get("n_cells")),
                overlap_a=_f(r.get("overlap_a")),
                overlap_b=_f(r.get("overlap_b")),
                error=(r.get("error") or "").strip(),
            )))
    return out
