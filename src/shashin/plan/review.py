"""Plan review: the eleven invariants of a plan, checked on a simulation.

``ARCHITECTURE.md`` lists the invariants. Every check gets its inputs from
``ReviewContext``; a check whose inputs are absent reports ``n/a`` and never
silently passes. A check fails with a short detail, a count dict and up to 20
concrete examples (paths / op ids), so a human can look at the spot the review
points to.

``Report.ok`` is stricter than "no FAIL": the invariants that must always hold
(1-4, 6, 7, 10) and every invariant whose input the caller supplied (5 with
groups, 8 with units, 9 with order decisions) must PASS. An ``n/a`` there means
the plan was not verified, so the report is not ok.

``Report.save`` also writes a sha256 of ``plan.jsonl`` + ``plan_meta.json`` into
``review_report.json``; ``shashin apply --apply`` refuses a plan whose report is
missing, not ok or stale (see ``shashin.plan.apply``).

The review is read-only: the plan is applied to an in-memory ``State`` built from
the catalog, never to the disk.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass, field
from typing import Callable, Iterable

from .. import paths as P
from .model import (DIR_OP_KINDS, EMPTYING_MODES, LIB, QUAR, RMDIR_KINDS,
                    UNIT_MODES, WHY, Plan)
from .simulate import SimResult, State, simulate

PASS, FAIL, NA = "pass", "fail", "n/a"

MAX_EXAMPLES = 20

DEFAULT_IMAGE_EXTS = (".jpg", ".jpeg", ".jfif", ".png", ".gif", ".webp",
                      ".bmp", ".tif", ".tiff")
DEFAULT_VIDEO_EXTS = (".mp4", ".mov", ".m4v", ".mkv", ".avi", ".wmv", ".webm")
DEFAULT_SIDECARS = (".xmp",)
DEFAULT_TMP_MARKER = ".shashin-tmp"
DEFAULT_MAX_PATH = 240

#: Invariants that must always PASS for a plan to be considered verified.
BASE_REQUIRED = frozenset({"1.ops", "2.conservation", "3.excluded", "4.sidecars",
                           "6.quarantine", "7.direction", "10.names"})

#: kinds allowed to move a file into quarantine (invariant 6). ``name-fix`` is
#: included: a garbled name that decodes onto a byte-identical sibling must be
#: quarantined instead of renamed, because renaming would collide with the sibling.
QUARANTINE_KINDS = frozenset({
    "ad-quarantine", "dup-exact", "dup-video", "version-merge",
    "archive-quarantine", "cleanup", "name-fix",
})
#: quarantine kinds whose media op must name the kept version
MEDIA_KEEPER_KINDS = frozenset({"version-merge", "dup-exact", "dup-video"})
#: order decisions that mean "keep the current order" (one copy, imported by the
#: builder instead of keeping a second set that can drift)
KEEP_ORDER = frozenset({"", "keep", "kept", "gated", "review", "untouched", "none", "n/a",
                        "ambiguous", "stay"})

_RE_TMP = re.compile(r"__(?:dup|ord|sp|mv|fmt|tmp)\d*(?=[._]|$)", re.I)
_RE_SUFFIX = (
    re.compile(r"__(?:dup|ord|sp|mv|fmt|tmp)\d*(?=[._]|$)", re.I),
    re.compile(r" \(\d+\)"),
    re.compile(r" - Copy"),
    re.compile(r"_\d+(?=\.[^.]*$|$)"),
)
_RE_PREFIX = re.compile(r"^(\d+)_")

#: summary numbers the review cannot recompute from the plan alone (they come
#: from the decisions the builder consumed); everything else must be recomputable.
SUMMARY_UNCHECKED = frozenset({"folders_renamed", "loose_photographs", "relocations"})


def plan_hash(folder: str) -> str | None:
    """sha256 over plan.jsonl + plan_meta.json, or None when a file is missing."""
    h = hashlib.sha256()
    for name in ("plan.jsonl", "plan_meta.json"):
        path = os.path.join(folder, name)
        if not os.path.isfile(path):
            return None
        h.update(name.encode("utf-8"))
        h.update(b"\0")
        with open(path, "rb") as f:
            h.update(f.read())
        h.update(b"\0")
    return h.hexdigest()


# --------------------------------------------------------------------------- types
@dataclass
class Check:
    """One invariant: its status, a one-line detail, counts and examples."""

    id: str
    title: str
    status: str = NA
    detail: str = ""
    counts: dict = field(default_factory=dict)
    examples: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.status != FAIL

    def to_dict(self) -> dict:
        return {"id": self.id, "title": self.title, "status": self.status,
                "detail": self.detail, "counts": self.counts,
                "examples": self.examples}


@dataclass
class Report:
    """The result of :func:`review`."""

    checks: list[Check] = field(default_factory=list)
    plan_actions: int = 0
    plan_ops: int = 0
    simulated: bool = False
    simulation: SimResult | None = None
    required: frozenset[str] = BASE_REQUIRED
    plan_sha256: str = ""

    @property
    def failed(self) -> list[Check]:
        return [c for c in self.checks if c.status == FAIL]

    @property
    def required_not_pass(self) -> list[str]:
        """Required invariants that are not PASS (FAIL or n/a)."""
        return [i for i in sorted(self.required)
                if (c := self.check(i)) is None or c.status != PASS]

    @property
    def ok(self) -> bool:
        return not self.failed and not self.required_not_pass

    def check(self, cid: str) -> Check | None:
        for c in self.checks:
            if c.id == cid or c.id.startswith(cid):
                return c
        return None

    def summary(self) -> dict:
        return {
            "ok": self.ok,
            "passed": sum(1 for c in self.checks if c.status == PASS),
            "failed": sum(1 for c in self.checks if c.status == FAIL),
            "n/a": sum(1 for c in self.checks if c.status == NA),
            "checks": len(self.checks),
            "required": sorted(self.required),
            "required_not_pass": self.required_not_pass,
            "plan_actions": self.plan_actions,
            "plan_ops": self.plan_ops,
            "simulated": self.simulated,
            "plan_sha256": self.plan_sha256,
            "simulation": self.simulation.summary() if self.simulation else {},
        }

    def to_text(self) -> str:
        s = self.summary()
        lines = [
            f"shashin plan review: {s['checks']} invariants, {s['passed']} pass, "
            f"{s['failed']} fail, {s['n/a']} n/a",
            f"plan: {self.plan_actions} actions, {self.plan_ops} ops;"
            + ("" if self.simulated else "  (no catalog: op checks are n/a)"),
        ]
        if self.simulation is not None:
            sim = self.simulation.summary()
            lines.append(
                f"simulation: {sim['files']} files ({sim['files_in_quarantine']} in quarantine), "
                f"{sim['moved_or_renamed']} moved or renamed, {sim['refused']} refused")
        if s["required_not_pass"]:
            lines.append("not verified (required invariant not PASS): "
                         + ", ".join(s["required_not_pass"]))
        lines.append("")
        for c in self.checks:
            required = " (required)" if c.id in self.required else ""
            lines.append(f"[{c.status.upper():>4}] {c.id}  {c.title}{required}")
            if c.detail:
                lines.append(f"       {c.detail}")
            if c.counts:
                lines.append("       counts: " + json.dumps(c.counts, ensure_ascii=False,
                                                            sort_keys=True))
            for ex in c.examples[:MAX_EXAMPLES]:
                lines.append(f"       - {ex}")
        return "\n".join(lines) + "\n"

    def to_json(self) -> dict:
        return {**self.summary(), "checks": [c.to_dict() for c in self.checks]}

    def save(self, folder: str) -> tuple[str, str]:
        """Write ``review_report.txt``/``.json`` (with the plan hash) into ``folder``."""
        os.makedirs(folder, exist_ok=True)
        self.plan_sha256 = plan_hash(folder) or ""
        txt = os.path.join(folder, "review_report.txt")
        js = os.path.join(folder, "review_report.json")
        write_text(self, txt)
        write_json(self, js)
        return txt, js


def write_text(report: Report, path: str) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(report.to_text())
    return path


def write_json(report: Report, path: str) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report.to_json(), f, ensure_ascii=False, indent=1)
        f.write("\n")
    return path


# --------------------------------------------------------------------------- context
@dataclass
class ReviewContext:
    """Everything the review may know. Optional inputs make a check ``n/a``.

    ``tier`` maps a folder to ``U``/``D``/``C``/``X``; ``units`` are dicts like
    ``{"folder": ..., "mode": "absorb"}``; ``order`` maps a folder to an order
    decision (a string, or the builder's ``{"decision", "series"}`` dict);
    ``exclude`` is the list of folders the config says must not be touched.
    ``None`` means "not supplied".
    """

    catalog: object | None = None
    plan: Plan = field(default_factory=Plan)
    groups: object | None = None
    tier: Callable[[str], str] | None = None
    units: list[dict] | None = None
    order: dict[str, object] | None = None
    exclude: list[str] | None = None
    cfg: object | None = None
    kind_of: Callable[[str], str] | None = None
    series: list[list[str]] | None = None
    max_path: int | None = None
    tmp_marker: str | None = None
    sidecar_exts: tuple[str, ...] | None = None

    @classmethod
    def from_cfg(cls, cfg, plan: Plan, catalog=None, groups=None,
                 units: list[dict] | None = None,
                 order: dict[str, object] | None = None,
                 series: list[list[str]] | None = None) -> "ReviewContext":
        """Context with the config-derived parts filled in, including tiers."""
        tier = None
        if catalog is not None:
            try:
                from ..tiers import TierContext, Tiers
                tier = Tiers(cfg, TierContext.from_catalog(catalog)).of
            except Exception:  # noqa: BLE001 - tiers are optional for the review
                tier = None
        return cls(
            catalog=catalog, plan=plan, groups=groups, tier=tier, units=units,
            order=order, exclude=list(cfg.exclude) if cfg is not None else None,
            cfg=cfg, kind_of=getattr(cfg, "kind_of", None), series=series,
            max_path=getattr(getattr(cfg, "naming", None), "max_path", None),
            tmp_marker=getattr(getattr(cfg, "plan", None), "tmp_marker", None),
            sidecar_exts=tuple(getattr(getattr(cfg, "media", None), "sidecar_exts",
                                        DEFAULT_SIDECARS)),
        )


# --------------------------------------------------------------------------- helpers
def _natural_key(name: str):
    return [int(t) if t.isdigit() else t.casefold()
            for t in re.split(r"(\d+)", name or "")]


def _decision(value) -> str:
    """An order decision may be a string or the builder's ``{"decision": ...}``."""
    if isinstance(value, dict):
        value = value.get("decision", "")
    return str(value or "").strip().lower()


def _order_series(value, ctx: "ReviewContext") -> list[list[str]]:
    out: list[list[str]] = []
    if isinstance(value, dict):
        for s in value.get("series") or ():
            if isinstance(s, (list, tuple)) and len(s) >= 2:
                out.append([str(x) for x in s])
    for s in ctx.series or ():
        if isinstance(s, (list, tuple)) and len(s) >= 2:
            out.append([str(x) for x in s])
    return out


def _under(rel: str, folders: Iterable[str]) -> str | None:
    for folder in folders:
        if P.is_under(rel, folder):
            return folder
    return None


def _na(c: Check, why: str) -> Check:
    c.status = NA
    c.detail = f"n/a: {why}"
    return c


def _fail(c: Check, detail: str, examples: list[str]) -> Check:
    c.status = FAIL
    c.detail = detail
    c.examples = examples[:MAX_EXAMPLES]
    return c


def _pass(c: Check, detail: str = "") -> Check:
    c.status = PASS
    if detail:
        c.detail = detail
    return c


def _kind_of(ctx: ReviewContext, rel: str) -> str:
    if ctx.kind_of is not None:
        try:
            return ctx.kind_of(rel)
        except Exception:  # noqa: BLE001
            pass
    cat = ctx.catalog
    if cat is not None:
        f = None
        try:
            f = cat.get(rel)
        except Exception:  # noqa: BLE001
            f = None
        if f is not None:
            return getattr(f, "kind", "other")
    cfg = ctx.cfg
    suffix = P.suffix(rel)
    media = getattr(cfg, "media", None)
    if media is not None:
        if suffix in media.image_exts:
            return "image"
        if suffix in media.video_exts:
            return "video"
        if suffix in media.sidecar_exts:
            return "sidecar"
        return "other"
    if suffix in DEFAULT_IMAGE_EXTS:
        return "image"
    if suffix in DEFAULT_VIDEO_EXTS:
        return "video"
    if suffix in (ctx.sidecar_exts or DEFAULT_SIDECARS):
        return "sidecar"
    return "other"


def _dir_finals(state: State) -> dict[str, str]:
    """original folder rel -> final folder rel (follows directory renames/moves)."""
    out: dict[str, str] = {"": ""}
    for e in state.entries.values():
        if e.is_dir and e.area == LIB and e.origin is not None:
            out.setdefault(e.origin, e.rel)
    return out


def _empty_folders(sim: SimResult) -> list[str]:
    used: set[str] = set()
    for e in sim.state.files(LIB):
        used.add(e.folder)
        used.update(P.ancestors(e.rel))
    return sorted(e.rel for e in sim.state.entries.values()
                  if e.is_dir and e.area == LIB and e.rel not in used)


def _new_folder_part(state: State, rel: str) -> str:
    """The part of a created folder name that the plan itself introduced."""
    parts = P.parts(rel)
    base = 0
    for i in range(1, len(parts) + 1):
        k = (LIB, P.key("/".join(parts[:i])))
        e = state.entries.get(k)
        if e is not None and e.is_dir and e.origin is not None:
            base = i                      # a folder that already existed before the plan
    return "/".join(parts[base:])


def _batch_sorted(plan: Plan) -> tuple[bool, str]:
    last = -1
    for a in plan.actions:
        if a.batch < last:
            return False, (f"action {a.id} (batch {a.batch}) comes after a batch {last}; "
                           f"sort the plan by batch")
        last = a.batch
    return True, ""


# --------------------------------------------------------------------------- checks
def _check_ops(ctx: ReviewContext, sim: SimResult | None) -> Check:
    c = Check("1.ops", "every op is valid in the order the plan executes")
    sorted_ok, why = _batch_sorted(ctx.plan)
    if sim is None:
        c.counts = {"ops": sum(len(a.ops) for a in ctx.plan.actions), "refused": "n/a"}
        if not sorted_ok:
            return _fail(c, "plan is not batch-sorted", [why])
        return _na(c, "no catalog: cannot simulate the ops")
    problems: list[str] = []
    if not sorted_ok:
        problems.append(why)
    for r in sim.refused:
        problems.append(f"{r.action_id}: {r.op.op} {r.op.src_area}:{r.op.src} -> "
                        f"{r.op.dst_area}:{r.op.dst}: {r.reason}")
    c.counts = {"ops": sim.n_ops, "refused": len(sim.refused),
                "batch_sorted": sorted_ok, "collisions": len(sim.state.collisions)}
    detail = ("every op sees the tree left by the ops before it"
              if not problems else f"{len(sim.refused)} refused ops")
    return _fail(c, detail, problems) if problems else _pass(c, detail)


def _check_conservation(ctx: ReviewContext, sim: SimResult | None) -> Check:
    c = Check("2.conservation",
              "every original file ends in exactly one place, with its size unchanged")
    if sim is None or ctx.catalog is None:
        return _na(c, "no catalog: no original files to account for")
    problems: list[str] = []
    files = list(ctx.catalog)
    missing = wrong_size = 0
    for f in files:
        place = sim.final_all.get((LIB, f.rel))
        if place is None:
            missing += 1
            problems.append(f"{f.rel}: missing from the final tree")
            continue
        entry = sim.state.file_entry(place[0], place[1])
        size = getattr(f, "size", 0) or 0
        if entry is not None and size and entry.size != size:
            wrong_size += 1
            problems.append(f"{f.rel}: size {size} -> {entry.size} at {place[0]}:{place[1]}")
    for col in sim.state.collisions[:MAX_EXAMPLES]:
        problems.append(f"case/naming collision: {col}")
    c.counts = {"files": len(files), "final": len(sim.final_all),
                "missing": missing, "size_changed": wrong_size,
                "in_quarantine": sum(1 for a, _ in sim.final.values() if a == QUAR)}
    return (_fail(c, f"{len(problems)} files unaccounted for", problems)
            if missing or wrong_size or sim.state.collisions else
            _pass(c, "each original file appears exactly once, sizes unchanged"))


def _check_excluded(ctx: ReviewContext, sim: SimResult | None) -> Check:
    c = Check("3.excluded", "excluded folders are untouched")
    excluded = ctx.exclude
    if excluded is None:
        return _na(c, "no exclude list supplied")
    problems: list[str] = []
    touched = 0
    if not excluded:
        problems.append("config.exclude is empty: the protected folder would be unprotected")
    cat = ctx.catalog
    if cat is not None:
        folders = {P.key(f) for f in cat.folders()}
        for e in excluded:
            ke = P.key(e)
            if ke not in folders and not any(k.startswith(ke + "/") for k in folders):
                problems.append(f"excluded folder {e!r} matches no catalog folder")
    else:
        c.counts["matching"] = "n/a (no catalog)"
    for a, op in ctx.plan.ops():
        for area, rel in ((op.src_area, op.src), (op.dst_area, op.dst)):
            if not rel:
                continue
            for folder in excluded:
                if P.is_under(rel, folder) or P.is_under(folder, rel):
                    touched += 1
                    problems.append(f"{a.id}: {area}:{rel} touches excluded folder {folder!r}")
                    break
    if sim is not None and cat is not None:
        for f in cat:
            if _under(f.rel, excluded) is None:
                continue
            place = sim.final_all.get((LIB, f.rel))
            if place != (LIB, f.rel):
                problems.append(f"{f.rel}: excluded file ended at {place}")
    c.counts["excluded_folders"] = len(excluded)
    c.counts["ops_touching"] = touched
    return (_fail(c, f"{len(problems)} excluded-folder problems", problems)
            if problems else _pass(c, f"none of the {len(excluded)} excluded folders is touched"))


def _check_sidecars(ctx: ReviewContext, sim: SimResult | None) -> Check:
    c = Check("4.sidecars", "every sidecar ends next to its own media file with the same stem")
    if ctx.catalog is None or sim is None:
        return _na(c, "no catalog: cannot pair sidecars with media files")
    sidecars = [f for f in ctx.catalog if getattr(f, "kind", "") == "sidecar"]
    # one pass over the catalog: (folder key, stem key) -> media files
    media_index: dict[tuple[str, str], list] = {}
    for m in ctx.catalog:
        if getattr(m, "kind", "") == "sidecar":
            continue
        media_index.setdefault((P.key(getattr(m, "folder", "")), m.stem.casefold()),
                               []).append(m)
    problems: list[str] = []
    shared = orphan = 0
    for sc in sidecars:
        folder = getattr(sc, "folder", P.parent(sc.rel))
        media = media_index.get((P.key(folder), sc.stem.casefold()), [])
        if not media:
            orphan += 1
            continue
        if len(media) > 1:
            shared += 1
        sc_place = sim.final_all.get((LIB, sc.rel))
        if sc_place is None:
            problems.append(f"{sc.rel}: sidecar missing from the final tree")
            continue
        ok = False
        for m in media:
            place = sim.final_all.get((LIB, m.rel))
            if place is None or place[0] != sc_place[0]:
                continue
            if P.key(P.parent(place[1])) != P.key(P.parent(sc_place[1])):
                continue
            if P.stem(place[1]).casefold() != P.stem(sc_place[1]).casefold():
                continue
            ok = True
            break
        if not ok:
            other = sim.final_all.get((LIB, media[0].rel))
            problems.append(f"{sc.rel} -> {sc_place[0]}:{sc_place[1]} but "
                            f"{media[0].rel} -> {other}")
    c.counts = {"sidecars": len(sidecars), "shared": shared, "orphan": orphan,
                "broken": len(problems)}
    return (_fail(c, f"{len(problems)} sidecars end away from their media", problems)
            if problems else _pass(c, f"{len(sidecars)} sidecars follow their media"))


def _check_photographs(ctx: ReviewContext, sim: SimResult | None) -> Check:
    c = Check("5.photographs",
              "each photograph keeps its best version in the library, no folder holds two versions")
    if ctx.groups is None or sim is None:
        return _na(c, "no PhotoGroups: cannot check the kept versions")
    problems: list[str] = []
    groups = getattr(ctx.groups, "group_of", {})
    keeper = getattr(ctx.groups, "keeper", {})
    ids = sorted({g for g in groups.values()})
    lost_keeper = 0
    for gid in ids:
        rel = keeper.get(gid)
        if rel is None:
            continue
        place = sim.final_all.get((LIB, rel))
        if place is None or place[0] != LIB:
            lost_keeper += 1
            problems.append(f"group {gid}: best version {rel} is not in the library "
                            f"(final: {place})")
    by_folder: dict[tuple[str, str], set[str]] = {}
    double = 0
    for e in sim.state.entries.values():
        if e.is_dir or e.area != LIB or e.origin is None:
            continue
        gid = groups.get(e.origin)
        if gid is None:
            continue
        seen = by_folder.setdefault((LIB, P.key(e.folder)), set())
        if gid in seen:
            double += 1
            problems.append(f"group {gid}: two versions in one folder: {e.folder}/{e.name}")
        else:
            seen.add(gid)
    c.counts = {"groups": len(ids), "keepers_checked": sum(1 for g in ids if g in keeper),
                "lost_keepers": lost_keeper, "folders_with_two_versions": double}
    return (_fail(c, f"{len(problems)} photograph problems", problems)
            if problems else _pass(c, "every photograph keeps its best version in one folder"))


def _media_for_sidecar(ctx: ReviewContext, sidecar_rel: str) -> list[str]:
    cat = ctx.catalog
    if cat is None:
        return []
    folder = P.parent(sidecar_rel)
    stem = P.stem(sidecar_rel).casefold()
    out = []
    for f in cat.by_folder.get(folder, []):
        if getattr(f, "kind", "") in ("image", "video") and f.stem.casefold() == stem:
            out.append(f.rel)
    return out


def _check_quarantine(ctx: ReviewContext, sim: SimResult | None) -> Check:
    c = Check("6.quarantine",
              "a file is quarantined only for a recorded reason and its keeper stays in the library")
    problems: list[str] = []
    ops = [(a, op) for a, op in ctx.plan.ops()
           if op.op not in ("mkdir", "rmdir") and op.dst_area == QUAR]
    by_action: dict[str, list] = {}
    for a, op in ctx.plan.ops():
        by_action.setdefault(a.id, []).append(op)
    keeper_n = self_checked = unfinished = 0
    for a, op in ops:
        if a.kind not in QUARANTINE_KINDS:
            problems.append(f"{a.id}: kind {a.kind!r} must not send files to quarantine")
        if not op.why:
            problems.append(f"{a.id}: quarantine op without a why: {op.src}")
        elif op.why not in WHY:
            problems.append(f"{a.id}: unknown quarantine reason {op.why!r}")
        if not (a.reason or "").strip():
            problems.append(f"{a.id}: no recorded reason for quarantining {op.src}")
        if op.role == "sidecar":
            media = _media_for_sidecar(ctx, op.src)
            paired = [o for o in by_action.get(a.id, [])
                      if o is not op and o.role != "sidecar"
                      and o.dst_area == QUAR and o.src in media]
            if media and not paired:
                problems.append(f"{a.id}: sidecar {op.src} is quarantined without its "
                                f"media in the same action")
            if sim is not None and (not media or not paired):
                unfinished += 1
            continue
        if op.role == "dir":
            continue                          # a folder quarantine cannot be a self-keeper
        if a.kind in MEDIA_KEEPER_KINDS and not op.keeper:
            problems.append(f"{a.id}: {a.kind} media {op.src} is quarantined without a keeper")
        if not op.keeper:
            continue
        keeper_n += 1
        if sim is None:
            continue
        keeper_origin = sim.origin_at(LIB, op.keeper)
        if keeper_origin is None:
            problems.append(f"{a.id}: keeper {op.keeper} is not in the library after the plan")
            continue
        prov = sim.op_origin(op)
        if prov is None or prov[0] != LIB:
            unfinished += 1                    # e.g. a directory quarantine
            continue
        self_checked += 1
        if P.key(prov[1]) == P.key(keeper_origin):
            problems.append(f"{a.id}: {op.src} is its own recorded keeper (same original file)")
    c.counts = {"quarantine_ops": len(ops), "with_keeper": keeper_n,
                "kinds": sorted({a.kind for a, _ in ops}),
                "self_keeper_checked": self_checked if sim is not None else "n/a",
                "keeper_unresolved": unfinished}
    if problems:
        return _fail(c, f"{len(problems)} quarantine problems", problems)
    if sim is None and ops:
        return _na(c, "quarantine reasons need a catalog/simulation")
    return _pass(c)


def _check_direction(ctx: ReviewContext, sim: SimResult | None) -> Check:
    c = Check("7.direction", "no image moves from a user folder into a download or collection folder")
    if ctx.tier is None:
        return _na(c, "no tier function: cannot tell user folders from download folders")
    problems: list[str] = []
    checked = 0
    for a, op in ctx.plan.ops():
        if op.op != "move" or op.src_area != LIB or op.dst_area != LIB:
            continue
        src_folder, dst_folder = P.parent(op.src), P.parent(op.dst)
        if P.key(src_folder) == P.key(dst_folder):
            continue
        if _kind_of(ctx, op.src) != "image":
            continue
        checked += 1
        tiers = (ctx.tier(src_folder), ctx.tier(dst_folder))
        if tiers[0] == "U" and tiers[1] in ("D", "C"):
            problems.append(f"{a.id}: image {op.src} moves from user folder "
                            f"{src_folder!r} to {tiers[1]} folder {dst_folder!r}")
    if sim is not None and ctx.catalog is not None:
        for f in ctx.catalog:
            if getattr(f, "kind", "") != "image":
                continue
            src_folder = getattr(f, "folder", P.parent(f.rel))
            if ctx.tier(src_folder) != "U":
                continue
            place = sim.final_all.get((LIB, f.rel))
            if place is None or place[0] != LIB:
                continue
            dst_folder = P.parent(place[1])
            t = ctx.tier(dst_folder)
            if t in ("D", "C"):
                problems.append(f"{f.rel} starts in a user folder and ends in {t} "
                                f"folder {dst_folder!r}")
    c.counts = {"moves_checked": checked, "violations": len(problems)}
    return (_fail(c, f"{len(problems)} images move user -> download/collection", problems)
            if problems else _pass(c, f"{checked} relocations keep the direction"))


def _check_units(ctx: ReviewContext, sim: SimResult | None) -> Check:
    c = Check("8.units", "an absorbed or relocated unit leaves nothing behind")
    if ctx.units is None:
        return _na(c, "no unit list supplied")
    if sim is None:
        return _na(c, "no catalog: cannot look at the final tree")
    units = []
    for u in ctx.units:
        folder = P.rel(str(u.get("folder") or u.get("dir") or ""))
        mode = str(u.get("mode", "")).strip().lower()
        units.append((folder, mode, u))
    problems: list[str] = []
    unknown = leftovers = shells = 0
    for folder, mode, _u in units:
        if mode not in UNIT_MODES:
            unknown += 1
            problems.append(f"unit {folder!r}: unknown mode {mode!r} "
                            f"(known: {', '.join(UNIT_MODES)})")
            continue
        if mode not in EMPTYING_MODES:
            continue
        if sim.state.is_dir(LIB, folder):
            shells += 1
            left = sim.state.entries_under(LIB, folder)
            problems.append(
                f"unit {folder!r} ({mode}) still exists"
                + (f" and holds {len(left)} entries, e.g. {left[0].rel}" if left else ""))
        for e in sim.state.entries_under(LIB, folder):
            if not e.is_dir:
                leftovers += 1
                problems.append(f"unit {folder!r} ({mode}) still holds {e.rel}")
    c.counts = {"units": len(units),
                "emptying": sum(1 for _f, m, _u in units if m in EMPTYING_MODES),
                "unknown_modes": unknown, "leftovers": leftovers,
                "remaining_folders": shells}
    return (_fail(c, f"{len(problems)} unit problems", problems)
            if problems else _pass(c, "every absorbed/relocated unit is gone"))


def _original_images(ctx: ReviewContext, folder: str) -> list[str]:
    if ctx.catalog is None:
        return []
    key = P.key(folder)
    out = [f.rel for f in ctx.catalog
           if getattr(f, "kind", "") == "image" and P.key(getattr(f, "folder", "")) == key]
    out.sort(key=lambda r: _natural_key(P.name(r)))
    return out


def _series_numbers(sim: SimResult, folder: str, series: list[str]) -> list[int]:
    nums: list[int] = []
    for item in series:
        item = P.rel(item)
        rel = item
        if "/" not in item and sim.final_all.get((LIB, item)) is None:
            rel = P.join(folder, item)
        place = sim.final_all.get((LIB, rel))
        if place is None or place[0] != LIB:
            continue
        if P.key(P.parent(place[1])) != P.key(folder):
            continue
        m = _RE_PREFIX.match(P.name(place[1]))
        if m:
            nums.append(int(m.group(1)))
    return nums


def _check_order(ctx: ReviewContext, sim: SimResult | None) -> Check:
    c = Check("9.order", "renumbered folders run 1..n, series stay contiguous, order is kept")
    if not ctx.order:
        return _na(c, "no order decisions supplied")
    if sim is None:
        return _na(c, "no catalog: cannot look at the final names")
    dirs = _dir_finals(sim.state)
    problems: list[str] = []
    renumbered = kept = series_checked = 0
    for folder, raw in sorted(ctx.order.items(), key=lambda kv: P.rel(str(kv[0]))):
        folder = P.rel(str(folder))
        decision = _decision(raw)
        final_folder = dirs.get(folder)
        if final_folder is None:
            final_folder = folder if sim.state.is_dir(LIB, folder) else None
        if final_folder is None:
            continue                       # the folder was absorbed / removed: nothing to order
        if decision in KEEP_ORDER:
            kept += 1
            original = _original_images(ctx, folder)
            if len(original) < 2:
                continue
            remaining = [(r, sim.final_all.get((LIB, r))) for r in original]
            remaining = [(r, p) for r, p in remaining if p and p[0] == LIB
                         and P.key(P.parent(p[1])) == P.key(final_folder)]
            if len(remaining) < 2:
                continue
            got = [sim.final_all[(LIB, r)][1] for r, _p in remaining]
            if got != sorted(got, key=lambda r: _natural_key(P.name(r))):
                problems.append(f"folder {folder!r}: decision {decision!r} but the "
                                f"browse order changed")
            continue
        renumbered += 1
        images = [e for e in sim.state.files_in(LIB, final_folder) if e.kind == "image"]
        n = len(images)
        if not n:
            continue
        numbers: list[int] = []
        bad = False
        for e in images:
            m = _RE_PREFIX.match(e.name)
            if m is None:
                bad = True
                problems.append(f"folder {final_folder!r}: {e.name} has no NNN_ prefix")
                continue
            numbers.append(int(m.group(1)))
        if bad:
            continue
        if sorted(numbers) != list(range(1, n + 1)):
            problems.append(f"folder {final_folder!r}: prefixes {sorted(numbers)[:8]}"
                            f"{'...' if n > 8 else ''} do not run 1..{n}")
            continue
        widths = {len(_RE_PREFIX.match(e.name).group(1)) for e in images}
        if widths and min(widths) < 3:
            problems.append(f"folder {final_folder!r}: prefixes are not zero-padded "
                            f"to at least 3 digits")
        for series in _order_series(raw, ctx):
            nums = _series_numbers(sim, final_folder, series)
            if len(nums) < 2:
                continue
            series_checked += 1
            if sorted(nums) != list(range(min(nums), min(nums) + len(nums))):
                problems.append(f"folder {final_folder!r}: a series is not contiguous "
                                f"(prefixes {sorted(nums)[:8]})")
    c.counts = {"order_decisions": len(ctx.order), "renumbered": renumbered,
                "kept": kept, "series": series_checked}
    return (_fail(c, f"{len(problems)} order problems", problems)
            if problems else _pass(c, f"{renumbered} renumbered folders run 1..n"))


def _check_names(ctx: ReviewContext, sim: SimResult | None) -> Check:
    c = Check("10.names",
              "no temporary names or collision suffixes remain; new folders ASCII; "
              "changed paths stay under the length limit")
    if sim is None:
        return _na(c, "no catalog: cannot look at the final tree")
    marker = ctx.tmp_marker or DEFAULT_TMP_MARKER
    max_path = ctx.max_path or DEFAULT_MAX_PATH
    problems: list[str] = []
    tmp_n = suffix_n = ascii_n = path_n = 0
    untouched = untouched_long = untouched_tmp = 0
    # a suffix that the *source name* of the op already had is library data, not a
    # suffix the plan added (e.g. a publisher name "1 (48).jpg" gets an NNN_ prefix)
    dst_sources: dict[tuple[str, str], list[str]] = {}
    for _a, op in ctx.plan.ops():
        if op.op in ("mkdir", "rmdir"):
            continue
        dst_sources.setdefault((op.dst_area, P.key(op.dst)), []).append(P.name(op.src))
    roots: dict[str, int] = {}
    if ctx.cfg is not None:
        try:
            roots[LIB] = len(ctx.cfg.lib.native) + 1
        except Exception:  # noqa: BLE001 - library not configured
            pass
        try:
            roots[QUAR] = len(ctx.cfg.quar.native) + 1
        except Exception:  # noqa: BLE001 - quarantine not configured
            pass
    for e in sim.state.entries.values():
        changed = (e.origin is None
                   or (e.origin_area or e.area) != e.area
                   or P.rel(e.origin) != e.rel)
        old_name = P.name(e.origin) if e.origin is not None else ""
        base = roots.get(e.area)
        too_long = base is not None and base + len(e.rel) > max_path
        if not changed:
            untouched += 1
            if marker and marker in P.name(e.rel):
                untouched_tmp += 1
            elif too_long:
                untouched_long += 1
            continue
        if marker and marker in P.name(e.rel):
            tmp_n += 1
            problems.append(f"temporary name left: {e.area}:{e.rel}")
        if P.name(e.rel) != old_name:
            # The plan's own NNN_ numbering is not a collision suffix, so strip it
            # from the *new* name; a suffix that the old library name already had is
            # pre-existing data, not something the plan created (M10).
            new_cmp = _RE_PREFIX.sub("", P.name(e.rel))
            sources = dst_sources.get((e.area, P.key(e.rel)), [])
            for rx in _RE_SUFFIX:
                if not rx.search(new_cmp):
                    continue
                if old_name and rx.search(old_name):
                    break                    # the old name already had it
                if any(rx.search(src) for src in sources):
                    break                    # the op's source name already had it
                suffix_n += 1
                problems.append(f"collision suffix left: {e.area}:{e.rel}")
                break
        if e.is_dir and e.area == LIB and e.origin is None:
            part = _new_folder_part(sim.state, e.rel)
            if part and not all(ord(ch) < 128 for ch in part):
                ascii_n += 1
                problems.append(f"new folder name is not ASCII: {e.rel}")
        if too_long:
            path_n += 1
            problems.append(f"path too long ({base + len(e.rel)} > {max_path}): "
                            f"{e.area}:{e.rel}")
    c.counts = {"temporary": tmp_n, "collision_suffixes": suffix_n,
                "non_ascii_new_folders": ascii_n, "too_long": path_n,
                "untouched": untouched, "untouched_too_long": untouched_long,
                "untouched_temporary": untouched_tmp,
                "max_path": max_path,
                "path_length_check": "n/a (no roots configured)" if not roots else "checked"}
    return (_fail(c, f"{len(problems)} naming problems", problems)
            if problems else _pass(c, "no temporary names or suffixes on changed paths; "
                                      "new folders ASCII; changed paths under the limit"))


# --------------------------------------------------------------------------- numbers
def _recompute_summary(ctx: ReviewContext, sim: SimResult) -> dict:
    """Every meta.summary number this review can recompute from the plan."""
    plan, cat = ctx.plan, ctx.catalog
    counts = plan.counts()
    per_kind: dict[str, dict[str, int]] = {}
    for a in plan.actions:
        row = per_kind.setdefault(a.kind, {"actions": 0, "ops": 0, "files": 0})
        row["actions"] += 1
        row["ops"] += len(a.ops)
        row["files"] += sum(1 for op in a.ops if op.role != "dir"
                            and op.op not in ("mkdir", "rmdir"))
    files = list(cat) if cat is not None else []
    places = {f.rel: (sim.final_all.get((LIB, f.rel)) or (LIB, f.rel)) for f in files}
    quarantine = [f for f in files if places[f.rel][0] == QUAR]
    quar_bytes = sum(int(getattr(f, "size", 0) or 0) for f in quarantine)
    order = {P.rel(str(k)): _decision(v) for k, v in (plan.meta or {}).get("order", {}).items()}
    units = [{"folder": str(u.get("folder", "")),
              "mode": str(u.get("mode", "")).strip().lower()}
             for u in ((plan.meta or {}).get("units") or [])]
    out = {
        **counts,
        "per_kind": per_kind,
        "plan_actions": len(plan.actions),
        "plan_ops": sum(len(a.ops) for a in plan.actions),
        "files_in_library": sum(1 for f in files if places[f.rel][0] == LIB),
        "files_in_quarantine": len(quarantine),
        "quarantine_bytes": quar_bytes,
        "quarantine_gib": round(quar_bytes / 2 ** 30, 3),
        "quarantine_ops": sum(1 for _a, op in plan.ops()
                              if op.op not in ("mkdir", "rmdir") and op.dst_area == QUAR),
        "moved_or_renamed": sum(1 for f in files if places[f.rel][1] != f.rel),
        "folders_created": sum(1 for e in sim.state.entries.values()
                               if e.is_dir and e.area == LIB and e.origin is None),
        "folders_renumbered": sum(1 for d in order.values() if d not in KEEP_ORDER),
        "folders_absorbed": sum(1 for u in units if u["mode"] in EMPTYING_MODES),
        "folders_relocated": sum(1 for u in units if u["mode"] == "relocate"),
        "empty_folders": len(_empty_folders(sim)),
        "sets_merged": sum(1 for a in plan.actions
                           if a.kind == "set-merge" and a.ops
                           and str(a.data.get("mode", "")).lower() != "new"),
        "sets_new": sum(1 for a in plan.actions
                        if a.kind == "set-new" and a.ops
                        and str(a.data.get("mode", "new")).lower() == "new"),
        "review_items": len(plan.review),
        "review_by_category": counts["review_by_category"],
    }
    return out


def _check_numbers(ctx: ReviewContext, sim: SimResult | None) -> Check:
    c = Check("11.numbers", "summary numbers equal the numbers recomputed from the plan")
    meta = getattr(ctx.plan, "meta", None) or {}
    summary = meta.get("summary") if isinstance(meta.get("summary"), dict) else None
    counts = ctx.plan.counts()
    if not summary and not any(k in meta for k in counts):
        return _na(c, "no plan_meta summary numbers were saved with the plan")
    problems: list[str] = []
    checked = 0
    for k, recomputed in counts.items():
        if k in meta and meta[k] != recomputed:
            problems.append(f"{k}: saved {meta[k]!r} but the plan has {recomputed!r}")
        checked += 1
    if summary is not None:
        if sim is None or ctx.catalog is None:
            return _na(c, "summary numbers need a catalog/simulation")
        actual = _recompute_summary(ctx, sim)
        for k, value in actual.items():
            if k not in summary:
                problems.append(f"summary is missing {k!r}")
                continue
            if summary[k] != value:
                problems.append(f"summary[{k!r}]: saved {summary[k]!r} but the plan "
                                f"recomputes {value!r}")
            checked += 1
        for k in summary:
            if k not in actual and k not in SUMMARY_UNCHECKED and k not in counts:
                problems.append(f"summary key {k!r} cannot be recomputed from the plan")
    c.counts = {"keys_checked": checked,
                "summary": "checked" if summary is not None else "n/a"}
    return (_fail(c, "saved summary numbers do not match the plan", problems)
            if problems else _pass(c, f"{checked} summary numbers match"))


# --------------------------------------------------------------------------- entry
def review(ctx: ReviewContext) -> Report:
    """Run the eleven invariant checks and return a :class:`Report`."""
    plan = ctx.plan
    sim: SimResult | None
    if ctx.catalog is None:
        sim = None
    else:
        sim = simulate(plan, ctx.catalog)
    required = set(BASE_REQUIRED)
    if ctx.groups is not None and getattr(ctx.groups, "group_of", None):
        required.add("5.photographs")
    if ctx.units:
        required.add("8.units")
    if ctx.order:
        required.add("9.order")
    report = Report(plan_actions=len(plan.actions),
                    plan_ops=sum(len(a.ops) for a in plan.actions),
                    simulated=sim is not None, simulation=sim,
                    required=frozenset(required))
    for fn in (_check_ops, _check_conservation, _check_excluded, _check_sidecars,
               _check_photographs, _check_quarantine, _check_direction, _check_units,
               _check_order, _check_names, _check_numbers):
        report.checks.append(fn(ctx, sim))
    return report
