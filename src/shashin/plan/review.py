"""Plan review: the eleven invariants of a plan, checked on a simulation.

``ARCHITECTURE.md`` lists the invariants. Every check gets its inputs from
``ReviewContext``; a check whose inputs are absent reports ``n/a`` and never
silently passes. A check fails with a short detail, a count dict and up to 20
concrete examples (paths / op ids), so a human can look at the spot the review
points to.

The review is read-only: the plan is applied to an in-memory ``State`` built from
the catalog, never to the disk.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from typing import Callable, Iterable

from .. import paths as P
from .model import LIB, QUAR, Plan
from .simulate import SimResult, State, simulate

PASS, FAIL, NA = "pass", "fail", "n/a"

MAX_EXAMPLES = 20

DEFAULT_IMAGE_EXTS = (".jpg", ".jpeg", ".jfif", ".png", ".gif", ".webp",
                      ".bmp", ".tif", ".tiff")
DEFAULT_VIDEO_EXTS = (".mp4", ".mov", ".m4v", ".mkv", ".avi", ".wmv", ".webm")
DEFAULT_SIDECARS = (".xmp",)
DEFAULT_TMP_MARKER = ".shashin-tmp"
DEFAULT_MAX_PATH = 240

#: kinds allowed to move a file into quarantine (invariant 6). ``name-fix`` is
#: included: a garbled name that decodes onto a byte-identical sibling must be
#: quarantined instead of renamed, because renaming would collide with the sibling.
QUARANTINE_KINDS = frozenset({
    "ad-quarantine", "dup-exact", "dup-video", "version-merge",
    "archive-quarantine", "cleanup", "name-fix",
})
#: order decisions that mean "keep the current order"
KEEP_ORDER = frozenset({"", "keep", "kept", "gated", "review", "untouched", "none", "n/a"})
#: unit modes that must leave no media behind (invariant 8)
ABSORB_MODES = frozenset({"absorb", "absorbed", "source", "relocate"})

_RE_COLLISION = re.compile(r"__(?:dup|ord|sp|mv|fmt|tmp)\d*(?=[._]|$)", re.I)
_RE_PREFIX = re.compile(r"^(\d+)_")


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

    @property
    def ok(self) -> bool:
        return all(c.ok for c in self.checks)

    @property
    def failed(self) -> list[Check]:
        return [c for c in self.checks if c.status == FAIL]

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
            "plan_actions": self.plan_actions,
            "plan_ops": self.plan_ops,
            "simulated": self.simulated,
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
        lines.append("")
        for c in self.checks:
            lines.append(f"[{c.status.upper():>4}] {c.id}  {c.title}")
            if c.detail:
                lines.append(f"       {c.detail}")
            if c.counts:
                lines.append("       counts: " + json.dumps(c.counts, ensure_ascii=False, sort_keys=True))
            for ex in c.examples[:MAX_EXAMPLES]:
                lines.append(f"       - {ex}")
        return "\n".join(lines) + "\n"

    def to_json(self) -> dict:
        return {**self.summary(), "checks": [c.to_dict() for c in self.checks]}

    def save(self, folder: str) -> tuple[str, str]:
        """Write ``review_report.txt`` and ``review_report.json`` into ``folder``."""
        os.makedirs(folder, exist_ok=True)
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
    ``{"folder": ..., "mode": "absorb"}``; ``order`` maps a folder to its order
    decision (``renumber``, ``keep``, ``gated`` ...); ``exclude`` is the list of
    folders the config says must not be touched. ``None`` means "not supplied".
    """

    catalog: object | None = None
    plan: Plan = field(default_factory=Plan)
    groups: object | None = None
    tier: Callable[[str], str] | None = None
    units: list[dict] | None = None
    order: dict[str, str] | None = None
    exclude: list[str] | None = None
    cfg: object | None = None
    kind_of: Callable[[str], str] | None = None
    series: list[list[str]] | None = None
    max_path: int | None = None
    tmp_marker: str | None = None
    sidecar_exts: tuple[str, ...] | None = None

    @classmethod
    def from_cfg(cls, cfg, plan: Plan, catalog=None, groups=None,
                 units: list[dict] | None = None, order: dict[str, str] | None = None,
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


def _is_media(entry) -> bool:
    """Image or video, from the catalog kind (entries copied from the catalog keep it)."""
    return not entry.is_dir and entry.kind in ("image", "video")


def _dir_finals(state: State) -> dict[str, str]:
    """original folder rel -> final folder rel (for renamed directories)."""
    out: dict[str, str] = {"": ""}
    for e in state.entries.values():
        if e.is_dir and e.area == LIB and e.origin is not None:
            out.setdefault(e.origin, e.rel)
    return out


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


# --------------------------------------------------------------------------- checks
def _check_ops(ctx: ReviewContext, sim: SimResult | None) -> Check:
    c = Check("1.ops", "every op is valid in the order the plan executes")
    if sim is None:
        c.counts = {"ops": sum(len(a.ops) for a in ctx.plan.actions), "refused": "n/a"}
        if not _batch_sorted(ctx.plan)[0]:
            _fail(c, "plan is not batch-sorted", [_batch_sorted(ctx.plan)[1]])
        else:
            _na(c, "no catalog: cannot simulate the ops")
        return c
    problems: list[str] = []
    sorted_ok, why = _batch_sorted(ctx.plan)
    if not sorted_ok:
        problems.append(why)
    for r in sim.refused:
        problems.append(f"{r.action_id}: {r.op.op} {r.op.src_area}:{r.op.src} -> "
                        f"{r.op.dst_area}:{r.op.dst}: {r.reason}")
    c.counts = {"ops": sim.n_ops, "refused": len(sim.refused),
                "batch_sorted": sorted_ok, "collisions": len(sim.state.collisions)}
    c.detail = ("every op sees the tree left by the ops before it"
                if not problems else f"{len(sim.refused)} refused ops")
    return _fail(c, c.detail, problems) if problems else _pass(c, c.detail)


def _batch_sorted(plan: Plan) -> tuple[bool, str]:
    last = -1
    for a in plan.actions:
        if a.batch < last:
            return False, (f"action {a.id} (batch {a.batch}) comes after a batch {last}; "
                           f"sort the plan by batch")
        last = a.batch
    return True, ""


def _check_conservation(ctx: ReviewContext, sim: SimResult | None) -> Check:
    c = Check("2.conservation",
              "every original file ends in exactly one place, with its size unchanged")
    if sim is None:
        return _na(c, "no catalog: no original files to account for")
    problems: list[str] = []
    files = list(ctx.catalog)
    missing = 0
    wrong_size = 0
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
    for a, op in ctx.plan.ops():
        for area, rel in ((op.src_area, op.src), (op.dst_area, op.dst)):
            if not rel:
                continue
            hit = _under(rel, excluded)
            if hit is not None:
                touched += 1
                problems.append(f"{a.id}: {area}:{rel} is inside excluded folder {hit!r}")
    if sim is not None and ctx.catalog is not None:
        for f in ctx.catalog:
            hit = _under(f.rel, excluded)
            if hit is None:
                continue
            place = sim.final_all.get((LIB, f.rel))
            if place != (LIB, f.rel):
                problems.append(f"{f.rel}: excluded file ended at {place}")
    c.counts = {"excluded_folders": len(excluded), "ops_touching": touched}
    return (_fail(c, f"{touched} ops touch an excluded folder", problems)
            if problems else _pass(c, f"none of the {len(excluded)} excluded folders is touched"))


def _check_sidecars(ctx: ReviewContext, sim: SimResult | None) -> Check:
    c = Check("4.sidecars", "every sidecar ends next to its media file with the same stem")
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
            if place is None:
                continue
            if place[0] != sc_place[0]:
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
    # two versions of one photograph in the same final folder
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


def _check_quarantine(ctx: ReviewContext, sim: SimResult | None) -> Check:
    c = Check("6.quarantine",
              "a file is quarantined only for a recorded reason and its keeper stays in the library")
    problems: list[str] = []
    ops = [(a, op) for a, op in ctx.plan.ops()
           if op.op != "mkdir" and op.dst_area == QUAR]
    keeper_n = self_checked = keeper_unresolved = 0
    for a, op in ops:
        if a.kind not in QUARANTINE_KINDS:
            problems.append(f"{a.id}: kind {a.kind!r} must not send files to quarantine")
        if not (a.reason or "").strip():
            problems.append(f"{a.id}: no recorded reason for quarantining {op.src}")
        if not op.keeper:
            continue
        keeper_n += 1
        if sim is None:
            continue                              # keeper identities are n/a without a tree
        keeper_origin = sim.origin_at(LIB, op.keeper)
        if keeper_origin is None:
            problems.append(f"{a.id}: keeper {op.keeper} is not in the library after the plan")
            continue
        # Compare *identities*, not paths: in a version replacement the worse copy at
        # T/x.jpg is quarantined and the better version then moves into T/x.jpg, so the
        # keeper path equals the quarantined path while being a different file.
        prov = sim.op_origin(op)
        if prov is None or prov[0] != LIB:
            keeper_unresolved += 1                   # e.g. a directory quarantine
            continue
        self_checked += 1
        if P.key(prov[1]) == P.key(keeper_origin):
            problems.append(f"{a.id}: {op.src} is its own recorded keeper (same original file)")
    c.counts = {"quarantine_ops": len(ops), "with_keeper": keeper_n,
                "kinds": sorted({a.kind for a, _ in ops}),
                "self_keeper_checked": self_checked if sim is not None else "n/a",
                "keeper_unresolved": keeper_unresolved}
    if problems:
        return _fail(c, f"{len(problems)} quarantine problems", problems)
    if sim is None and keeper_n:
        return _na(c, "keeper identities need a catalog")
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
    c = Check("8.units", "an absorbed source unit leaves no media behind")
    if ctx.units is None:
        return _na(c, "no unit list supplied")
    if sim is None:
        return _na(c, "no catalog: cannot look at the final tree")
    units = []
    for u in ctx.units:
        folder = P.rel(u.get("folder") or u.get("dir") or "")
        mode = str(u.get("mode", "")).strip().lower()
        units.append((folder, mode, u))
    absorb = [(f, u) for f, mode, u in units if mode in ABSORB_MODES]
    problems: list[str] = []
    leftovers = 0
    for folder, u in absorb:
        for e in sim.state.files(LIB):
            if not _is_media(e) or not P.is_under(e.folder, folder):
                continue
            leftovers += 1
            problems.append(f"unit {folder!r} ({u.get('mode')}) still holds {e.rel}")
    c.counts = {"units": len(units), "absorbing": len(absorb), "leftovers": leftovers}
    return (_fail(c, f"{leftovers} media files left in absorbed units", problems)
            if problems else _pass(c, f"{len(absorb)} absorbed units are empty"))


def _check_order(ctx: ReviewContext, sim: SimResult | None) -> Check:
    c = Check("9.order", "renumbered folders run 1..n, series stay contiguous, order is kept")
    if ctx.order is None or not ctx.order:
        return _na(c, "no order decisions supplied")
    if sim is None:
        return _na(c, "no catalog: cannot look at the final names")
    dirs = _dir_finals(sim.state)
    problems: list[str] = []
    renumbered = kept = 0
    series_checked = 0
    for folder, decision in sorted(ctx.order.items()):
        folder = P.rel(folder)
        d = str(decision or "").strip().lower()
        final_folder = dirs.get(folder)
        if final_folder is None:
            final_folder = folder if sim.state.is_dir(LIB, folder) else folder
        images = [e for e in sim.state.files_in(LIB, final_folder) if e.kind == "image"]
        if d in KEEP_ORDER:
            kept += 1
            original = _original_images(ctx, folder)
            if len(original) < 2:
                continue
            remaining = [(r, sim.final_all.get((LIB, r))) for r in original]
            remaining = [(r, p) for r, p in remaining if p and p[0] == LIB
                         and P.key(P.parent(p[1])) == P.key(final_folder)]
            if len(remaining) < 2:
                continue
            want = [r for r, _ in remaining]
            got = [sim.final_all[(LIB, r)][1] for r in want]
            if sorted(got) != got:
                problems.append(f"folder {folder!r}: decision {decision!r} but the order changed")
            continue
        renumbered += 1
        n = len(images)
        numbers: list[int] = []
        bad_names = 0
        for e in images:
            m = _RE_PREFIX.match(e.name)
            if m is None:
                bad_names += 1
                problems.append(f"folder {final_folder!r}: {e.name} has no NNN_ prefix")
                continue
            numbers.append(int(m.group(1)))
        if bad_names:
            continue
        if sorted(numbers) != list(range(1, n + 1)):
            problems.append(f"folder {final_folder!r}: prefixes {sorted(numbers)[:8]}"
                            f"{'...' if n > 8 else ''} do not run 1..{n}")
            continue
        widths = {len(_RE_PREFIX.match(e.name).group(1)) for e in images}
        if widths and min(widths) < 3:
            problems.append(f"folder {final_folder!r}: prefixes are not zero-padded "
                            f"to at least 3 digits")
        # series contiguity, when the caller supplied series
        if ctx.series:
            for series in ctx.series:
                mine = []
                for r in series:
                    place = sim.final_all.get((LIB, P.rel(r)))
                    if place and place[0] == LIB and P.key(P.parent(place[1])) == P.key(final_folder):
                        m = _RE_PREFIX.match(P.name(place[1]))
                        if m:
                            mine.append(int(m.group(1)))
                if len(mine) >= 2:
                    series_checked += 1
                    if sorted(mine) != list(range(min(mine), min(mine) + len(mine))):
                        problems.append(f"folder {final_folder!r}: a series is not contiguous "
                                        f"(prefixes {sorted(mine)[:8]})")
    c.counts = {"order_decisions": len(ctx.order), "renumbered": renumbered,
                "kept": kept, "series": series_checked if ctx.series else "n/a"}
    return (_fail(c, f"{len(problems)} order problems", problems)
            if problems else _pass(c, f"{renumbered} renumbered folders run 1..n"))


def _original_images(ctx: ReviewContext, folder: str) -> list[str]:
    if ctx.catalog is None:
        return []
    key = P.key(folder)
    out = [f.rel for f in ctx.catalog
           if getattr(f, "kind", "") == "image" and P.key(getattr(f, "folder", "")) == key]
    out.sort()
    return out


def _check_names(ctx: ReviewContext, sim: SimResult | None) -> Check:
    c = Check("10.names",
              "no temporary names or collision suffixes remain; new folders ASCII; paths short enough")
    if sim is None:
        return _na(c, "no catalog: cannot look at the final tree")
    marker = ctx.tmp_marker or DEFAULT_TMP_MARKER
    max_path = ctx.max_path or DEFAULT_MAX_PATH
    problems: list[str] = []
    tmp_n = suffix_n = ascii_n = path_n = 0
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
        if marker and marker in e.rel:
            tmp_n += 1
            problems.append(f"temporary name left: {e.area}:{e.rel}")
        if _RE_COLLISION.search(P.name(e.rel)):
            suffix_n += 1
            problems.append(f"collision suffix left: {e.area}:{e.rel}")
        if e.is_dir and e.area == LIB and e.origin is None:
            part = _new_folder_part(sim.state, e.rel)
            if part and not all(ord(ch) < 128 for ch in part):
                ascii_n += 1
                problems.append(f"new folder name is not ASCII: {e.rel}")
        base = roots.get(e.area)
        if base is not None and base + len(e.rel) > max_path:
            path_n += 1
            problems.append(f"path too long ({base + len(e.rel)} > {max_path}): {e.area}:{e.rel}")
    c.counts = {"temporary": tmp_n, "collision_suffixes": suffix_n,
                "non_ascii_new_folders": ascii_n, "too_long": path_n,
                "max_path": max_path,
                "path_length_check": "n/a (no roots configured)" if not roots else "checked"}
    return (_fail(c, f"{len(problems)} naming problems", problems)
            if problems else _pass(c, "no temporary names or suffixes; new folders ASCII; "
                                      "paths under the limit"))


def _check_numbers(ctx: ReviewContext, sim: SimResult | None) -> Check:
    c = Check("11.numbers", "summary numbers equal the numbers recomputed from the plan")
    meta = getattr(ctx.plan, "meta", None) or {}
    keys = [k for k in ("actions_by_kind", "ops_by_kind", "review_by_category") if k in meta]
    if not keys:
        return _na(c, "no plan_meta summary numbers were saved with the plan")
    recomputed = ctx.plan.counts()
    problems: list[str] = []
    for k in keys:
        stored, actual = meta.get(k), recomputed.get(k)
        if stored != actual:
            problems.append(f"{k}: saved {json.dumps(stored, ensure_ascii=False, sort_keys=True)} "
                            f"but the plan has {json.dumps(actual, ensure_ascii=False, sort_keys=True)}")
    c.counts = {"keys_checked": len(keys)}
    return (_fail(c, "saved summary numbers do not match the plan", problems)
            if problems else _pass(c, f"{len(keys)} summary groups match"))


# --------------------------------------------------------------------------- entry
def review(ctx: ReviewContext) -> Report:
    """Run the eleven invariant checks and return a :class:`Report`."""
    plan = ctx.plan
    sim: SimResult | None
    if ctx.catalog is None:
        sim = None
    else:
        sim = simulate(plan, ctx.catalog)
    report = Report(plan_actions=len(plan.actions),
                    plan_ops=sum(len(a.ops) for a in plan.actions),
                    simulated=sim is not None, simulation=sim)
    for fn in (_check_ops, _check_conservation, _check_excluded, _check_sidecars,
               _check_photographs, _check_quarantine, _check_direction, _check_units,
               _check_order, _check_names, _check_numbers):
        report.checks.append(fn(ctx, sim))
    return report
