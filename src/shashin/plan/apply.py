"""Executor: run a plan, dry-run by default, never overwrite anything.

Safety rules enforced here, in code:

* **dry-run by default.** Nothing on disk changes unless ``apply=True``. A dry
  run takes a read-only metadata snapshot of both roots and applies the selected
  ops to it, so every check sees the earlier ops exactly as apply will meet them.
* **one kind at a time.** ``apply=True`` needs an explicit ``kinds`` subset: a
  plan is reviewed and undone batch by batch, never all at once.
* **refuse, don't repair.** A plan that is not batch-sorted, or that has any
  refused op of the selected kinds, is not executed at all.
* **never overwrite.** A destination that exists is refused; ``os.replace`` is
  forbidden. Moves use ``os.rename`` on the same volume and only fall back to
  ``shutil.move`` (after a final existence check) across volumes.
* **absolute paths from the roots only.** Every path is built with
  ``cfg.lib.abs`` / ``cfg.quar.abs``; a relative path containing ``..`` or a
  drive is refused. Excluded folders are refused as well, as a second line of
  defence (the review checks them too).
* **an honest log.** Every executed op is appended to a JSONL log (with the
  source size) and ``flush`` + ``fsync``-ed before the next op starts, so an
  interruption leaves a precise record that ``undo`` can reverse. Execution
  stops on the first error.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import shutil
from dataclasses import dataclass, field
from typing import Iterable

from .. import paths as P
from .model import KINDS, LIB, QUAR, Action, Op, Plan
from .simulate import AREAS, State, valid_rel, wpath

DEFAULT_LOG_NAME = "apply_log.jsonl"


# --------------------------------------------------------------------------- paths
def root_of(cfg, area: str):
    if area == LIB:
        return cfg.lib
    if area == QUAR:
        return cfg.quar
    raise ValueError(f"bad area {area!r}")


def abspath(cfg, area: str, rel: str) -> str:
    return root_of(cfg, area).abs(P.rel(rel))


def _inside_roots(cfg, abs_path: str) -> bool:
    a = os.path.normcase(os.path.abspath(abs_path))
    for keep in ("library", "quarantine"):
        raw = getattr(cfg, keep, "") or ""
        if not raw:
            continue
        base = os.path.normcase(os.path.abspath(os.path.expanduser(raw))).rstrip("\\/")
        if a == base or a.startswith(base + os.sep):
            return True
    return False


def _exists(abs_path: str) -> bool:
    return os.path.exists(wpath(abs_path))


def _same_volume(src: str, dst: str) -> bool:
    if os.name == "nt":
        return os.path.splitdrive(os.path.abspath(src))[0].lower() == \
            os.path.splitdrive(os.path.abspath(dst))[0].lower()
    return _volume(src) == _volume(dst)


def _volume(path: str):
    p = os.path.abspath(path)
    while True:
        try:
            return os.stat(p).st_dev
        except OSError:
            parent = os.path.dirname(p)
            if parent == p:
                return None
            p = parent


# --------------------------------------------------------------------------- result
@dataclass
class OpOutcome:
    """What happened (or would happen) to one op."""

    action_id: str
    kind: str
    op: str
    src: str
    dst: str
    src_area: str = LIB
    dst_area: str = LIB
    status: str = "ready"          # ready | refused | ok | error
    reason: str = ""
    size: int = 0

    def to_dict(self) -> dict:
        return {"action_id": self.action_id, "kind": self.kind, "op": self.op,
                "src": self.src, "src_area": self.src_area, "dst": self.dst,
                "dst_area": self.dst_area, "status": self.status,
                "reason": self.reason, "size": self.size}


@dataclass
class ApplyResult:
    """The outcome of :func:`run` -- also the dry-run report."""

    dry_run: bool = True
    outcomes: list[OpOutcome] = field(default_factory=list)
    error: str = ""
    log_path: str = ""
    planned: int = 0

    @property
    def refused(self) -> list[OpOutcome]:
        return [o for o in self.outcomes if o.status == "refused"]

    @property
    def executed(self) -> int:
        return sum(1 for o in self.outcomes if o.status == "ok")

    @property
    def errors(self) -> list[OpOutcome]:
        return [o for o in self.outcomes if o.status == "error"]

    @property
    def ok(self) -> bool:
        if self.error:
            return False
        if self.dry_run:
            return not self.refused
        return (not self.refused and not self.errors
                and self.executed == len(self.outcomes))

    def counts(self) -> dict:
        by_kind: dict[str, dict[str, int]] = {}
        by_status: dict[str, int] = {}
        for o in self.outcomes:
            by_status[o.status] = by_status.get(o.status, 0) + 1
            by_kind.setdefault(o.kind, {}).setdefault(o.status, 0)
            by_kind[o.kind][o.status] += 1
        return {"planned": self.planned, "by_status": by_status, "by_kind": by_kind}

    def to_text(self) -> str:
        head = "DRY-RUN (no files will change)" if self.dry_run else "APPLY"
        lines = [f"shashin apply: {head}"]
        if self.error:
            lines.append(f"refused: {self.error}")
            return "\n".join(lines) + "\n"
        c = self.counts()
        lines.append(f"selected ops: {self.planned}")
        for status in ("ok", "ready", "refused", "error"):
            n = c["by_status"].get(status, 0)
            if n:
                lines.append(f"  {status:<8} {n}")
        for kind in sorted(c["by_kind"]):
            parts = ", ".join(f"{s} {n}" for s, n in sorted(c["by_kind"][kind].items()))
            lines.append(f"  {kind:<22} {parts}")
        if self.dry_run and self.refused:
            lines.append("refusals (the op would not be executed):")
            for o in self.refused[:20]:
                lines.append(f"  {o.action_id}: {o.op} {o.src_area}:{o.src} -> "
                             f"{o.dst_area}:{o.dst}: {o.reason}")
        if not self.dry_run:
            lines.append(f"executed: {self.executed} of {len(self.outcomes)}")
            if self.log_path:
                lines.append(f"log: {self.log_path}")
        elif not self.error:
            lines.append("dry run complete; re-run with --apply and --kinds after reviewing")
        return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- guards
def _norm_kinds(kinds) -> set[str] | None:
    if kinds is None:
        return None
    if isinstance(kinds, str):
        items = kinds.split(",")
    else:
        items = list(kinds)
    return {str(k).strip() for k in items if str(k).strip()}


def _excluded(cfg, rel: str) -> str | None:
    folders = getattr(cfg, "exclude", None) or ()
    for folder in folders:
        if P.is_under(rel, folder):
            return folder
    return None


def _guard(cfg, op: Op) -> str:
    """Static safety checks that need no disk access. Returns a reason or ''."""
    if op.op not in ("move", "rename", "mkdir"):
        return f"unknown op {op.op!r}"
    if op.src_area not in AREAS or op.dst_area not in AREAS:
        return f"bad area {op.src_area!r} -> {op.dst_area!r}"
    for area, rel in ((op.src_area, op.src), (op.dst_area, op.dst)):
        if not rel:
            continue
        if not valid_rel(rel):
            return f"unsafe path {area}:{rel!r} (absolute or contains '..')"
        hit = _excluded(cfg, rel)
        if hit is not None:
            return f"path is inside excluded folder {hit!r}: {area}:{rel}"
    if op.op == "rename":
        try:
            op.validate_shape()
        except Exception as exc:  # noqa: BLE001
            return f"bad rename: {exc}"
    return ""


def _preflight(cfg, op: Op) -> str:
    """Check the op against the real disk right before executing it."""
    if op.op == "mkdir":
        dst = abspath(cfg, op.dst_area, op.dst)
        if _exists(dst) and not os.path.isdir(wpath(dst)):
            return "mkdir target exists as a file"
        return ""
    src = abspath(cfg, op.src_area, op.src)
    dst = abspath(cfg, op.dst_area, op.dst)
    if not _exists(src):
        return "source missing"
    case_only = (op.src_area == op.dst_area and
                 P.key(op.src) == P.key(op.dst) and
                 P.rel(op.src) != P.rel(op.dst))
    if not case_only and _exists(dst):
        return "destination exists (conflict, never overwritten)"
    if op.src_area == op.dst_area and P.key(op.src) == P.key(op.dst) \
            and P.rel(op.src) == P.rel(op.dst):
        return "source and destination are the same path"
    return ""


# --------------------------------------------------------------------------- execution
def _execute_op(op: Op, cfg) -> int:
    """Perform one op on disk and return the source size (0 for mkdir).

    Raises OSError on failure; the caller records it and stops.
    """
    if op.op == "mkdir":
        os.makedirs(wpath(abspath(cfg, op.dst_area, op.dst)), exist_ok=True)
        return 0
    src = abspath(cfg, op.src_area, op.src)
    dst = abspath(cfg, op.dst_area, op.dst)
    size = 0
    try:
        if os.path.isfile(wpath(src)):
            size = os.path.getsize(wpath(src))
    except OSError:
        size = 0
    parent = os.path.dirname(dst)
    if parent:
        os.makedirs(wpath(parent), exist_ok=True)
    case_only = (op.src_area == op.dst_area and P.key(op.src) == P.key(op.dst)
                 and P.rel(op.src) != P.rel(op.dst))
    if _exists(dst) and not case_only:
        raise FileExistsError(f"destination appeared meanwhile: {dst}")
    if _same_volume(src, dst):
        os.rename(wpath(src), wpath(dst))
    else:
        shutil.move(wpath(src), wpath(dst))
    return size


def _log_record(outcome: OpOutcome) -> dict:
    return {
        "time": dt.datetime.now().isoformat(timespec="seconds"),
        "action_id": outcome.action_id,
        "kind": outcome.kind,
        "op": outcome.op,
        "src": outcome.src,
        "src_area": outcome.src_area,
        "dst": outcome.dst,
        "dst_area": outcome.dst_area,
        "size": outcome.size,
        "status": outcome.status,
        "reason": outcome.reason,
    }


def _append_log(fh, outcome: OpOutcome) -> None:
    fh.write(json.dumps(_log_record(outcome), ensure_ascii=False) + "\n")
    fh.flush()
    os.fsync(fh.fileno())


# --------------------------------------------------------------------------- run
def run(cfg, plan: Plan, kinds=None, apply: bool = False, limit: int | None = None,
        log_path: str | None = None) -> ApplyResult:
    """Execute (or dry-run) the selected kinds of ``plan``.

    ``kinds`` is a comma string, an iterable, or ``None`` for all kinds (allowed
    only in a dry run). ``limit`` caps the number of actions. The plan must be
    batch-sorted; ``apply=True`` refuses anything that is not safe to execute
    right now, and executes nothing in that case.
    """
    result = ApplyResult(dry_run=not apply)
    kinds_set = _norm_kinds(kinds)
    if kinds_set is not None:
        unknown = sorted(kinds_set - set(KINDS))
        if unknown:
            result.error = (f"unknown kind(s) {', '.join(unknown)}; "
                            f"available: {', '.join(KINDS)}")
            return result
    # batch order: apply walks batch by batch, so an unsorted plan is refused
    last = -1
    for a in plan.actions:
        if a.batch < last:
            result.error = (f"plan is not batch-sorted: action {a.id} (batch {a.batch}) "
                            f"comes after batch {last}; run plan.sort() first")
            return result
        last = a.batch
    if apply and not kinds_set:
        result.error = ("refusing to apply without an explicit --kinds subset: apply one "
                        "kind at a time so each batch can be reviewed and undone on its own; "
                        "available: " + ", ".join(f"{k}" for k in KINDS))
        return result
    actions: list[Action] = [a for a in plan.actions
                             if kinds_set is None or a.kind in kinds_set]
    if limit is not None:
        if limit <= 0:
            result.error = f"--limit must be positive, got {limit}"
            return result
        actions = actions[:limit]
    if log_path is None:
        log_name = getattr(getattr(cfg, "plan", None), "log_name", DEFAULT_LOG_NAME) \
            or DEFAULT_LOG_NAME
        log_path = os.path.join(cfg.work, "plan", log_name)
    abs_log = os.path.abspath(os.path.expanduser(log_path))
    if _inside_roots(cfg, abs_log):
        result.error = f"refusing a log file inside the library or quarantine: {abs_log}"
        return result
    result.log_path = abs_log
    if not actions:
        if apply:
            result.error = "no actions selected"
        return result

    # ---- dry run and pre-flight: simulate on a read-only snapshot of the disk
    state = State.from_disk(cfg)
    selected: list[tuple[Action, Op]] = []
    for action in actions:
        for op in action.ops:
            outcome = OpOutcome(action.id, action.kind, op.op, op.src, op.dst,
                                op.src_area, op.dst_area)
            reason = _guard(cfg, op)
            if not reason:
                ok, why = state.apply(op)
                if not ok:
                    reason = why
            if reason:
                outcome.status = "refused"
                outcome.reason = reason
            selected.append((action, op))
            result.outcomes.append(outcome)
            result.planned += 1
    if apply and result.refused:
        result.error = (f"refusing to apply: {len(result.refused)} of {result.planned} "
                        f"ops are refused in the dry run; re-run without --apply to list them")
        return result
    if not apply:
        return result                     # DRY RUN: nothing below touches the disk

    # ---- execute, one log line per op, flush + fsync before the next op
    fh = None
    try:
        os.makedirs(os.path.dirname(abs_log), exist_ok=True)
        fh = open(abs_log, "a", encoding="utf-8")
        for outcome in result.outcomes:
            if outcome.status == "refused":
                continue
            op = Op(outcome.op, outcome.src, outcome.dst, outcome.src_area,
                    outcome.dst_area)
            reason = _guard(cfg, op) or _preflight(cfg, op)
            if reason:
                outcome.status = "error"
                outcome.reason = reason
                result.error = (f"stopped at {outcome.action_id} "
                                f"({outcome.op} {outcome.src}): {reason}")
                _append_log(fh, outcome)
                break
            try:
                size = _execute_op(op, cfg)
            except (OSError, shutil.Error) as exc:
                outcome.status = "error"
                outcome.reason = f"{type(exc).__name__}: {exc}"
                result.error = (f"stopped at {outcome.action_id} "
                                f"({outcome.op} {outcome.src}): {outcome.reason}")
                _append_log(fh, outcome)
                break
            outcome.status = "ok"
            outcome.size = size
            _append_log(fh, outcome)
    finally:
        if fh is not None:
            fh.close()
    return result
