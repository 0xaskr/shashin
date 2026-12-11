"""Executor: run a reviewed plan, dry-run by default, never overwrite anything.

Safety rules enforced here, in code:

* **dry-run by default.** Nothing on disk changes unless ``apply=True``. A dry
  run takes a read-only metadata snapshot of both roots and applies the selected
  ops to it, so every check sees the earlier ops exactly as apply will meet them.
* **the review gates the apply.** ``apply=True`` needs ``review_report.json`` in
  the plan directory; it must be ok (or every failed invariant accepted with
  ``accept``) and its sha256 over ``plan.jsonl`` + ``plan_meta.json`` must match
  the plan on disk. A missing/not-ok/stale report is a refusal, not a warning.
* **one kind at a time, in batch order.** ``apply=True`` needs an explicit
  ``kinds`` subset, and an earlier batch of the same plan must already have an
  ``ok`` record in the log before a later batch may run.
* **confirmation.** Actions marked ``severity="confirm"`` are skipped and reported
  as "needs confirmation"; they run only when their id is in the approvals file
  (``--approved FILE``).
* **refuse, don't repair.** A plan that is not batch-sorted, or that has any
  refused op of the selected kinds, is not executed at all.
* **never overwrite.** A destination that exists is refused. Files move with
  ``os.link`` + ``os.unlink`` (atomic no-replace on drvfs, where ``os.rename``
  *does* overwrite); plain rename is used only for a samefile case-only rename and
  for directories. A size recorded on the op is checked before the move.
* **absolute paths from the roots only.** Every path is built with
  ``cfg.lib.abs`` / ``cfg.quar.abs``; a prefix of an excluded folder and a name
  inside an excluded folder are both refused. A log file inside the roots is
  refused.
* **an honest log.** Every executed op is appended to a JSONL log with a run id,
  the plan hash, the quarantine reason and the keeper; lines are ``flush`` +
  ``fsync``-ed before the next op starts. Execution stops on the first error. A
  rerun skips ops whose ``(action, src, dst)`` is already logged ``ok``.
"""
from __future__ import annotations

import datetime as dt
import errno
import json
import os
import shutil
from dataclasses import dataclass, field

from .. import paths as P
from ..paths import Root
from .model import DIR_OP_KINDS, KINDS, LIB, QUAR, RMDIR_KINDS, Action, Op, Plan
from .review import plan_hash
from .simulate import AREAS, State, check_op_kind, wpath

DEFAULT_LOG_NAME = "apply_log.jsonl"

#: outcome of the review gate
GATE_MISSING = "missing"
GATE_STALE = "stale"
GATE_FAILED = "failed"
GATE_OK = "ok"
GATE_ACCEPTED = "accepted"


# --------------------------------------------------------------------------- paths
def root_of(cfg, area: str):
    if area == LIB:
        return cfg.lib
    if area == QUAR:
        return cfg.quar
    raise ValueError(f"bad area {area!r}")


def abspath(cfg, area: str, rel: str) -> str:
    return root_of(cfg, area).abs(rel)


def _inside_roots(cfg, abs_path: str) -> bool:
    """True when the absolute path is inside the configured library/quarantine.

    Uses ``Root.to_rel`` so a Windows-form root configured under WSL is still
    matched against the native path.
    """
    for keep in ("library", "quarantine"):
        raw = getattr(cfg, keep, "") or ""
        if not raw:
            continue
        try:
            if Root(raw).to_rel(abs_path) is not None:
                return True
        except (OSError, ValueError):
            continue
    return False


def _exists(abs_path: str) -> bool:
    return os.path.exists(wpath(abs_path))


def _samefile(a: str, b: str) -> bool:
    try:
        return os.path.samefile(wpath(a), wpath(b))
    except OSError:
        return False


# --------------------------------------------------------------------------- review gate
@dataclass
class Gate:
    status: str = GATE_MISSING
    message: str = ""
    failed: list[str] = field(default_factory=list)
    accepted: list[str] = field(default_factory=list)
    plan_sha256: str = ""

    @property
    def ok(self) -> bool:
        return self.status in (GATE_OK, GATE_ACCEPTED)


def check_review_gate(plan_dir: str, accept=()) -> Gate:
    """The review report must exist, be ok (or accepted) and match the plan."""
    accept = {str(a).strip() for a in (accept or ()) if str(a).strip()}
    report_path = os.path.join(plan_dir, "review_report.json")
    if not os.path.isfile(report_path):
        return Gate(GATE_MISSING,
                    f"no review_report.json in {plan_dir}; run `shashin review --write`")
    try:
        with open(report_path, encoding="utf-8") as f:
            doc = json.load(f)
    except (OSError, ValueError) as exc:
        return Gate(GATE_FAILED, f"unreadable review_report.json: {exc}")
    if not isinstance(doc, dict):
        return Gate(GATE_FAILED, "review_report.json is not an object")
    current = plan_hash(plan_dir)
    if current is None:
        return Gate(GATE_MISSING,
                    "the plan directory has no plan.jsonl/plan_meta.json to hash")
    stored = str(doc.get("plan_sha256") or "")
    if not stored:
        return Gate(GATE_STALE,
                    "review_report.json has no plan hash; re-run `shashin review --write`")
    if stored != current:
        return Gate(GATE_STALE,
                    "the review is stale: plan.jsonl/plan_meta.json changed after the review")
    failed = [str(c.get("id")) for c in doc.get("checks", [])
              if isinstance(c, dict) and c.get("status") == "fail"]
    if doc.get("ok") is True:
        return Gate(GATE_OK, "review passed", plan_sha256=stored)
    if failed and set(failed) <= accept:
        return Gate(GATE_ACCEPTED,
                    "review failed but every failed invariant is accepted: "
                    + ", ".join(sorted(failed)),
                    failed=failed, accepted=sorted(failed), plan_sha256=stored)
    missing = sorted(set(failed) - accept)
    detail = ", ".join(missing) if missing else "the report is not ok"
    return Gate(GATE_FAILED,
                f"the review is not ok ({detail}); accept a failed invariant with "
                f"--accept CHECK_ID only if you really mean it",
                failed=failed, plan_sha256=stored)


def read_approved(path: str) -> set[str]:
    """Action ids from an approvals file: one per line, ``#`` starts a comment."""
    ids: set[str] = set()
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.split("#", 1)[0].strip()
            if line:
                ids.add(line)
    return ids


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
    status: str = "ready"   # ready | ok | refused | needs-confirmation | already-applied | error
    reason: str = ""
    size: int = 0
    op_obj: object | None = field(default=None, repr=False)   # the plan's Op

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
    review_status: str = ""
    review_message: str = ""
    accepted: list[str] = field(default_factory=list)
    run_id: str = ""

    @property
    def refused(self) -> list[OpOutcome]:
        return [o for o in self.outcomes if o.status == "refused"]

    @property
    def needs_confirmation(self) -> list[OpOutcome]:
        return [o for o in self.outcomes if o.status == "needs-confirmation"]

    @property
    def already_applied(self) -> list[OpOutcome]:
        return [o for o in self.outcomes if o.status == "already-applied"]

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
        if self.refused or self.errors:
            return False
        if self.dry_run:
            return True
        return not any(o.status == "ready" for o in self.outcomes)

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
        if self.review_status:
            lines.append(f"review gate: {self.review_status}"
                         + (f" ({self.review_message})" if self.review_message else ""))
        if self.error:
            lines.append(f"refused: {self.error}")
            return "\n".join(lines) + "\n"
        c = self.counts()
        lines.append(f"selected ops: {self.planned}")
        for status in ("ok", "ready", "refused", "needs-confirmation",
                       "already-applied", "error"):
            n = c["by_status"].get(status, 0)
            if n:
                lines.append(f"  {status:<18} {n}")
        for kind in sorted(c["by_kind"]):
            parts = ", ".join(f"{s} {n}" for s, n in sorted(c["by_kind"][kind].items()))
            lines.append(f"  {kind:<22} {parts}")
        if self.dry_run and self.refused:
            lines.append("refusals (the op would not be executed):")
            for o in self.refused[:20]:
                lines.append(f"  {o.action_id}: {o.op} {o.src_area}:{o.src} -> "
                             f"{o.dst_area}:{o.dst}: {o.reason}")
        if self.needs_confirmation:
            ids = sorted({o.action_id for o in self.needs_confirmation})
            lines.append(f"needs confirmation ({len(ids)} actions, not executed): "
                         + ", ".join(ids[:10]) + (" ..." if len(ids) > 10 else ""))
            lines.append("  list these in an approvals file and pass --approved FILE")
        if self.accepted:
            lines.append("accepted failed invariants: " + ", ".join(self.accepted))
        if not self.dry_run:
            lines.append(f"executed: {self.executed} of {len(self.outcomes)}")
            if self.run_id:
                lines.append(f"run: {self.run_id}")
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


def _excluded_hits(cfg, rel: str) -> list[str]:
    """Excluded folders the path is inside, or that are inside the path."""
    out = []
    for folder in getattr(cfg, "exclude", None) or ():
        if P.is_under(rel, folder) or P.is_under(folder, rel):
            out.append(folder)
    return out


def _guard(cfg, kind: str, op: Op) -> str:
    """Static safety checks that need no disk access. Returns a reason or ''."""
    if op.op not in ("move", "rename", "mkdir", "rmdir"):
        return f"unknown op {op.op!r}"
    try:
        op.validate_shape()
    except Exception as exc:  # noqa: BLE001 - report instead of touching anything
        return f"bad op shape: {exc}"
    if op.src_area not in AREAS or op.dst_area not in AREAS:
        return f"bad area {op.src_area!r} -> {op.dst_area!r}"
    bad_kind = check_op_kind(kind, op)
    if bad_kind:
        return bad_kind
    for area, rel in ((op.src_area, op.src), (op.dst_area, op.dst)):
        if not rel:
            continue
        hits = _excluded_hits(cfg, rel)
        if hits:
            return f"path touches excluded folder {hits[0]!r}: {area}:{rel}"
    return ""


def _preflight(cfg, op: Op) -> str:
    """Check the op against the real disk right before executing it."""
    if op.op == "mkdir":
        dst = abspath(cfg, op.dst_area, op.dst)
        if _exists(dst) and not os.path.isdir(wpath(dst)):
            return "mkdir target exists as a file"
        return ""
    if op.op == "rmdir":
        dst = abspath(cfg, op.dst_area, op.dst)
        if not _exists(dst):
            return "rmdir target missing"
        if not os.path.isdir(wpath(dst)):
            return "rmdir target is not a directory"
        return ""
    src = abspath(cfg, op.src_area, op.src)
    dst = abspath(cfg, op.dst_area, op.dst)
    if not _exists(src):
        return "source missing"
    src_is_dir = os.path.isdir(wpath(src))
    if op.role == "dir" and not src_is_dir:
        return "source is not a directory"
    if op.role != "dir" and src_is_dir:
        return "source is a directory (a directory op is expected)"
    if op.role != "dir" and op.size is not None:
        try:
            actual = os.path.getsize(wpath(src))
        except OSError:
            actual = -1
        if actual != op.size:
            return f"size mismatch: the plan expects {op.size} bytes, found {actual}"
    if _exists(dst):
        same = (op.src_area == op.dst_area and P.key(op.src) == P.key(op.dst)
                and P.rel(op.src) != P.rel(op.dst) and _samefile(src, dst))
        if not same:
            return "destination exists (conflict, never overwritten)"
    return ""


# --------------------------------------------------------------------------- execution
def _copy_exclusive(src: str, dst: str) -> int:
    """Copy to a *new* destination (fails if it appeared) and drop the source."""
    size = 0
    with open(wpath(src), "rb") as fin:
        with open(wpath(dst), "xb") as fout:   # 'x': never overwrite
            while True:
                chunk = fin.read(1 << 20)
                if not chunk:
                    break
                fout.write(chunk)
                size += len(chunk)
            fout.flush()
            os.fsync(fout.fileno())
    os.unlink(wpath(src))
    return size


def _execute_op(op: Op, cfg) -> int:
    """Perform one op on disk and return the source size (0 for mkdir/rmdir)."""
    if op.op == "mkdir":
        os.makedirs(wpath(abspath(cfg, op.dst_area, op.dst)), exist_ok=True)
        return 0
    if op.op == "rmdir":
        os.rmdir(wpath(abspath(cfg, op.dst_area, op.dst)))
        return 0
    src = abspath(cfg, op.src_area, op.src)
    dst = abspath(cfg, op.dst_area, op.dst)
    src_is_dir = os.path.isdir(wpath(src))
    size = 0
    if not src_is_dir:
        try:
            size = os.path.getsize(wpath(src))
        except OSError:
            size = 0
    parent = os.path.dirname(dst)
    if parent:
        os.makedirs(wpath(parent), exist_ok=True)
    case_only = (op.src_area == op.dst_area and P.key(op.src) == P.key(op.dst)
                 and P.rel(op.src) != P.rel(op.dst))
    if _exists(dst) and not (case_only and _samefile(src, dst)):
        raise FileExistsError(f"destination appeared meanwhile: {dst}")
    if case_only and _samefile(src, dst):
        os.rename(wpath(src), wpath(dst))     # same file: only the spelling changes
        return size
    if src_is_dir:
        os.rename(wpath(src), wpath(dst))
        return size
    try:
        os.link(wpath(src), wpath(dst))       # atomic "create only if absent"
    except FileExistsError:
        raise
    except OSError as exc:
        if exc.errno not in (errno.EXDEV, errno.EPERM, errno.EMLINK, errno.ENOSYS,
                             errno.EOPNOTSUPP) and getattr(exc, "winerror", None) != 17:
            raise
        return _copy_exclusive(src, dst)      # another volume / no hard links
    os.unlink(wpath(src))
    return size


def _op_key(action_id: str, op: Op) -> tuple:
    return (action_id, op.op, op.src, op.src_area, op.dst, op.dst_area)


def _apply_records(plan_sha256: str, records: list[dict]):
    """(ok keys, per-action ok op keys) for records of *this* plan."""
    ok_keys: set[tuple] = set()
    keyed: dict[str, set[tuple]] = {}
    for rec in records:
        if rec.get("status") != "ok":
            continue
        if plan_sha256 and rec.get("plan_sha256") not in (None, plan_sha256):
            continue
        op = str(rec.get("op", ""))
        key = (rec.get("action_id", ""), op, rec.get("src", ""),
               rec.get("src_area", LIB), rec.get("dst", ""), rec.get("dst_area", LIB))
        ok_keys.add(key)
        keyed.setdefault(str(rec.get("action_id", "")), set()).add(
            (op, rec.get("src", ""), rec.get("src_area", LIB),
             rec.get("dst", ""), rec.get("dst_area", LIB)))
    return ok_keys, keyed


def _log_line(fh, record: dict) -> None:
    fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    fh.flush()
    os.fsync(fh.fileno())


def _new_run_id(plan_sha256: str) -> str:
    # microseconds keep two runs in the same second distinct (undo --run needs ids)
    stamp = dt.datetime.now().strftime("%Y%m%dT%H%M%S%f")
    return f"{stamp}-{(plan_sha256 or 'noplan')[:8]}"


# --------------------------------------------------------------------------- run
def run(cfg, plan: Plan, kinds=None, apply: bool = False, limit: int | None = None,
        log_path: str | None = None, plan_dir: str | None = None,
        approved=None, accept=(), catalog=None) -> ApplyResult:
    """Execute (or dry-run) the selected kinds of ``plan``.

    ``kinds`` is a comma string, an iterable, or ``None`` for all kinds (allowed
    only in a dry run). ``limit`` caps the number of actions. ``plan_dir`` is the
    directory holding ``plan.jsonl``/``review_report.json`` (required for
    ``apply=True``; defaults to the log's directory). ``approved`` is a set of
    action ids whose ``severity="confirm"`` actions may run; ``accept`` lists the
    failed invariant ids the user accepts. ``catalog`` lets apply re-check the
    config's ``exclude`` entries.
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
    if limit is not None and limit <= 0:
        result.error = f"--limit must be positive, got {limit}"
        return result
    if log_path is None:
        log_name = getattr(getattr(cfg, "plan", None), "log_name", DEFAULT_LOG_NAME) \
            or DEFAULT_LOG_NAME
        log_path = os.path.join(cfg.work, "plan", log_name)
    abs_log = os.path.abspath(os.path.expanduser(log_path))
    if _inside_roots(cfg, abs_log):
        result.error = f"refusing a log file inside the library or quarantine: {abs_log}"
        return result
    result.log_path = abs_log
    if plan_dir is None:
        plan_dir = os.path.dirname(abs_log)
    plan_dir = os.path.abspath(os.path.expanduser(plan_dir))

    # ---- the review gate
    gate = check_review_gate(plan_dir, accept)
    result.review_status = gate.status
    result.review_message = gate.message
    result.accepted = gate.accepted
    if apply and not gate.ok:
        result.error = f"the review gate refused the plan: {gate.message}"
        return result

    # ---- config sanity: an exclude that names no folder protects nothing
    if catalog is not None and apply:
        try:
            from ..tiers import require_excludes
            require_excludes(cfg, catalog)
        except ValueError as exc:
            result.error = str(exc)
            return result
        if not getattr(cfg, "exclude", None):
            result.error = ("config.exclude is empty: the protected folder would be "
                            "unprotected; review and apply need a real exclude list")
            return result

    actions: list[Action] = [a for a in plan.actions
                             if kinds_set is None or a.kind in kinds_set]
    if limit is not None:
        actions = actions[:limit]
    if not actions:
        if apply:
            result.error = "no actions selected"
        return result

    # ---- the log: earlier batches and already applied ops
    records: list[dict] = []
    if os.path.isfile(abs_log):
        from .undo import read_log
        try:
            records = read_log(abs_log)
        except (OSError, ValueError) as exc:
            result.error = f"cannot read the apply log: {exc}"
            return result
    current_hash = plan_hash(plan_dir) or ""
    ok_keys, keyed = _apply_records(current_hash, records)
    if apply and kinds_set:
        first_batch = min(KINDS[k] for k in kinds_set)
        earlier = [a for a in plan.actions
                   if a.ops and a.batch < first_batch and a.kind not in kinds_set]
        for action in earlier:
            done = keyed.get(action.id, set())
            need = {(op.op, op.src, op.src_area, op.dst, op.dst_area)
                    for op in action.ops}
            if not need <= done:
                result.error = (
                    f"batch order: {action.kind} (batch {action.batch}) must be applied "
                    f"before batch {first_batch}; action {action.id} has no complete ok "
                    f"record in the log")
                return result

    # ---- dry run and pre-flight: simulate on a read-only snapshot of the disk
    approved_ids = {str(a).strip() for a in (approved or ()) if str(a).strip()}
    state = State.from_disk(cfg, with_size=True)
    if state.collisions:
        # two disk names that differ only by case fold (e.g. a race on drvfs);
        # one of them would be invisible to the simulation, so refuse outright
        result.error = (f"the disk has {len(state.collisions)} names that collide on an "
                        f"NTFS key, e.g. {state.collisions[0].get('rel')!r}; fix them first")
        return result
    for action in actions:
        for op in action.ops:
            outcome = OpOutcome(action.id, action.kind, op.op, op.src, op.dst,
                                op.src_area, op.dst_area)
            outcome.op_obj = op
            result.outcomes.append(outcome)
            result.planned += 1
            if action.severity == "confirm" and action.id not in approved_ids:
                outcome.status = "needs-confirmation"
                outcome.reason = f"action {action.id} is marked confirm; list it in --approved"
                continue
            if _op_key(action.id, op) in ok_keys:
                outcome.status = "already-applied"
                outcome.reason = "already logged ok for this plan"
                continue
            reason = _guard(cfg, action.kind, op)
            if not reason and op.op not in ("mkdir", "rmdir"):
                entry = state.get(op.src_area, op.src)
                if op.size is not None and entry is not None and not entry.is_dir \
                        and entry.size and entry.size != op.size:
                    reason = (f"size mismatch: the plan expects {op.size} bytes, "
                              f"found {entry.size}")
            if not reason:
                ok, why = state.apply(op, kind=action.kind)
                if not ok:
                    reason = why
            if reason:
                outcome.status = "refused"
                outcome.reason = reason
    if apply and result.refused:
        result.error = (f"refusing to apply: {len(result.refused)} of {result.planned} "
                        f"ops are refused in the dry run; re-run without --apply to list them")
        return result
    if apply and result.needs_confirmation and kinds_set:
        # a skipped confirm action means its batch never completed; a later batch must
        # not run on a state the review only checked with that action applied (B3/B2)
        last_batch = max(KINDS[k] for k in kinds_set)
        blocked = {o.action_id for o in result.needs_confirmation
                   if KINDS[o.kind] < last_batch}
        if blocked:
            result.error = (
                "approve the confirm actions of the earlier batch before applying a "
                "later batch: " + ", ".join(sorted(blocked)[:10]))
            return result
    if not apply:
        return result                     # DRY RUN: nothing below touches the disk

    # ---- execute, one log line per op, flush + fsync before the next op
    result.run_id = _new_run_id(current_hash)
    fh = None
    try:
        os.makedirs(os.path.dirname(abs_log), exist_ok=True)
        fh = open(abs_log, "a", encoding="utf-8")
        _log_line(fh, {
            "type": "run",
            "time": dt.datetime.now().isoformat(timespec="seconds"),
            "run_id": result.run_id,
            "plan_sha256": current_hash,
            "mode": "apply",
            "kinds": sorted(kinds_set or ()),
            "limit": limit,
            "accepted_checks": gate.accepted,
            "approved_actions": sorted(approved_ids),
        })
        for outcome in result.outcomes:
            if outcome.status in ("refused", "needs-confirmation", "already-applied"):
                continue
            op = outcome.op_obj or Op(outcome.op, outcome.src, outcome.dst,
                                      outcome.src_area, outcome.dst_area)
            reason = _guard(cfg, outcome.kind, op) or _preflight(cfg, op)
            if reason:
                outcome.status = "error"
                outcome.reason = reason
                result.error = (f"stopped at {outcome.action_id} "
                                f"({outcome.op} {outcome.src}): {reason}")
                _log_line(fh, _record(outcome, result.run_id, current_hash, op))
                break
            try:
                size = _execute_op(op, cfg)
            except (OSError, shutil.Error) as exc:
                outcome.status = "error"
                outcome.reason = f"{type(exc).__name__}: {exc}"
                result.error = (f"stopped at {outcome.action_id} "
                                f"({outcome.op} {outcome.src}): {outcome.reason}")
                _log_line(fh, _record(outcome, result.run_id, current_hash, op))
                break
            outcome.status = "ok"
            outcome.size = size
            _log_line(fh, _record(outcome, result.run_id, current_hash, op))
    finally:
        if fh is not None:
            fh.close()
    return result


def _record(outcome: OpOutcome, run_id: str, plan_sha: str, op: Op) -> dict:
    return {
        "type": "op",
        "time": dt.datetime.now().isoformat(timespec="seconds"),
        "run_id": run_id,
        "plan_sha256": plan_sha,
        "action_id": outcome.action_id,
        "kind": outcome.kind,
        "op": outcome.op,
        "src": outcome.src,
        "src_area": outcome.src_area,
        "dst": outcome.dst,
        "dst_area": outcome.dst_area,
        "role": op.role,
        "size": outcome.size,
        "why": op.why,
        "keeper": op.keeper,
        "status": outcome.status,
        "reason": outcome.reason,
    }
