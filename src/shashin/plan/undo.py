"""Undo: reverse an apply log, dry-run by default, without deleting anything.

The apply log is the only record of what happened, so undo walks it *backwards*
and reverses every successfully applied op:

* ``move`` / ``rename``  -> the file goes back from the logged destination to the
  logged source;
* ``rmdir`` -> the folder is created again (``mkdir``);
* ``mkdir`` -> the created folder is left in place (shashin never deletes) and the
  log records that decision.

Readiness is decided *sequentially* on a simulated tree, starting from the disk
and applying each reversal before checking the next entry. A version replacement,
a rename chain or a swap cycle therefore resolves step by step, exactly as the
apply run met it -- an earlier check against one frozen disk state would refuse a
legitimate undo. When any entry is genuinely unsafe (the file is missing, its
original place is occupied by a different file, or it changed since apply) an
``--apply`` undo refuses completely and changes nothing; a dry run lists every
problem. Undo appends its own records to the same log (with ``undo_of``), so a
second undo never reverses an op twice. ``run``/``kinds`` select one apply run or
one kind batch to reverse on its own.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import shutil
from collections import Counter
from dataclasses import dataclass, field

from .. import paths as P
from .apply import (DEFAULT_LOG_NAME, _exists, _guard, _inside_roots, _preflight,
                    _execute_op, abspath)
from .model import LIB, Op
from .simulate import State, wpath

DEFAULT_LOG = DEFAULT_LOG_NAME


# --------------------------------------------------------------------------- result
@dataclass
class UndoEntry:
    """One reversed (or refused) op from the log."""

    index: int
    op: str
    src: str
    dst: str
    src_area: str = LIB
    dst_area: str = LIB
    status: str = "ready"          # ready | unsafe | kept | undone | error
    reason: str = ""
    size: int = 0
    record: dict = field(default_factory=dict)
    reverse_op: Op | None = field(default=None, repr=False)

    @property
    def ok(self) -> bool:
        return self.status in ("ready", "kept", "undone")

    def to_text_line(self) -> str:
        where = f"{self.op} {self.dst_area}:{self.dst} -> {self.src_area}:{self.src}"
        return f"  [{self.status}] {where}" + (f": {self.reason}" if self.reason else "")


@dataclass
class UndoResult:
    dry_run: bool = True
    entries: list[UndoEntry] = field(default_factory=list)
    error: str = ""
    log_path: str = ""
    executed: int = 0
    run_id: str | None = None

    @property
    def unsafe(self) -> list[UndoEntry]:
        return [e for e in self.entries if e.status in ("unsafe", "error")]

    @property
    def planned(self) -> int:
        return sum(1 for e in self.entries if e.status in ("ready", "undone"))

    @property
    def ok(self) -> bool:
        if self.error or self.unsafe:
            return False
        if self.dry_run:
            return True
        return self.executed == self.planned

    def counts(self) -> dict:
        return {"to_undo": len(self.entries),
                **{s: n for s, n in sorted(Counter(e.status for e in self.entries).items())}}

    def to_text(self) -> str:
        head = "DRY-RUN (no files will change)" if self.dry_run else "UNDO"
        lines = [f"shashin undo: {head}", f"log: {self.log_path}"]
        if self.run_id:
            lines.append(f"run: {self.run_id}")
        if self.error:
            lines.append(f"refused: {self.error}")
            return "\n".join(lines) + "\n"
        c = self.counts()
        lines.append(f"operations to undo: {c['to_undo']}")
        for status in ("ready", "kept", "unsafe", "undone", "error"):
            n = c.get(status, 0)
            if n:
                lines.append(f"  {status:<8} {n}")
        for e in self.entries:
            if e.status in ("unsafe", "error", "kept"):
                lines.append(e.to_text_line())
        if self.dry_run:
            lines.append("dry run complete; re-run with --apply to reverse the ops")
        else:
            lines.append(f"reversed {self.executed} operations")
        return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- log
def read_log(path: str) -> list[dict]:
    """Read an apply log (JSONL). Raises ValueError on a malformed line."""
    out: list[dict] = []
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{n}: unreadable log line: {exc}") from exc
            if not isinstance(rec, dict):
                raise ValueError(f"{path}:{n}: log line is not an object")
            out.append(rec)
    return out


def _rec_key(rec: dict) -> tuple:
    return (rec.get("op"), rec.get("src"), rec.get("src_area", LIB),
            rec.get("dst"), rec.get("dst_area", LIB))


def _already_undone(records: list[dict]) -> Counter:
    """Ops a previous undo already reversed (or deliberately left in place)."""
    c: Counter = Counter()
    for rec in records:
        if rec.get("status") not in ("undone", "kept"):
            continue
        orig = rec.get("undo_of")
        if isinstance(orig, dict) and orig:
            c[_rec_key(orig)] += 1
        else:  # an older/plain log: the undone record repeats the original fields
            c[_rec_key(rec)] += 1
    return c


# --------------------------------------------------------------------------- plan
def _reverse_op(rec: dict) -> Op | None:
    """The op that reverses one logged op; None means "leave in place" (mkdir)."""
    op = str(rec.get("op", ""))
    src_area = rec.get("src_area", LIB)
    dst_area = rec.get("dst_area", LIB)
    if op == "mkdir":
        return None
    if op == "rmdir":
        return Op("mkdir", "", rec.get("src", ""), dst_area=src_area, role="dir")
    if op not in ("move", "rename"):
        raise ValueError(f"unknown recorded op {op!r}")
    src, dst = rec.get("dst", ""), rec.get("src", "")
    kind = "rename" if (src_area == dst_area
                        and P.key(P.parent(src)) == P.key(P.parent(dst))) else "move"
    role = str(rec.get("role", "media"))
    size = rec.get("size")
    return Op(kind, src, dst, src_area=dst_area, dst_area=src_area, role=role,
              size=int(size) if size not in (None, 0) else None)


def _entry_from_record(index: int, rec: dict) -> UndoEntry:
    return UndoEntry(index=index, op=str(rec.get("op", "")), src=rec.get("src", ""),
                     dst=rec.get("dst", ""),
                     src_area=rec.get("src_area", LIB),
                     dst_area=rec.get("dst_area", LIB),
                     size=int(rec.get("size") or 0), record=rec)


def _plan_entry(cfg, state: State, entry: UndoEntry) -> None:
    """Decide readiness of one entry against the simulated tree and apply it."""
    try:
        rev = _reverse_op(entry.record)
    except ValueError as exc:
        entry.status, entry.reason = "unsafe", str(exc)
        return
    if rev is None:
        entry.status = "kept"
        entry.reason = "created folder is left in place (shashin never deletes)"
        return
    entry.reverse_op = rev
    if entry.op not in ("mkdir", "rmdir") and entry.size:
        current = state.file_entry(entry.dst_area, entry.dst)
        if current is None:
            entry.status = "unsafe"
            entry.reason = f"file to restore is missing: {entry.dst_area}:{entry.dst}"
            return
        if current.size and current.size != entry.size:
            entry.status = "unsafe"
            entry.reason = (f"file changed since it was applied: size {current.size} "
                            f"!= {entry.size}")
            return
    ok, why = state.apply(rev, kind=str(entry.record.get("kind", "")))
    if not ok:
        if why.startswith("destination exists"):
            why = f"original place is occupied: {entry.src_area}:{entry.src}"
        elif why == "source missing":
            why = f"file to restore is missing: {entry.dst_area}:{entry.dst}"
        entry.status, entry.reason = "unsafe", why
        return
    entry.status, entry.reason = "ready", ""


def _undo_record(entry: UndoEntry, status: str, reason: str = "") -> dict:
    orig = entry.record
    return {
        "type": "undo",
        "time": dt.datetime.now().isoformat(timespec="seconds"),
        "run_id": orig.get("run_id"),
        "plan_sha256": orig.get("plan_sha256"),
        "status": status,
        "op": f"undo-{entry.op}",
        "src": entry.src,
        "src_area": entry.src_area,
        "dst": entry.dst,
        "dst_area": entry.dst_area,
        "role": orig.get("role", "media"),
        "size": entry.size,
        "why": orig.get("why"),
        "keeper": orig.get("keeper"),
        "reason": reason,
        "undo_of": {"op": entry.op, "src": entry.src, "src_area": entry.src_area,
                    "dst": entry.dst, "dst_area": entry.dst_area,
                    "action_id": orig.get("action_id", ""),
                    "kind": orig.get("kind", "")},
    }


def _log_undo(fh, entry: UndoEntry, status: str, reason: str = "") -> None:
    fh.write(json.dumps(_undo_record(entry, status, reason), ensure_ascii=False) + "\n")
    fh.flush()
    os.fsync(fh.fileno())


# --------------------------------------------------------------------------- entry
def undo(cfg, log_path: str | None = None, apply: bool = False,
         run: str | None = None, kinds=None) -> UndoResult:
    """Reverse the ops recorded in ``log_path`` (dry run unless ``apply``).

    ``run`` restricts the reversal to one run id; ``kinds`` (comma string or
    iterable) to one kind batch. Without either, every not-yet-undone ``ok``
    record of the log is reversed.
    """
    if log_path is None:
        log_path = os.path.join(cfg.work, "plan", DEFAULT_LOG)
    abs_log = os.path.abspath(os.path.expanduser(log_path))
    result = UndoResult(dry_run=not apply, log_path=abs_log, run_id=run)
    if _inside_roots(cfg, abs_log):
        result.error = f"refusing an apply log inside the library or quarantine: {abs_log}"
        return result
    if not os.path.isfile(abs_log):
        result.error = f"no apply log at {abs_log}"
        return result
    try:
        records = read_log(abs_log)
    except (OSError, ValueError) as exc:
        result.error = f"cannot read the apply log: {exc}"
        return result
    kinds_set = None
    if kinds is not None:
        items = kinds.split(",") if isinstance(kinds, str) else list(kinds)
        kinds_set = {str(k).strip() for k in items if str(k).strip()}
    skip = _already_undone(records)
    state = State.from_disk(cfg, with_size=True)
    for i in range(len(records) - 1, -1, -1):
        rec = records[i]
        if rec.get("status") != "ok":
            continue
        if run is not None and rec.get("run_id") != run:
            continue
        if kinds_set is not None and str(rec.get("kind", "")) not in kinds_set:
            continue
        key = _rec_key(rec)
        if skip.get(key, 0):
            skip[key] -= 1
            continue
        entry = _entry_from_record(i, rec)
        _plan_entry(cfg, state, entry)
        result.entries.append(entry)
    if apply and result.unsafe:
        result.error = (f"refusing to undo: {len(result.unsafe)} of {len(result.entries)} "
                        f"operations cannot be reversed safely; nothing was changed")
        return result
    if not apply:
        return result
    fh = None
    try:
        fh = open(abs_log, "a", encoding="utf-8")
        for entry in result.entries:
            if entry.status == "kept":
                _log_undo(fh, entry, "kept", entry.reason)
                continue
            rev = entry.reverse_op
            if rev is None:
                entry.status = "error"
                entry.reason = "no reverse op"
                result.error = f"stopped at log line {entry.index + 1}: {entry.reason}"
                _log_undo(fh, entry, "error", entry.reason)
                break
            reason = _guard(cfg, str(entry.record.get("kind", "")), rev) \
                or _preflight(cfg, rev)
            if reason:
                entry.status, entry.reason = "error", reason
                result.error = f"stopped at log line {entry.index + 1}: {reason}"
                _log_undo(fh, entry, "error", reason)
                break
            try:
                _execute_op(rev, cfg)
            except (OSError, shutil.Error) as exc:
                entry.status = "error"
                entry.reason = f"{type(exc).__name__}: {exc}"
                result.error = f"stopped at log line {entry.index + 1}: {entry.reason}"
                _log_undo(fh, entry, "error", entry.reason)
                break
            entry.status = "undone"
            result.executed += 1
            _log_undo(fh, entry, "undone")
    finally:
        if fh is not None:
            fh.close()
    return result
