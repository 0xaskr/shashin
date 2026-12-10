"""Undo: reverse an apply log, dry-run by default, without deleting anything.

The apply log is the only record of what happened, so undo walks it *backwards*
and reverses every successfully applied op:

* ``move`` / ``rename``  -> the file goes back from the logged destination to the
  logged source, but only when the file is still there with the logged size and
  the original place is free;
* ``mkdir`` -> the created folder is left in place (shashin never deletes) and the
  log records that decision.

Undo is conservative on purpose: if *any* op cannot be reversed safely (file
missing, original place occupied, file changed since apply) an ``--apply`` undo
refuses completely and changes nothing; a dry run lists exactly which ops are the
problem. Undo appends its own records to the same log, so a second undo does not
reverse an op twice.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import shutil
from collections import Counter
from dataclasses import dataclass, field

from .. import paths as P
from .apply import (DEFAULT_LOG_NAME, _exists, _inside_roots, _same_volume, abspath)
from .model import LIB, QUAR
from .simulate import AREAS, valid_rel, wpath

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

    @property
    def unsafe(self) -> list[UndoEntry]:
        return [e for e in self.entries if e.status in ("unsafe", "error")]

    @property
    def ok(self) -> bool:
        if self.error:
            return False
        if self.dry_run:
            return not self.unsafe
        return not self.unsafe and self.executed == sum(
            1 for e in self.entries if e.record.get("op") != "mkdir")

    def counts(self) -> dict:
        return {"to_undo": len(self.entries),
                **{s: n for s, n in sorted(Counter(e.status for e in self.entries).items())}}

    def to_text(self) -> str:
        head = "DRY-RUN (no files will change)" if self.dry_run else "UNDO"
        lines = [f"shashin undo: {head}", f"log: {self.log_path}"]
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
def _readiness(cfg, entry: UndoEntry) -> tuple[str, str]:
    """('ready' | 'unsafe' | 'kept', reason) for reversing one recorded op."""
    if entry.op == "mkdir":
        return "kept", "created folder is left in place (shashin never deletes)"
    if entry.op not in ("move", "rename"):
        return "unsafe", f"unknown recorded op {entry.op!r}"
    if not valid_rel(entry.src) or not valid_rel(entry.dst):
        return "unsafe", (f"unsafe path in the log: {entry.src_area}:{entry.src!r} -> "
                          f"{entry.dst_area}:{entry.dst!r}")
    if entry.src_area not in AREAS or entry.dst_area not in AREAS:
        return "unsafe", f"bad area in the log: {entry.src_area} -> {entry.dst_area}"
    src_abs = abspath(cfg, entry.src_area, entry.src)
    dst_abs = abspath(cfg, entry.dst_area, entry.dst)
    if not _exists(dst_abs):
        return "unsafe", f"file to restore is missing: {entry.dst_area}:{entry.dst}"
    same = (entry.src_area == entry.dst_area and P.key(entry.src) == P.key(entry.dst))
    if _exists(src_abs) and not same:
        return "unsafe", f"original place is occupied: {entry.src_area}:{entry.src}"
    if entry.size:
        try:
            now = os.path.getsize(wpath(dst_abs))
        except OSError:
            now = -1
        if now != entry.size:
            return "unsafe", (f"file changed since it was applied: size {now} != "
                              f"{entry.size}")
    return "ready", ""


def _do_undo(cfg, entry: UndoEntry) -> None:
    """Move the file from the logged destination back to its source."""
    src_abs = abspath(cfg, entry.src_area, entry.src)
    dst_abs = abspath(cfg, entry.dst_area, entry.dst)
    parent = os.path.dirname(src_abs)
    if parent:
        os.makedirs(wpath(parent), exist_ok=True)
    if _same_volume(dst_abs, src_abs):
        os.rename(wpath(dst_abs), wpath(src_abs))
    else:
        shutil.move(wpath(dst_abs), wpath(src_abs))


def _undo_record(entry: UndoEntry, status: str, reason: str = "") -> dict:
    return {
        "time": dt.datetime.now().isoformat(timespec="seconds"),
        "status": status,
        "op": f"undo-{entry.op}",
        "src": entry.src,
        "src_area": entry.src_area,
        "dst": entry.dst,
        "dst_area": entry.dst_area,
        "size": entry.size,
        "reason": reason,
        "undo_of": {"op": entry.op, "src": entry.src, "src_area": entry.src_area,
                    "dst": entry.dst, "dst_area": entry.dst_area,
                    "action_id": entry.record.get("action_id", ""),
                    "kind": entry.record.get("kind", "")},
    }


def _log_undo(fh, entry: UndoEntry, status: str, reason: str = "") -> None:
    fh.write(json.dumps(_undo_record(entry, status, reason), ensure_ascii=False) + "\n")
    fh.flush()
    os.fsync(fh.fileno())


# --------------------------------------------------------------------------- entry
def undo(cfg, log_path: str | None = None, apply: bool = False) -> UndoResult:
    """Reverse the ops recorded in ``log_path`` (dry run unless ``apply``)."""
    if log_path is None:
        log_path = os.path.join(cfg.work, "plan", DEFAULT_LOG)
    abs_log = os.path.abspath(os.path.expanduser(log_path))
    result = UndoResult(dry_run=not apply, log_path=abs_log)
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
    skip = _already_undone(records)
    for i in range(len(records) - 1, -1, -1):
        rec = records[i]
        if rec.get("status") != "ok":
            continue
        key = _rec_key(rec)
        if skip.get(key, 0):
            skip[key] -= 1
            continue
        entry = UndoEntry(index=i, op=str(rec.get("op", "")), src=rec.get("src", ""),
                          dst=rec.get("dst", ""),
                          src_area=rec.get("src_area", LIB),
                          dst_area=rec.get("dst_area", LIB),
                          size=int(rec.get("size") or 0), record=rec)
        entry.status, entry.reason = _readiness(cfg, entry)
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
            status, reason = _readiness(cfg, entry)
            if status != "ready":
                entry.status, entry.reason = status, reason
                result.error = f"stopped at log line {entry.index + 1}: {reason}"
                _log_undo(fh, entry, "error", reason)
                break
            try:
                _do_undo(cfg, entry)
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
