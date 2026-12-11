"""In-memory library state and plan simulation.

A plan is only safe if it is valid *in order*: op N+1 sees the tree after op N.
``State`` holds that tree in memory, with NTFS semantics:

* every file and directory is keyed by ``shashin.paths.key`` (NFC + casefold), so
  ``X.JPG`` and ``x.jpg`` are one entry and a case-only rename is a rename of the
  same entry, not a conflict;
* a destination that exists is never overwritten -- the op is refused instead;
* a rename stays in one folder (and area); a directory rename moves its whole
  subtree;
* missing parent directories are created implicitly (a move is enough to create a
  folder); ``mkdir`` creates an empty one and ``rmdir`` removes a folder the plan
  emptied (refused unless it is empty in the simulated tree, mirroring os.rmdir);
* ops that touch directories belong to ``DIR_OP_KINDS`` and ``rmdir`` belongs to
  ``RMDIR_KINDS``; anything else is refused.

The state is built from the catalog (read-only, no disk access) or from a
read-only walk of the real roots for the executor's dry run. Nothing here touches
the disk: ``State.from_disk`` only lists directories and stats files.

``simulate`` applies a whole plan in order and returns the final location of every
original file, the refused ops and the final state. Refused ops are collected, not
raised, so the review can report all of them.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Iterable, Iterator, NamedTuple

from .. import paths as P
from ..paths import UnsafePath, check_rel
from .model import (DIR_OP_KINDS, LIB, QUAR, RMDIR_KINDS, Op, Plan)

AREAS = (LIB, QUAR)


def valid_rel(relpath: str) -> bool:
    """Compatibility wrapper: True when ``check_rel`` accepts the path.

    Kept for code written against the earlier helper; new code calls
    ``shashin.paths.check_rel`` directly, which also rejects NTFS-unsafe names.
    """
    try:
        check_rel(relpath, strict=False)
        return True
    except (UnsafePath, ValueError):
        return False


def wpath(path: str) -> str:
    """Long-path-safe absolute form on Windows (NTFS names may pass MAX_PATH).

    Only *absolute* paths are prefixed; the executor is the only caller.
    """
    p = os.path.abspath(path)
    if os.name == "nt" and not p.startswith("\\\\?\\"):
        return "\\\\?\\" + p
    return p


def check_op_kind(kind: str, op: Op) -> str:
    """Reasons an op is not allowed in an action of ``kind`` ('' when it is)."""
    if op.op == "rmdir" and kind and kind not in RMDIR_KINDS:
        return f"rmdir is only allowed in {sorted(RMDIR_KINDS)} (got {kind!r})"
    if kind and op.role == "dir" and op.op in ("move", "rename") \
            and kind not in DIR_OP_KINDS:
        return (f"a directory op is not allowed in {kind!r}; "
                f"allowed kinds: {sorted(DIR_OP_KINDS)}")
    return ""


@dataclass
class Entry:
    """One file or directory as it currently exists in the simulated tree."""

    area: str
    rel: str
    is_dir: bool = False
    kind: str = "other"
    size: int = 0
    origin: str | None = None        # where this file/dir started (for conservation)
    origin_area: str | None = None
    tmp: bool = False                # currently carries a temporary name

    @property
    def folder(self) -> str:
        return P.parent(self.rel)

    @property
    def name(self) -> str:
        return P.name(self.rel)

    @property
    def key(self) -> tuple[str, str]:
        return (self.area, P.key(self.rel))


class State:
    """The tree of both areas, keyed the way NTFS collides names."""

    def __init__(self) -> None:
        self.entries: dict[tuple[str, str], Entry] = {}
        self.collisions: list[dict] = []   # two different names with one NTFS key
        self.unreadable: list[str] = []    # paths a disk walk could not list / store
        self.removed_dirs: list[str] = []  # folders an rmdir op removed
        self._by_folder: dict[str, dict[str, list[Entry]]] | None = None

    # ------------------------------------------------------------------ build
    @classmethod
    def from_catalog(cls, cat, quarantine: Iterable[str] | None = None,
                     kind_of=None) -> "State":
        """Build the library side from a catalog; the quarantine side is empty
        unless a listing of its relative paths is supplied."""
        st = cls()
        kind_of = kind_of or (lambda r: "other")
        try:
            folders = cat.folders()
        except Exception:  # a duck-typed catalog; fall back to file parents
            folders = []
        for d in folders:
            st.add_dir(LIB, d, origin=d)
        for f in cat:
            st.add_file(LIB, f.rel, size=getattr(f, "size", 0),
                        kind=getattr(f, "kind", "other") or kind_of(f.rel),
                        origin=f.rel)
        for r in quarantine or ():
            r = P.rel(r)
            if not valid_rel(r):
                st.unreadable.append(f"quar:{r}")
                continue
            st.add_file(QUAR, r, kind=kind_of(r), origin=r, origin_area=QUAR)
        return st

    @classmethod
    def from_disk(cls, cfg, kind_of=None, with_size: bool = False) -> "State":
        """Read-only snapshot of both configured roots (names only by default).

        Used by the executor: a dry run must see the tree exactly as apply will.
        A per-file ``stat`` is skipped unless ``with_size`` is set, because it
        dominates the walk on a large library; the executor asks for sizes when it
        compares ``Op.size``. Missing roots are simply absent; a name that is not
        NFC on disk is recorded in ``unreadable`` and left out of the state, so a
        plan that spells it NFC is refused instead of missing on disk later. An
        unreadable directory is recorded rather than aborting the whole walk.
        """
        st = cls()
        kind_of = kind_of or getattr(cfg, "kind_of", None) or (lambda r: "other")
        roots: list[tuple[str, str]] = []
        if getattr(cfg, "library", ""):
            roots.append((LIB, cfg.lib.native))
        if getattr(cfg, "quarantine", ""):
            roots.append((QUAR, cfg.quar.native))
        for area, base in roots:
            if not os.path.isdir(wpath(base)):
                continue
            st._walk(area, "", wpath(base), kind_of, with_size)
        return st

    def _walk(self, area: str, rel: str, absdir: str, kind_of, with_size: bool) -> None:
        try:
            it = os.scandir(absdir)
        except OSError:
            self.unreadable.append(f"{area}:{rel}")
            return
        with it:
            for de in it:
                name = de.name
                if P.nfc(name) != name:
                    self.unreadable.append(f"{area}:{P.join(rel, name)} (not NFC)")
                    continue
                try:
                    is_dir = de.is_dir(follow_symlinks=False)
                except OSError:
                    continue
                child = P.join(rel, name)
                if not valid_rel(child):
                    self.unreadable.append(f"{area}:{child}")
                    continue
                if is_dir:
                    self.add_dir(area, child, origin=child, ensure=False)
                    self._walk(area, child, wpath(os.path.join(absdir, name)),
                               kind_of, with_size)
                else:
                    size = 0
                    if with_size:
                        try:
                            size = de.stat(follow_symlinks=False).st_size
                        except OSError:
                            size = 0
                    self.add_file(area, child, size=size, kind=kind_of(child),
                                  origin=child, origin_area=area, ensure=False)

    # ------------------------------------------------------------------ mutate
    def _invalidate(self) -> None:
        self._by_folder = None

    def add_file(self, area: str, rel: str, size: int = 0, kind: str = "other",
                 origin: str | None = None, origin_area: str | None = None,
                 tmp: bool = False, ensure: bool = True) -> Entry | None:
        if not valid_rel(rel):
            self.unreadable.append(f"{area}:{rel}")
            return None
        k = (area, P.key(rel))
        old = self.entries.get(k)
        if old is not None:
            if old.is_dir or old.rel != rel:
                self.collisions.append({"area": area, "rel": rel, "other": old.rel,
                                        "kind": "dir" if old.is_dir else "file"})
                return None
            old.size, old.kind, old.tmp = size, kind, tmp
            if origin is not None:
                old.origin, old.origin_area = origin, origin_area
            return old
        if ensure and not self._ensure_parents(area, rel):
            return None
        e = Entry(area=area, rel=rel, kind=kind, size=size,
                  origin=rel if origin is None else origin,
                  origin_area=area if origin_area is None else origin_area, tmp=tmp)
        self.entries[k] = e
        self._invalidate()
        return e

    def add_dir(self, area: str, rel: str, origin: str | None = None,
                ensure: bool = True) -> Entry | None:
        rel = P.rel(rel)
        if not rel:
            return None
        if not valid_rel(rel):
            self.unreadable.append(f"{area}:{rel}")
            return None
        if ensure:
            self._ensure_parents(area, rel)
        k = (area, P.key(rel))
        old = self.entries.get(k)
        if old is not None:
            if not old.is_dir and old.rel != rel:
                self.collisions.append({"area": area, "rel": rel, "other": old.rel,
                                        "kind": "file-vs-dir"})
            elif old.is_dir and old.origin is None and origin:
                old.origin = origin     # a real folder we first created implicitly
            return old
        e = Entry(area=area, rel=rel, is_dir=True, origin=origin or rel,
                  origin_area=area)
        self.entries[k] = e
        self._invalidate()
        return e

    def _ensure_parents(self, area: str, rel: str) -> bool:
        """Create missing parent directories; False when a parent is a file."""
        for anc in P.ancestors(rel):
            k = (area, P.key(anc))
            e = self.entries.get(k)
            if e is None:
                ee = Entry(area=area, rel=anc, is_dir=True, origin=None)
                self.entries[k] = ee
                self._invalidate()
            elif not e.is_dir:
                return False
        return True

    def _drop(self, key: tuple[str, str]) -> None:
        if self.entries.pop(key, None) is not None:
            self._invalidate()

    # ------------------------------------------------------------------ query
    def get(self, area: str, rel: str) -> Entry | None:
        return self.entries.get((area, P.key(rel)))

    def file_entry(self, area: str, rel: str) -> Entry | None:
        e = self.get(area, rel)
        return e if e is not None and not e.is_dir else None

    def dir_entry(self, area: str, rel: str) -> Entry | None:
        if not P.rel(rel):
            return Entry(area=area, rel="", is_dir=True)
        e = self.get(area, rel)
        return e if e is not None and e.is_dir else None

    def exists(self, area: str, rel: str) -> bool:
        if not P.rel(rel):
            return True
        return (area, P.key(rel)) in self.entries

    def is_dir(self, area: str, rel: str) -> bool:
        return self.dir_entry(area, rel) is not None

    def is_file(self, area: str, rel: str) -> bool:
        return self.file_entry(area, rel) is not None

    def folders(self, area: str) -> list[str]:
        return sorted(e.rel for e in self.entries.values()
                      if e.area == area and e.is_dir)

    def files(self, area: str | None = None) -> Iterator[Entry]:
        for e in self.entries.values():
            if not e.is_dir and (area is None or e.area == area):
                yield e

    def entries_under(self, area: str, folder: str) -> list[Entry]:
        """Every entry strictly below ``folder`` (files and folders), same area."""
        kf = P.key(folder)
        out = [e for e in self.entries.values()
               if e.area == area and P.key(e.rel).startswith(kf + "/")] if kf else \
              [e for e in self.entries.values() if e.area == area and e.rel]
        out.sort(key=lambda e: e.rel)
        return out

    def by_folder(self, area: str | None = None) -> dict[str, list[Entry]]:
        """Folder key -> entries (files and dirs), built once and cached."""
        if self._by_folder is None:
            idx: dict[str, dict[str, list[Entry]]] = {a: {} for a in AREAS}
            for e in self.entries.values():
                idx[e.area].setdefault(P.key(P.parent(e.rel)), []).append(e)
            self._by_folder = idx
        if area is None:
            out: dict[str, list[Entry]] = {}
            for a in AREAS:
                for k, v in self._by_folder[a].items():
                    out.setdefault(k, []).extend(v)
            return out
        return self._by_folder[area]

    def files_in(self, area: str, folder: str) -> list[Entry]:
        return [e for e in self.by_folder(area).get(P.key(folder), []) if not e.is_dir]

    def final_map(self) -> dict[tuple[str, str], tuple[str, str]]:
        """(origin area, origin rel) -> (final area, final rel) for every entry."""
        out: dict[tuple[str, str], tuple[str, str]] = {}
        for e in self.entries.values():
            if e.is_dir or e.origin is None:
                continue
            key = (e.origin_area or e.area, e.origin)
            out.setdefault(key, (e.area, e.rel))
        return out

    def origin_at(self, area: str, rel: str) -> str | None:
        """Original relative path of the file that is now at ``area:rel``."""
        e = self.file_entry(area, rel)
        if e is None or (e.origin_area or e.area) != area:
            return None
        return e.origin

    # ------------------------------------------------------------------ apply
    def apply(self, op: Op, kind: str = "") -> tuple[bool, str]:
        """Apply one op to the simulated tree. ``(ok, reason)``; never raises.

        ``kind`` is the action's kind; when given, rmdir/directory rules from the
        model are enforced (they need the action, not just the op).
        """
        try:
            op.validate_shape()
        except Exception as exc:  # noqa: BLE001 - report, do not crash the review
            return False, f"bad op shape: {exc}"
        bad_kind = check_op_kind(kind, op)
        if bad_kind:
            return False, bad_kind
        if op.op == "mkdir":
            if not valid_rel(op.dst):
                return False, "bad destination path"
            return self._mkdir(P.rel(op.dst), op.dst_area)
        if op.op == "rmdir":
            return self._rmdir(P.rel(op.src), op.src_area)
        if not valid_rel(op.src):
            return False, "bad source path"
        if not valid_rel(op.dst):
            return False, "bad destination path"
        src, dst = P.rel(op.src), P.rel(op.dst)
        src_entry = self.get(op.src_area, src)
        if src_entry is None:
            return False, "source missing"
        if src_entry.is_dir:
            return self._move_dir(src_entry, dst, op.dst_area, op.op, op.tmp)
        return self._move_file(src_entry, dst, op.dst_area, op.op, op.tmp)

    # -- one file ---------------------------------------------------------
    def _move_file(self, e: Entry, dst: str, dst_area: str, kind: str,
                   tmp: bool) -> tuple[bool, str]:
        dst_key = (dst_area, P.key(dst))
        src_key = (e.area, P.key(e.rel))
        here = self.entries.get(dst_key)
        if here is not None and dst_key == src_key:
            # same entry, only the spelling of its name changes (NTFS case fold)
            e.rel = dst
            e.tmp = tmp
            self._invalidate()
            return True, ""
        if here is not None:
            return False, "destination exists ({})".format("dir" if here.is_dir else "file")
        if kind == "rename":
            if (dst_area != e.area
                    or P.key(P.parent(dst)) != P.key(P.parent(e.rel))):
                return False, "rename must stay in one folder"
        if not self._ensure_parents(dst_area, dst):
            return False, "destination parent is a file"
        self._drop(src_key)
        moved = Entry(area=dst_area, rel=dst, kind=e.kind, size=e.size,
                      origin=e.origin, origin_area=e.origin_area, tmp=tmp)
        self.entries[dst_key] = moved
        self._invalidate()
        return True, ""

    # -- a directory and every entry below it -----------------------------
    def _move_dir(self, e: Entry, dst: str, dst_area: str, kind: str,
                  tmp: bool) -> tuple[bool, str]:
        src = e.rel
        src_key = (e.area, P.key(src))
        dst_key = (dst_area, P.key(dst))
        if kind == "rename":
            if dst_area != e.area or P.key(P.parent(dst)) != P.key(P.parent(src)):
                return False, "rename must stay in one folder"
        if dst_key == src_key and dst_area == e.area:
            # case-only directory rename: rewrite the subtree's spelling
            return self._recase_dir(e, dst)
        if dst_key in self.entries:
            return False, "destination exists (dir)"
        if P.key(dst).startswith(P.key(src) + "/"):
            return False, "cannot move a directory into itself"
        src_parts = P.parts(src)
        moving: list[tuple[str, Entry]] = []
        for sub in list(self.entries.values()):
            if sub.area != e.area:
                continue
            ps = P.parts(sub.rel)
            if len(ps) > len(src_parts) and P.key("/".join(ps[:len(src_parts)])) == src_key[1]:
                moving.append((sub.rel, sub))
        # every target key must be free (or be one of the moved entries)
        targets: list[tuple[tuple[str, str], str, Entry]] = []
        moving_keys = {(e.area, P.key(r)) for r, _ in moving}
        moving_keys.add(src_key)
        for r, sub in moving:
            ps = P.parts(r)
            new_rel = P.join(dst, *ps[len(src_parts):])
            tk = (dst_area, P.key(new_rel))
            if any(t[0] == tk for t in targets):
                return False, "directory move would merge two entries"
            other = self.entries.get(tk)
            if other is not None and tk not in moving_keys:
                return False, "destination exists"
            targets.append((tk, new_rel, sub))
        if not self._ensure_parents(dst_area, dst):
            return False, "destination parent is a file"
        origin, origin_area = e.origin, e.origin_area
        for k in moving_keys:
            self._drop(k)
        self.entries[dst_key] = Entry(area=dst_area, rel=dst, is_dir=True,
                                      origin=origin, origin_area=origin_area)
        for tk, new_rel, sub in targets:
            self.entries[tk] = Entry(area=dst_area, rel=new_rel, is_dir=sub.is_dir,
                                     kind=sub.kind, size=sub.size,
                                     origin=sub.origin, origin_area=sub.origin_area,
                                     tmp=tmp if not sub.is_dir else False)
        self._invalidate()
        return True, ""

    def _recase_dir(self, e: Entry, dst: str) -> tuple[bool, str]:
        src = e.rel
        src_parts = P.parts(src)
        for k, sub in list(self.entries.items()):
            if sub.area != e.area:
                continue
            ps = P.parts(sub.rel)
            if len(ps) >= len(src_parts) and P.key("/".join(ps[:len(src_parts)])) == P.key(src):
                new_rel = P.join(dst, *ps[len(src_parts):])
                self.entries.pop(k)
                self.entries[(sub.area, P.key(new_rel))] = Entry(
                    area=sub.area, rel=new_rel, is_dir=sub.is_dir, kind=sub.kind,
                    size=sub.size, origin=sub.origin, origin_area=sub.origin_area,
                    tmp=sub.tmp)
        self._invalidate()
        return True, ""

    # -- mkdir / rmdir ----------------------------------------------------
    def _mkdir(self, dst: str, dst_area: str) -> tuple[bool, str]:
        if dst_area not in AREAS:
            return False, "bad area"
        if not dst:
            return True, ""                      # the area root always exists
        if not valid_rel(dst):
            return False, "bad destination path"
        here = self.entries.get((dst_area, P.key(dst)))
        if here is not None:
            if here.is_dir:
                return True, ""                  # mkdir -p: already there
            return False, "mkdir target exists as a file"
        if not self._ensure_parents(dst_area, dst):
            return False, "destination parent is a file"
        self.entries[(dst_area, P.key(dst))] = Entry(area=dst_area, rel=dst, is_dir=True,
                                                     origin=None)
        self._invalidate()
        return True, ""

    def _rmdir(self, rel: str, area: str) -> tuple[bool, str]:
        if area not in AREAS:
            return False, "bad area"
        if not rel:
            return False, "cannot rmdir the area root"
        e = self.entries.get((area, P.key(rel)))
        if e is None:
            return False, "rmdir target missing"
        if not e.is_dir:
            return False, "rmdir target is not a directory"
        children = self.entries_under(area, rel)
        if children:
            return False, f"rmdir of a non-empty folder ({len(children)} entries left)"
        self._drop((area, P.key(rel)))
        self.removed_dirs.append(rel)
        return True, ""

    # ------------------------------------------------------------------ misc
    def snapshot(self) -> dict[str, tuple[str, str, int]]:
        """Readable tree snapshot: area:rel -> (area, rel, size), files only."""
        return {f"{e.area}:{e.rel}": (e.area, e.rel, e.size) for e in self.files()}


# --------------------------------------------------------------------------- result
class Refusal(NamedTuple):
    """One op the simulation refused (spec: a tuple of action id, op, reason)."""

    action_id: str
    op: Op
    reason: str


@dataclass
class SimResult:
    """What the plan does to the tree, and what it could not do."""

    final: dict[str, tuple[str, str]] = field(default_factory=dict)   # lib file -> place
    final_all: dict[tuple[str, str], tuple[str, str]] = field(default_factory=dict)
    refused: list[Refusal] = field(default_factory=list)
    state: State = field(default_factory=State)
    batch_sorted: bool = True
    n_ops: int = 0
    n_actions: int = 0
    #: id(op) -> (origin area, origin rel): which original file the op moved.
    #: Lets the review compare file *identity* instead of paths (a replacement
    #: can move a better version onto the name the worse copy just left).
    provenance: dict[int, tuple[str, str]] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.batch_sorted and not self.refused

    def final_of(self, rel: str) -> tuple[str, str] | None:
        return self.final.get(P.rel(rel))

    def origin_at(self, area: str, rel: str) -> str | None:
        return self.state.origin_at(area, rel)

    def op_origin(self, op: Op) -> tuple[str, str] | None:
        """(origin area, origin rel) of the file ``op`` moved, None for a dir op."""
        return self.provenance.get(id(op))

    def removed_folders(self) -> list[str]:
        return sorted(self.state.removed_dirs)

    def summary(self) -> dict:
        quarantined = sum(1 for a, _ in self.final.values() if a == QUAR)
        moved = sum(1 for r, (a, f) in self.final.items() if not (a == LIB and f == r))
        return {
            "actions": self.n_actions,
            "ops": self.n_ops,
            "refused": len(self.refused),
            "batch_sorted": self.batch_sorted,
            "files": len(self.final),
            "files_in_library": len(self.final) - quarantined,
            "files_in_quarantine": quarantined,
            "moved_or_renamed": moved,
            "unreadable": len(self.state.unreadable),
            "collisions": len(self.state.collisions),
            "removed_folders": len(self.removed_folders()),
        }


def simulate(plan: Plan, cat=None, state: State | None = None,
             quarantine: Iterable[str] | None = None) -> SimResult:
    """Apply ``plan`` in order on an in-memory tree and report the outcome.

    Without a ``state`` the tree is built from the catalog (library side only;
    pass ``quarantine`` for a listing of the quarantine side). Refused ops are
    collected so the review can show every problem at once; a refused op does
    not stop the simulation, so later ops are judged against the tree as it is.
    """
    if state is None:
        if cat is None:
            raise ValueError("simulate needs a catalog or a state")
        state = State.from_catalog(cat, quarantine=quarantine)
    # batch order: every batch assumes the earlier batches were applied
    sorted_ok = True
    last = -1
    for a in plan.actions:
        if a.batch < last:
            sorted_ok = False
            break
        last = a.batch
    sim = SimResult(state=state, batch_sorted=sorted_ok,
                    n_actions=len(plan.actions), n_ops=sum(len(a.ops) for a in plan.actions))
    for action in plan.actions:
        for op in action.ops:
            origin = None
            if op.op not in ("mkdir", "rmdir"):
                entry = state.get(op.src_area, op.src)
                if entry is not None and not entry.is_dir:
                    origin = (entry.origin_area or entry.area, entry.origin)
            ok, reason = state.apply(op, kind=action.kind)
            if not ok:
                sim.refused.append(Refusal(action.id, op, reason))
            elif origin is not None:
                sim.provenance[id(op)] = origin
    sim.final_all = state.final_map()
    sim.final = {origin: place for (area, origin), place in sim.final_all.items()
                 if area == LIB}
    return sim
