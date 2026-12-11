"""Plan builder: turn decisions into an ordered, conflict-free plan of ops.

Inputs are the facts the other packages produced (a :class:`~shashin.catalog.Catalog`,
the folder tiers, ``PhotoGroups``, a ``Clustering``, video duplicates, audit rows and
name fixes); the output is a :class:`~shashin.plan.model.Plan`, one ``Action`` per
kind and folder (or per target folder), in ``KINDS`` batch order.

Why this module owns the hard part
----------------------------------
A decision says *where* a file belongs; it does not say under which name, in which
order, or how to get there without overwriting anything. The library must never gain
a collision suffix (``__dup``, ``(1)``): a suffixed name hides that two files wanted
one name. So the builder computes, before emitting anything:

* the final member order of every folder it renumbers (series stay contiguous and
  folders whose order gate says "review" keep their order);
* the ``NNN_`` numbering (1..n, zero padded, old running prefix stripped);
* the name of a replaced version (it takes the stem of the copy it replaces);
* the quarantine keeper (the final relative path of the kept version).

Every move list then goes through :func:`shashin.plan.ops.order_moves`, which orders
the ops so no destination is occupied when it is used and breaks cycles with
temporary names restored inside the same action. ``X.xmp`` sidecars are attached
with :func:`shashin.plan.ops.with_sidecar`. A destination that is genuinely occupied
by a file that is not moving is never renamed around: the move is dropped, the
action becomes ``severity="confirm"`` and a review item explains it. Finally the
built plan is simulated and any op the simulation refuses is dropped as well, so
the returned plan never contains a refused op.

Optional inputs (video duplicates, audit rows, name fixes, ``order.analyze``) are
read lazily/duck-typed: the module works while those packages are still landing and
gets the real behaviour once they exist. ``order_fn`` lets a caller (or a test)
supply the order analysis directly.
"""
from __future__ import annotations

import hashlib
import os
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Callable, Iterable

from .. import paths as P
from ..tiers import C, D, RANK, U, X
from .model import KINDS, LIB, QUAR, Action, Op, Plan, ReviewItem
from .ops import (CollisionError, order_moves, quarantine_op, shared_sidecars,
                  with_sidecar)
from .review import KEEP_ORDER, SUMMARY_UNCHECKED   # single source of truth for review rules
from .simulate import State, simulate

#: a bulk renamer's running prefix in front of a stem ("0424_CoserA_SetB_1")
_PREFIX_RE = re.compile(r"^\d{2,5}[_\-\s.]+")
#: order decisions from `order.analyze` that mean the same
KEEP_ANALYZE = frozenset({"review", "gated", "ambiguous"})
_RESERVED = ({"CON", "PRN", "AUX", "NUL"}
             | {f"COM{i}" for i in range(1, 10)}
             | {f"LPT{i}" for i in range(1, 10)})
#: one of ``plan.model.WHY`` per action kind, recorded on every quarantine op
QUAR_WHY = {
    "ad-quarantine": "ad",
    "dup-exact": "dup-exact",
    "dup-video": "dup-video",
    "version-merge": "version",
    "archive-quarantine": "archive",
    "cleanup": "cleanup",
    "name-fix": "name-dup",
}


def _rmdir_supported() -> bool:
    """True when ``plan.simulate`` can apply an ``rmdir`` op (planner M7)."""
    try:
        st = State()
        st.add_dir(LIB, "shashin-probe", origin="shashin-probe")
        ok, _reason = st.apply(Op("rmdir", "shashin-probe", "shashin-probe", role="dir"))
        return bool(ok)
    except Exception:  # noqa: BLE001
        return False


#: cleanup may remove folders the plan emptied, once simulate/apply support ``rmdir``.
#: ``SHASHIN_PLAN_RMDIR=1`` lets a developer force it on; it defaults off until then.
RMDIR_ENABLED = (os.environ.get("SHASHIN_PLAN_RMDIR", "").strip().lower()
                 in ("1", "true", "yes", "on")) or _rmdir_supported()


def empty_folder_rmdirs(empty_folders: Iterable[str], emptying_units: Iterable[str],
                        created: Iterable[str] = (), dir_op_sources: Iterable[str] = (),
                        is_excluded: Callable[[str], bool] | None = None,
                        dir_op_dests: Iterable[str] = ()) -> list[Op]:
    """``rmdir`` ops for the shells an absorb/relocate unit leaves behind.

    ``empty_folders`` are the folders that hold no file at all in the simulated
    final tree (parents that became empty are included by the caller). A folder is
    removed only when it is inside an emptying unit or is an ancestor of one, it is
    not a folder the plan created, it is not the source (or destination) of a
    directory op, and it is not excluded. Deepest first, so ``os.rmdir`` succeeds
    bottom-up.
    """
    def excluded(rel: str) -> bool:
        try:
            return bool(is_excluded and is_excluded(rel))
        except Exception:  # noqa: BLE001
            return True

    units = [P.rel(u) for u in emptying_units if u]
    created_keys = {P.key(c) for c in created if c}
    dir_keys = {P.key(d) for d in dir_op_sources if d}
    dest_keys = {P.key(d) for d in dir_op_dests if d}
    bad_dirs = ({P.rel(c) for c in created if c}
                | {P.rel(d) for d in dir_op_sources if d}
                | {P.rel(d) for d in dir_op_dests if d})
    out: list[Op] = []
    dropped: set[str] = set()
    cands = []
    for folder in sorted({P.rel(f) for f in empty_folders if f},
                         key=lambda f: (-len(P.parts(f)), f)):
        if not folder or P.key(folder) in created_keys or P.key(folder) in dir_keys \
                or P.key(folder) in dest_keys:
            continue
        if excluded(folder):
            continue
        if not any(P.key(folder) == P.key(u) or P.is_under(folder, u) or P.is_under(u, folder)
                   for u in units):
            continue
        cands.append(folder)
    # an empty sub-folder of a candidate is removable too, even when no unit names it
    # (e.g. a "4.VIDEO" folder emptied by the video dedup above an absorbed folder)
    changed = True
    while changed:
        changed = False
        cand_keys = {P.key(c) for c in cands}
        for folder in sorted({P.rel(f) for f in empty_folders if f},
                             key=lambda f: (-len(P.parts(f)), f)):
            if P.key(folder) in cand_keys or not folder:
                continue
            if P.key(folder) in created_keys or P.key(folder) in dir_keys \
                    or P.key(folder) in dest_keys or excluded(folder):
                continue
            if any(P.is_under(folder, c) and P.key(folder) != P.key(c) for c in cands):
                cands.append(folder)
                changed = True
    cands.sort(key=lambda f: (-len(P.parts(f)), f))
    for folder in cands:                     # deepest first
        # a parent can only go when every child directory goes too: a created or
        # directory-op (name-fix/relocate) child stays until a later batch
        blocked = any(P.key(b) != P.key(folder) and P.is_under(b, folder) for b in bad_dirs)
        blocked = blocked or any(P.is_under(c, folder) and P.key(c) != P.key(folder)
                                 for c in dropped)
        if blocked:
            dropped.add(P.key(folder))
            continue
        out.append(Op("rmdir", folder, folder, role="dir"))
    return out


# --------------------------------------------------------------------------- small types
@dataclass
class _Move:
    """One media move wanted by a decision (sidecars are added when emitting)."""

    src: str
    dst: str
    src_area: str = LIB
    dst_area: str = LIB
    role: str = "media"
    keeper_src: str | None = None       # source rel of the kept version (resolved later)
    no_sidecar: bool = False            # the sidecar is handled by an explicit move
    qwhy: str = ""                      # quarantine reason override (one of model.WHY)


@dataclass
class _Intent:
    """A group of moves that becomes one ``Action``."""

    kind: str
    folder: str
    reason: str
    severity: str = "auto"
    data: dict = field(default_factory=dict)
    moves: list[_Move] = field(default_factory=list)

    @property
    def batch(self) -> int:
        return KINDS[self.kind]


@dataclass
class _Member:
    """One file that stays in a renumbered folder, with the name it orders under."""

    src: str
    order_name: str
    in_target: bool = True
    why: str = ""
    anchor: str = ""        # rel that fixes the member's place in the target order
                            # (the replaced copy, for a replacement)


@dataclass
class _TargetPlan:
    """The renumbering plan of one final set folder."""

    folder: str                       # folder path as used by the move ops (pre relocate/name-fix)
    final_folder: str                 # folder path after later folder renames
    sets: list = field(default_factory=list)
    members: list[_Member] = field(default_factory=list)
    decision: str = "renumber"        # renumber | keep
    analyze: str = ""                 # order.analyze decision, when it ran
    order_names: list[str] = field(default_factory=list)
    blocks: list[list[_Member]] = field(default_factory=list)
    videos: list[str] = field(default_factory=list)   # videos following the set (names kept)
    label: str = ""
    mode: str = "user"


@dataclass
class _VidDup:
    a: str
    b: str
    kind: str = "identical"
    keeper: str = ""
    evidence: str = ""


# --------------------------------------------------------------------------- optionals
def _try_import(name: str):
    try:
        return __import__(f"shashin.{name}", fromlist=["*"])
    except Exception:  # noqa: BLE001 - a missing optional module must not break the builder
        return None


def _field(obj, *names, default=None):
    for n in names:
        if isinstance(obj, dict):
            if n in obj and obj[n] is not None:
                return obj[n]
        else:
            v = getattr(obj, n, None)
            if v is not None:
                return v
    return default


def _list_field(obj, *names) -> list:
    v = _field(obj, *names, default=None)
    if v is None:
        return []
    if isinstance(v, (list, tuple)):
        return list(v)
    return [v]


def _as_audit(audit) -> dict[str, list]:
    """Normalise the audit input to ``{"adverts", "formats", "archives"}`` lists."""
    out = {"adverts": [], "formats": [], "archives": []}
    if audit is None:
        return out
    for keys, name in ((("adverts", "ads", "advert_images"), "adverts"),
                       (("formats", "format_mismatches", "mismatches"), "formats"),
                       (("archives", "archive_audit", "audit_archives"), "archives")):
        v = _field(audit, *keys, default=None)
        if v is None:
            continue
        if callable(v) and not isinstance(v, (list, tuple)):
            try:
                v = v()
            except TypeError:
                continue
        out[name] = list(v or [])
    return out


def _as_video_dups(video_dups) -> list[_VidDup]:
    out: list[_VidDup] = []
    for v in video_dups or ():
        if isinstance(v, _VidDup):
            out.append(v)
        elif isinstance(v, dict):
            out.append(_VidDup(P.rel(str(_field(v, "a", "src_a", default=""))),
                               P.rel(str(_field(v, "b", "src_b", default=""))),
                               str(_field(v, "kind", "relation", default="identical")),
                               P.rel(str(_field(v, "keeper", "keep", default=""))),
                               str(_field(v, "evidence", "why", default=""))))
        elif isinstance(v, (tuple, list)):
            parts = list(v) + ["", "", "", ""]
            out.append(_VidDup(P.rel(str(parts[0])), P.rel(str(parts[1])),
                               str(parts[2] or "identical"), P.rel(str(parts[3] or "")),
                               str(parts[4] or "")))
        else:
            out.append(_VidDup(P.rel(str(getattr(v, "a", ""))), P.rel(str(getattr(v, "b", ""))),
                               str(getattr(v, "kind", "identical")),
                               P.rel(str(getattr(v, "keeper", ""))),
                               str(getattr(v, "evidence", ""))))
    return [v for v in out if v.a and v.b]


def _parse_date(text: str) -> date | None:
    text = (text or "").strip()
    if len(text) < 10:
        return None
    s = text[:10].replace(":", "-").replace("/", "-")
    try:
        return datetime.strptime(s, "%Y-%m-%d").date()
    except ValueError:
        return None


def _natural_key(name: str):
    return [int(t) if t.isdigit() else t.casefold() for t in re.split(r"(\d+)", name)]


def _strip_prefix(stem: str) -> str:
    """Strip an old running prefix ("0424_") from a stem; keep the stem when empty."""
    s = _PREFIX_RE.sub("", stem)
    return s if s else stem


def _number_names(names: list[str], digits_min: int,
                  strip_prefix: bool = True) -> list[str]:
    """``[n1, n2, ...]`` -> ``["001_n1", "002_n2", ...]``.

    A running prefix is stripped only when the folder really has one (the caller
    decides from ``order.split_prefix``); a four-digit year is never stripped (O2).
    """
    n = len(names)
    digits = max(int(digits_min), len(str(n)))
    out = []
    for i, name in enumerate(names, 1):
        stem, ext = P.stem(name), P.suffix(name)
        if strip_prefix:
            m = _PREFIX_RE.match(stem)
            if m:
                run = re.match(r"^\d+", stem)
                run = run.group(0) if run else ""
                is_year = len(run) == 4 and run.isdigit() and 1900 <= int(run) <= 2100
                if not is_year:
                    stripped = _PREFIX_RE.sub("", stem)
                    if stripped:
                        stem = stripped
        out.append(f"{i:0{digits}d}_{stem}{ext}")
    return out


def _running_prefix_detected(names: list[str]) -> bool:
    """True when most stems share a running number prefix (order.py's detection)."""
    try:
        from ..order import split_prefix
    except Exception:  # noqa: BLE001
        return False
    try:
        has, _rest, _pre = split_prefix([P.stem(n) for n in names])
    except Exception:  # noqa: BLE001
        return False
    return bool(has)


# --------------------------------------------------------------------------- builder
class _Builder:
    def __init__(self, cfg, cat, tiers, decisions, groups, clustering=None,
                 video_dups=(), audit=None, names=(), order_fn=None):
        self.cfg = cfg
        self.cat = cat
        self.tiers = tiers
        self.decisions = decisions
        self.groups = groups
        self.clustering = clustering
        self.video_dups = _as_video_dups(video_dups)
        self.audit = _as_audit(audit)
        self.names = [dict(n) if isinstance(n, dict) else n for n in (names or ())]
        self.order_fn = order_fn
        self.order_available = order_fn is not None
        self.naming = _try_import("naming")

        self.intents: list[_Intent] = []
        self._intent_by_key: dict[tuple[str, str], _Intent] = {}
        self.used: dict[str, str] = {}          # src rel -> kind that claimed it
        self.keeper_ops: list[tuple[Op, str]] = []
        self.review: list[dict] = []
        self.notes: list[str] = []

        self.departing: set[str] = set()        # files that leave their folder by decision
        self.file_after: dict[str, str] = {}    # file rel -> rel it has after earlier batches
        self.relocates: list[tuple[str, str]] = []   # folder moves, in batch order
        self.dir_fixes: list[tuple[str, str]] = []   # directory renames (batch 13)
        self.order_decisions: dict[str, str] = {}    # folder -> renumber | keep
        self.analyze_decisions: dict[str, str] = {}  # folder -> analyze verdict
        self.series: list[list[str]] = []
        self.series_by_folder: dict[str, list[list[str]]] = defaultdict(list)
        self.target_plans: list[_TargetPlan] = []
        self.target_keys: set[str] = set()
        self.locations: dict[str, str] = {}      # extra created folder key -> rel
        self._sidecar_problems: list[dict] = []
        self._sidecars_taken: set[str] = set()
        self.video_twins: list[dict] = []
        self.planned_videos: dict[str, str] = {}    # key(dst) -> source rel of the arrival
        self.video_groups: dict[str, str] = {}      # video rel -> dups.csv component root
        self.order_mod = None
        self._review_seen: set[tuple] = set()

    # ------------------------------------------------------------------ review
    def _flag(self, category: str, where: str, detail: str, advice: str = "", data=None):
        key = (category, P.rel(where) if where else "", detail)
        if key in self._review_seen:
            return
        self._review_seen.add(key)
        item = {"category": category, "where": where, "detail": detail, "advice": advice}
        if data:
            item["data"] = data
        self.review.append(item)

    # ------------------------------------------------------------------ helpers
    def _tier(self, folder: str) -> str:
        try:
            return self.tiers.of(folder)
        except Exception:  # noqa: BLE001
            return U

    def _excluded(self, rel: str) -> bool:
        try:
            return any(P.is_under(rel, e) for e in self.cfg.exclude)
        except Exception:  # noqa: BLE001
            return False

    def _safe_name(self, name: str) -> str:
        name = (name or "").strip()
        if self.naming is not None and hasattr(self.naming, "safe_name"):
            for args in ((name, self.cfg), (name,)):
                try:
                    got = self.naming.safe_name(*args)
                except TypeError:
                    continue
                except Exception:  # noqa: BLE001
                    break
                if got:
                    return got
        illegal = getattr(getattr(self.cfg, "naming", None), "illegal",
                          r'[<>:"/\\|?*\x00-\x1f]')
        out = re.sub(illegal, "_", name)
        out = re.sub(r"\s+", " ", out).strip(" .")
        if not out:
            return "unnamed"
        if out.split(".")[0].upper() in _RESERVED:
            out = "_" + out
        return out

    def _ascii_folder(self, label: str) -> str:
        label = (label or "").strip()
        if self.naming is not None and hasattr(self.naming, "ascii_folder_name"):
            try:
                got = self.naming.ascii_folder_name(label)
                if got and all(ord(ch) < 128 for ch in got):
                    return self._safe_name(got)
            except Exception:  # noqa: BLE001
                pass
        s = unicodedata.normalize("NFKD", label)
        s = s.encode("ascii", "ignore").decode()
        s = re.sub(r"[^A-Za-z0-9 ._\-]+", " ", s)
        s = re.sub(r"\s+", " ", s).strip(" ._-")
        if not s:
            digest = hashlib.blake2b(label.encode("utf-8", "replace"), digest_size=3).hexdigest()
            s = "set-" + digest
        return self._safe_name(s[:70])

    def _too_long(self, rel: str) -> bool:
        try:
            base = len(self.cfg.lib.native) + 1
        except Exception:  # noqa: BLE001
            return False
        limit = int(getattr(getattr(self.cfg, "naming", None), "max_path", 240))
        return base + len(P.rel(rel)) > limit

    def _fit_member_name(self, folder: str, new: str) -> str:
        """Shorten a long stem so the numbered name still fits the path limit."""
        if not self._too_long(P.join(folder, new)):
            return new
        try:
            base = len(self.cfg.lib.native) + 1
        except Exception:  # noqa: BLE001
            return ""
        limit = int(getattr(getattr(self.cfg, "naming", None), "max_path", 240))
        ext = P.suffix(new)
        room = limit - base - len(P.rel(P.join(folder, ""))) - 1 - len(ext)
        if room < 8:
            return ""
        return P.stem(new)[:room] + ext

    def _leaving_set(self) -> set[str]:
        out: set[str] = set()
        for it in self.intents:
            for mv in it.moves:
                if mv.dst_area != LIB or P.key(P.parent(mv.dst)) != P.key(P.parent(mv.src)):
                    out.add(P.rel(mv.src))
        return out

    def _staying(self, rel: str) -> bool:
        """True when no earlier-batch move takes this file out of its folder."""
        rel = P.rel(rel)
        if rel in self.departing:
            return False
        if not hasattr(self, "_leaving"):
            self._leaving = self._leaving_set()
        return rel not in self._leaving

    def _meta_of(self, name: str, rel: str) -> dict:
        f = self.cat.get(rel)
        if f is None:
            return {"ext": P.suffix(name)}
        return {"w": f.width, "h": f.height, "model": f.camera,
                "dt": f.taken, "ext": P.suffix(rel)}

    def _fold(self, rel: str, renames: Iterable[tuple[str, str]]) -> str:
        for old, new in renames:
            if P.is_under(rel, old):
                rest = P.rel(rel)[len(P.rel(old)):].lstrip("/")
                rel = P.join(new, rest)
        return P.rel(rel)

    def _batch13_path(self, rel: str) -> str:
        """Where a file/dir is at batch 13, given the earlier folder moves."""
        return self._fold(rel, self.relocates)

    def _claim(self, src: str, kind: str) -> bool:
        src = P.rel(src)
        if src in self.used:
            return False
        self.used[src] = kind
        # the sidecar follows its media later; claim it too so a later batch (a
        # cleanup of the same folder) does not plan a second, colliding op for it
        try:
            sc = self.cat.sidecar_of(src)
        except Exception:  # noqa: BLE001 - duck-typed catalogs in tests
            sc = None
        if sc is not None:
            self.used.setdefault(P.rel(sc.rel), kind)
        return True

    def _intent(self, kind: str, folder: str, reason: str, severity: str = "auto") -> _Intent:
        key = (kind, P.rel(folder).casefold())
        it = self._intent_by_key.get(key)
        if it is None:
            it = _Intent(kind=kind, folder=P.rel(folder), reason=reason, severity=severity)
            self._intent_by_key[key] = it
            self.intents.append(it)
        elif severity == "confirm":
            it.severity = "confirm"
        return it

    def _add(self, kind: str, folder: str, move: _Move, reason: str,
             severity: str = "auto") -> bool:
        """Add one move if its source has not been claimed by an earlier kind."""
        if not self._claim(move.src, kind):
            return False
        self._intent(kind, folder, reason, severity).moves.append(move)
        if move.src_area == LIB and move.dst_area == LIB and move.role != "dir":
            self.file_after[move.src] = move.dst
        return True

    def _same_folder(self, a: str, b: str) -> bool:
        return P.key(P.parent(a)) == P.key(P.parent(b))

    def _quarantine(self, rel: str, keeper_src: str | None,
                    no_sidecar: bool = False) -> _Move:
        return _Move(src=P.rel(rel), dst=P.rel(rel), src_area=LIB, dst_area=QUAR,
                     role="media", keeper_src=keeper_src, no_sidecar=no_sidecar)

    # ------------------------------------------------------------------ order
    def _run_analyze(self, names: list[str], meta: dict[str, dict]):
        if self.order_fn is None:
            return None
        try:
            return self.order_fn(list(names), dict(meta))
        except Exception as exc:  # noqa: BLE001 - order analysis is advisory here
            self.notes.append(f"order analysis failed: {type(exc).__name__}: {exc}")
            self.order_fn = None
            return None

    @staticmethod
    def _result(res, name: str, default=None):
        if res is None:
            return default
        if isinstance(res, dict):
            return res.get(name, default)
        return getattr(res, name, default)

    def _all_real_times(self, members: list[_Member]) -> bool:
        """Every member has a capture time that looks like a real shoot (not a batch write)."""
        times = []
        for m in members:
            f = self.cat.get(m.src)
            t = (f.taken if f is not None else "") or ""
            if len(t) < 19:
                return False
            times.append(t[:19])
        if not times:
            return False
        if len(set(times)) < 0.8 * len(times):
            return False
        try:
            ts = [datetime.strptime(t, "%Y-%m-%d %H:%M:%S") for t in times]
        except ValueError:
            return False
        span = (max(ts) - min(ts)).total_seconds()
        return span >= max(60.0, 2.0 * len(ts)) or len(ts) < 3

    def _folder_has_prefix(self, names: list[str]) -> bool:
        """O2: strip a running prefix only when the folder really has one."""
        return _running_prefix_detected(names)

    def _series_blocks(self, names: list[str], meta: dict, order: list[str]) -> list[list[str]]:
        """Series blocks of a folder, from the same rules ``order.analyze`` uses.

        The blocks are computed on the *final member names* before any ordering, so
        the review can check that the plan really keeps them contiguous (O1). Anything
        the parser cannot place becomes a one-file block.
        """
        om = self.order_mod
        if om is None:
            return [[n] for n in order]
        try:
            browse = sorted(names, key=om.natural_key)
            stems = [os.path.splitext(n)[0] for n in browse]
            has_prefix, rests, _ = om.split_prefix(stems)
            min_series = int(getattr(getattr(self.cfg, "order", None), "min_series", 3))
            fam_of: dict[str, str] = {}
            idx_of: dict[str, int] = {}
            for n, r in zip(browse, rests):
                fam, idx = om.parse(r)
                if idx is not None:
                    fam_of[n], idx_of[n] = fam, idx
            fams: dict[str, list[str]] = defaultdict(list)
            for n in browse:
                if n in idx_of:
                    fams[fam_of[n]].append(n)
            loose = [n for n in browse if n not in idx_of]
            for f in [f for f, v in fams.items() if len(v) < min_series]:
                loose.extend(fams.pop(f))
            series: list[list[str]] = []
            for fam, members in fams.items():
                idxs = [idx_of[n] for n in members]
                if len(set(idxs)) == len(idxs):
                    series.append(members)
                    continue
                byc: dict[tuple, list[str]] = defaultdict(list)
                for n in members:
                    byc[om.camera_class(meta.get(n, {}))].append(n)
                if len(byc) >= 2 and all(len({idx_of[n] for n in v}) == len(v)
                                        for v in byc.values()):
                    series.extend(byc.values())
                    continue
                if has_prefix:
                    runs, cur, seen = [], [], set()
                    for n in members:
                        if idx_of[n] in seen:
                            runs.append(cur)
                            cur, seen = [], set()
                        cur.append(n)
                        seen.add(idx_of[n])
                    runs.append(cur)
                    big = [r for r in runs if len(r) >= min_series]
                    if len(big) >= 2 and sum(len(r) for r in big) >= 0.9 * len(members):
                        series.extend(big)
                        for r in runs:
                            if len(r) < min_series:
                                loose.extend(r)
                        continue
                series.append(members)               # ambiguous: keep as one block
            blocks = [[n for n in b if n in names] for b in series]
            blocks = [b for b in blocks if b]
            loose = [n for n in loose if n in names]
            # blocks keep their browse order; loose files become one-file blocks at
            # their browse position
            pos = {n: i for i, n in enumerate(browse)}
            out: list[list[str]] = [[n] for n in loose] + blocks
            out.sort(key=lambda b: min(pos.get(n, 1 << 30) for n in b))
            return out
        except Exception:  # noqa: BLE001
            return [[n] for n in order]

    def _order_members(self, members: list[_Member],
                       folder: str) -> tuple[list[_Member], str, str, list[list[_Member]]]:
        """(ordered members, decision, analyze verdict, series blocks).

        Base order keeps the target's own order (catalog order) first and appends the
        brought files as one block per source folder. ``analyze`` supplies the verdict
        and, for a mechanical ``fix``, the corrected order. Real capture times sort
        *inside* a series block only: the blocks keep their browse order, so a series
        is never interleaved (owner rule, O1). ``review``/``gated`` folders keep their
        current order.
        """
        def blocks_of(ms: list[_Member]) -> list[list[_Member]]:
            target = [m for m in ms if m.in_target]
            # the review keeps a "keep" folder in browse (natural-name) order, ties by
            # the catalog order (which is the name itself in one folder)
            target.sort(key=lambda m: (_natural_key(m.order_name), m.order_name))
            by_src: dict[str, list[_Member]] = defaultdict(list)
            for m in ms:
                if not m.in_target:
                    by_src[P.parent(m.src)].append(m)
            blocks = [target] if target else []
            for src_folder in sorted(by_src):
                blocks.append(sorted(by_src[src_folder],
                                     key=lambda m: _natural_key(m.order_name)))
            return blocks

        if self.order_mod is None:
            self.order_mod = _try_import("order")
        blocks = blocks_of(members)
        base = [m for b in blocks for m in b]
        names = [m.order_name for m in base]
        res = None
        dup_names = len(set(names)) != len(names)
        if not dup_names:
            meta = {m.order_name: self._meta_of(m.order_name, m.src) for m in base}
            res = self._run_analyze(names, meta)
        else:
            self.notes.append(f"{folder}: duplicate member names; series blocks used for order")
            meta = {}
        verdict = str(self._result(res, "decision", "") or "").lower()
        order = _list_field(res, "order") if res is not None else []
        self.analyze_decisions[folder] = verdict
        if dup_names:
            # two members share a basename: the series parser cannot tell them apart,
            # so fall back to the plain target/source blocks and never duplicate a member
            if verdict in KEEP_ANALYZE:
                return base, "keep", verdict, blocks
            return base, "renumber", verdict, blocks
        by_name = {m.order_name: m for m in base}
        series_names = self._series_blocks(names, {m.order_name: self._meta_of(m.order_name, m.src)
                                                   for m in base}, order or names)
        series_members = [[by_name[n] for n in b if n in by_name] for b in series_names]
        series_members = [b for b in series_members if b]
        seen_ids: set[int] = set()
        for b in series_members:
            for m in b:
                seen_ids.add(id(m))
        for m in base:                              # defensive: never lose a member
            if id(m) not in seen_ids:
                series_members.append([m])

        if verdict in KEEP_ANALYZE:
            # the order gate says "keep this order": never re-order, only renumber
            return base, "keep", verdict, blocks
        all_times = self._all_real_times(base)
        if verdict == "fix" and order:
            pos = {n: i for i, n in enumerate(order)}
            if all(m.order_name in pos for m in base):
                ordered: list[_Member] = []
                for block in sorted(series_members,
                                    key=lambda b: min(pos.get(m.order_name, 1 << 30)
                                                      for m in b)):
                    if all_times:
                        ordered.extend(sorted(block, key=lambda m: (
                            self.cat.get(m.src).taken or "",
                            _natural_key(m.order_name))))
                    else:
                        ordered.extend(sorted(block,
                                              key=lambda m: pos.get(m.order_name, 1 << 30)))
                return ordered, "renumber", verdict, series_members
        # O1: the series blocks keep their browse order, so a series never
        # interleaves; real capture times sort only inside one block
        ordered = []
        for block in series_members:
            if all_times:
                ordered.extend(sorted(block, key=lambda m: (
                    self.cat.get(m.src).taken or "", _natural_key(m.order_name))))
            else:
                ordered.extend(sorted(block, key=lambda m: _natural_key(m.order_name)))
        return ordered, "renumber", verdict, series_members

    # ================================================================== planning
    def run(self) -> Plan:
        self._prepare()
        self._plan_adverts()
        self._plan_duplicates()
        self._plan_video_duplicates()
        self._plan_formats()
        self._plan_archives()
        self._plan_targets()
        self._plan_order_fix()
        self._plan_relocate()
        self._plan_cleanup()
        self._plan_name_fix()
        actions = self._emit()
        plan = Plan(actions=actions)
        self._finalize(plan)
        return plan

    # ------------------------------------------------------------------ prepare
    def _prepare(self) -> None:
        cat = self.cat
        decisions = self.decisions
        self.folder_by_key = {P.key(f): f for f in cat.folders()}
        self._dirs = set(cat.folders())
        # garbled folders that are byte-identical copies: quarantined, not renamed
        self.dup_folders = duplicate_folder_fixes(cat, self.names)
        self.dup_keeper_by_key = {P.key(f): k for f, k in self.dup_folders.items()}
        for d in list(decisions.sets) + list(decisions.loose):
            for r in (list(d.bring) + list(d.bring_media) + list(d.replace)
                      + list(d.redundant)):
                self.departing.add(P.rel(r))
        if self.decisions.review:
            self.review.extend(dict(r) for r in self.decisions.review)
        # a sidecar shared by two media files of one stem cannot follow both
        for prob in shared_sidecars(cat):
            self._flag("shared-sidecar", prob.get("folder", ""),
                       f"two media files share the sidecar of stem '{prob.get('stem', '')}': "
                       f"{', '.join(P.name(r) for r in prob.get('media', []))}",
                       "leave the sidecar in place and split the labels by hand",
                       {"media": prob.get("media", []), "sidecars": prob.get("sidecars", [])})
        if self.order_fn is None:
            order = _try_import("order")
            if order is not None and hasattr(order, "analyze"):
                self.order_fn = self._order_with_cfg(order.analyze)
                self.order_available = True
        if not self.order_available:
            self.notes.append("order analysis unavailable: folders keep their series-block order")

    def _order_with_cfg(self, analyze) -> Callable:
        """Bind ``cfg`` so ``order.analyze`` uses the configured order thresholds."""
        cfg = self.cfg

        def run(names, meta):
            try:
                return analyze(names, meta, cfg)
            except TypeError:
                return analyze(names, meta)
        return run

    # ------------------------------------------------------------------ 1 adverts
    def _plan_adverts(self) -> None:
        for row in self.audit["adverts"]:
            rel = P.rel(str(_field(row, "rel", "path", default="") or row)) if not isinstance(row, str) else P.rel(row)
            if not rel or rel not in self.cat or self._excluded(rel):
                continue
            self._add("ad-quarantine", P.parent(rel),
                      self._quarantine(rel, None),
                      "advert / QR image matched by cfg.ad_patterns")

    # ---------------------------------------------------- 2/4 duplicates+versions
    def _plan_duplicates(self) -> None:
        def hash_of(rel: str) -> str:
            f = self.cat.get(rel)
            return (f.hash or "") if f is not None else ""

        for d in list(self.decisions.sets) + list(self.decisions.loose):
            replaced = {P.rel(r) for r in d.replace.values()}
            for rel in sorted(P.rel(r) for r in d.redundant):
                if rel in replaced:
                    continue                       # handled together with its replacement
                keeper = P.rel(d.redundant[rel]) if d.redundant[rel] else ""
                if not keeper or keeper not in self.cat:
                    self._flag("duplicate-without-keeper", P.parent(rel),
                               f"{rel}: no kept version is known", "keep the file in place")
                    continue
                exact = bool(hash_of(rel)) and hash_of(rel) == hash_of(keeper)
                kind = "dup-exact" if exact else "version-merge"
                reason = ("byte-identical copy of " + P.name(keeper) if exact
                          else "redundant lower version; kept " + P.name(keeper))
                self._add(kind, P.parent(rel), self._quarantine(rel, keeper), reason)
                if kind == "version-merge" and self._is_uncertain(rel, keeper):
                    self._mark_uncertain(kind, P.parent(rel), rel, keeper)
            for better in sorted(P.rel(r) for r in d.replace):
                replaced_rel = P.rel(d.replace[better])
                if better not in self.cat or replaced_rel not in self.cat:
                    continue
                if not self._claim(replaced_rel, "version-merge"):
                    continue
                if not self._claim(better, "version-merge"):
                    self._flag("duplicate-better-claimed", replaced_rel,
                               f"the better version {better} is already used by another "
                               f"action", "leave the copy in place for a human")
                    continue
                # the better version takes the name (stem) of the copy it replaces
                base = self.dup_keeper_by_key.get(P.key(P.parent(replaced_rel)),
                                                  P.parent(replaced_rel))
                dst = P.join(base, P.name(replaced_rel))
                it = self._intent(
                    "version-merge", P.parent(replaced_rel),
                    f"better version replaces {P.name(replaced_rel)}; kept {P.name(better)}")
                if self._is_uncertain(better, replaced_rel):
                    self._mark_uncertain("version-merge", P.parent(replaced_rel),
                                         better, replaced_rel)
                it.moves.append(self._quarantine(replaced_rel, better))
                it.moves.append(_Move(src=better, dst=dst))
                self.file_after[better] = dst

    # ------------------------------------------------------------ 3 video dups
    def _plan_video_duplicates(self) -> None:
        dups = [v for v in self.video_dups
                if v.a in self.cat and v.b in self.cat
                and self.cat[v.a].kind == "video" and self.cat[v.b].kind == "video"]
        if not dups:
            return
        parent: dict[str, str] = {}

        def find(x: str) -> str:
            parent.setdefault(x, x)
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(a: str, b: str) -> None:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[rb] = ra

        votes: Counter = Counter()
        evidence: dict[str, set] = defaultdict(set)
        for v in dups:
            find(v.a)
            find(v.b)
            union(v.a, v.b)
            if v.keeper in (v.a, v.b):
                votes[v.keeper] += 1
            evidence[v.kind].add((v.a, v.b))
        groups: dict[str, set[str]] = defaultdict(set)
        for rel in list(parent):
            groups[find(rel)].add(rel)
        self.video_groups = {rel: root for root, members in groups.items() for rel in members}
        for root in sorted(groups):
            members = sorted(groups[root])
            if len(members) < 2:
                continue
            why = ""
            kinds = sorted({v.kind for v in dups if v.a in members or v.b in members})
            has_reencode = "reencode" in kinds
            group_votes = Counter({r: votes[r] for r in members})
            u_members = [r for r in members if self._tier(P.parent(r)) == U]
            if has_reencode:
                # V1: only a strictly better re-encode (dedup's keeper) replaces a
                # user copy; votes are the dedup witness, no path override
                keeper = max(members, key=lambda r: (group_votes[r], r))
            else:
                # V1: identical / metadata-only -> keep the user-folder copy, with
                # its .xmp; no swap into a user folder
                keeper = max(u_members, key=lambda r: (group_votes[r], r)) if u_members \
                    else max(members, key=lambda r: (group_votes[r], r))
            why = f"video duplicate ({', '.join(kinds)})"
            keeper_tier = self._tier(P.parent(keeper))
            u_copies = [r for r in members if r != keeper and self._tier(P.parent(r)) == U]
            dc_copies = [r for r in members if r != keeper
                         and self._tier(P.parent(r)) in (D, C)]
            # V1: a D/C copy replaces a U copy only when *that pair* is a strictly
            # better re-encode (dedup keeper on a reencode pair). A metadata-only or
            # identical pair with the user copy never swaps it.
            swap_hub = ""
            if keeper_tier in (D, C) and u_copies:
                hub = sorted(u_copies)[0]
                for v in dups:
                    if {v.a, v.b} != {keeper, hub}:
                        continue
                    if v.kind == "reencode" and v.keeper == keeper:
                        swap_hub = hub
                    break
            if swap_hub:
                hub = swap_hub
                if not self._claim(hub, "dup-video"):
                    continue
                if not self._claim(keeper, "dup-video"):
                    continue
                dst = self._video_dst(keeper, P.parent(hub), "dup-video",
                                      name=P.name(hub))
                it = self._intent("dup-video", P.parent(hub),
                                  f"{why}; the better re-encode takes the user-folder copy's "
                                  f"place", "confirm")
                it.moves.append(self._quarantine(hub, keeper))
                if dst:
                    it.moves.append(_Move(src=keeper, dst=dst, keeper_src=None))
                    self.file_after[keeper] = dst
                u_copies = [r for r in u_copies if r != hub]
            else:
                if keeper_tier in (D, C) and u_copies:
                    # the user copy wins: the D/C keeper is just another duplicate
                    hub = sorted(u_copies)[0]
                    for rel in [keeper] + dc_copies:
                        self._add("dup-video", P.parent(rel),
                                  self._quarantine(rel, hub),
                                  f"{why}; kept the user-folder copy {P.name(hub)}")
                    dc_copies = []
                    u_copies = [r for r in u_copies if r != hub]
                else:
                    # the keeper stays where it is; plan it only once (V3)
                    self._claim(keeper, "dup-video")
            for rel in dc_copies + [r for r in u_copies
                                    if P.key(P.parent(r)) == P.key(P.parent(keeper))]:
                self._add("dup-video", P.parent(rel), self._quarantine(rel, keeper),
                          f"{why}; kept {P.name(keeper)}")
            for rel in u_copies:
                if rel in self.used:
                    continue
                self._flag("video-in-user-folder", P.parent(rel),
                           f"{P.name(rel)} duplicates {P.name(keeper)} but sits in another "
                           f"user folder", "left in place: copies in user folders are not moved")

    # ------------------------------------------------------------- 5 format fix
    def _plan_formats(self) -> None:
        for row in self.audit["formats"]:
            rel = P.rel(str(_field(row, "rel", "path", default="") or ""))
            if not rel or rel not in self.cat:
                continue
            fix_ext = str(_field(row, "fix_ext", "fix", default="") or "").strip().lower()
            sniffed = str(_field(row, "sniffed", "detected", default="") or "")
            if not fix_ext:
                self._flag("format-unknown", rel,
                           f"container {sniffed or 'unknown'} has no known extension",
                           "inspect by hand; not renamed")
                continue
            if self._excluded(rel) or not self._claim(rel, "format-fix"):
                continue
            dst = P.join(P.parent(rel), P.stem(rel) + fix_ext)
            if P.key(dst) == P.key(rel) and dst == rel:
                continue
            if self._too_long(dst):
                self._flag("path-too-long", rel, f"renaming to {P.name(dst)} would exceed "
                                                 f"the path limit", "not renamed")
                continue
            self._intent("format-fix", P.parent(rel),
                         "extension does not match the container").moves.append(
                _Move(src=rel, dst=dst))
            self.file_after[rel] = dst

    # -------------------------------------------------------- 6 archive quarantine
    def _plan_archives(self) -> None:
        for row in self.audit["archives"]:
            rel = P.rel(str(_field(row, "rel", "path", default="") or ""))
            if not rel or rel not in self.cat or self._excluded(rel):
                continue
            status = str(_field(row, "status", "verdict", default="") or "").upper()
            note = str(_field(row, "note", "why", default="") or "")
            if status == "CONTAINED":
                self._add("archive-quarantine", P.parent(rel),
                          self._quarantine(rel, None),
                          "archive whose whole media content is byte-identical to library files")
                continue
            category = {"ENCRYPTED": "archive-encrypted", "PARTIAL": "archive-partial",
                        "ERROR": "archive-error"}.get(status, "archive-unverified")
            advice = ("no password: contents unverified, archive kept")
            if status == "PARTIAL":
                advice = "some members are not in the library; keep the archive"
            self._flag(category, rel, f"status {status or 'unknown'}"
                                      + (f": {note}" if note else ""), advice)

    # ------------------------------------------------------------ 8/9/10 targets
    def _plan_targets(self) -> None:
        # final folders for existing targets are not renamed yet: folder renames run last
        if hasattr(self, "_leaving"):
            del self._leaving
        groups: dict[str, list] = defaultdict(list)
        for sd in self.decisions.sets:
            mode = (sd.target_mode or "").lower()
            if mode == "stay" or not sd.target:
                continue
            target_pre, final_folder, label = self._target_folder(sd)
            if not target_pre:
                continue
            key = P.key(target_pre)
            groups[key].append((sd, target_pre, final_folder, label))
        for key in sorted(groups):
            rows = groups[key]
            folder_pre = rows[0][1]
            final_folder = rows[0][2]
            label = rows[0][3]
            plan = self._target_plan(rows, folder_pre, final_folder, label)
            if plan is None:
                continue
            self.target_plans.append(plan)
            self.target_keys.add(P.key(folder_pre))
            if not plan.members:
                continue
            self._emit_target(plan)
        self._set_videos()

    def _target_folder(self, sd) -> tuple[str, str, str]:
        """(folder used by move ops, final folder, label) for one set decision.

        ``decide`` already sanitised a ``new`` label into a unique ASCII folder and
        records it in ``decisions.new_folders``; the builder uses it as it is.
        """
        target = P.rel(sd.target)
        target = self.dup_keeper_by_key.get(P.key(target), target)
        label = sd.label or P.name(target)
        existing = self.folder_by_key.get(P.key(target)) or self.locations.get(P.key(target))
        if existing is not None:
            return existing, existing, label
        self.locations[P.key(target)] = target
        return target, target, label

    def _target_plan(self, rows: list, folder_pre: str, final_folder: str,
                     label: str) -> _TargetPlan | None:
        sets = [sd for sd, _f, _ff, _l in rows]
        plan = _TargetPlan(folder=folder_pre, final_folder=final_folder, sets=sets,
                           label=label, mode=(sets[0].target_mode or "").lower())
        target_key = P.key(folder_pre)
        members: list[_Member] = []
        seen: set[str] = set()

        def add_member(m: _Member) -> None:
            if m.src in seen:
                return
            seen.add(m.src)
            members.append(m)

        for sd in sets:
            replaced = {P.rel(r) for r in sd.replace.values()}
            for p in sd.photographs:
                better = [P.rel(r) for r in sd.replace
                          if _photo(self.groups, P.rel(r)) == p]
                if better:
                    b = sorted(better)[0]
                    rpl = P.rel(sd.replace[b])
                    add_member(_Member(src=b, order_name=P.name(rpl), in_target=True,
                                       anchor=rpl,
                                       why="better version replaces " + P.name(rpl)))
                    continue
                brought = sorted(P.rel(r) for r, pid in sd.bring.items() if pid == p)
                if brought:
                    cur = self.file_after.get(brought[0], brought[0])
                    add_member(_Member(src=brought[0], order_name=P.name(cur),
                                       in_target=False, why="brought into the set"))
                    continue
                if self.groups is not None:
                    copies = sorted(r for r, g in self.groups.group_of.items()
                                    if g == p and P.key(P.parent(r)) == target_key)
                else:
                    copies = []
                if not copies:
                    copies = [f.rel for f in self.cat.by_folder.get(folder_pre, [])
                              if f.kind == "image"
                              and _photo(self.groups, f.rel) == p
                              and self._staying(f.rel)]
                keep = _best(self.groups, copies)
                if keep:
                    cur = self.file_after.get(keep, keep)
                    add_member(_Member(src=keep, order_name=P.name(cur), in_target=True,
                                       why="already in the target"))
            # B1: a folder that follows its set brings leftover images and videos
            for rel, why in sorted(sd.bring_media.items()):
                rel = P.rel(rel)
                f = self.cat.get(rel)
                if f is None or rel in seen:
                    continue
                if f.kind == "image":
                    if not self._staying(rel):
                        continue
                    cur = self.file_after.get(rel, rel)
                    add_member(_Member(src=rel, order_name=P.name(cur), in_target=False,
                                       why=why))
                elif f.kind == "video":
                    plan.videos.append(rel)

        # a loose photograph may replace a copy that lives in this same folder; its
        # better version arrives before the merge, so it is renumbered here too
        for ld in self.decisions.loose:
            if not ld.target or P.key(ld.target) != target_key:
                continue
            for better, replaced in ld.replace.items():
                add_member(_Member(src=P.rel(better), order_name=P.name(P.rel(replaced)),
                                   in_target=True, anchor=P.rel(replaced),
                                   why="loose photograph replaces the copy in the target"))

        # images that stay in the target but belong to no decided set are renumbered too
        for f in self.cat.by_folder.get(folder_pre, []):
            if f.kind != "image" or not self._staying(f.rel) or f.rel in seen:
                continue
            cur = self.file_after.get(f.rel, f.rel)
            add_member(_Member(src=f.rel, order_name=P.name(cur), in_target=True,
                               why="staying in the target folder"))
        plan.members = members
        if not members and not plan.videos:
            return plan

        ordered, decision, verdict, series_blocks = self._order_members(members, folder_pre)
        plan.members = ordered
        plan.decision = decision
        plan.analyze = verdict
        n = len(ordered)
        digits = int(getattr(getattr(self.cfg, "plan", None), "prefix_digits", 3))
        strip_prefix = self._folder_has_prefix([m.order_name for m in ordered])
        new_names = _number_names([m.order_name for m in ordered], digits,
                                  strip_prefix=strip_prefix)
        for m, new in zip(ordered, new_names):
            m.why = new
        plan.order_names = new_names
        if decision == "keep":
            self.order_decisions[folder_pre] = "keep"
        else:
            self.order_decisions[folder_pre] = "renumber"
            # O1: store the series computed BEFORE ordering, so review check 9
            # compares against the real blocks instead of runs cut from the final order
            for b in series_blocks:
                if len(b) >= 2:
                    rels = [m.src for m in b]
                    self.series.append(rels)
                    self.series_by_folder[folder_pre].append(rels)
        return plan

    @staticmethod
    def _blocks(members: list[_Member]) -> list[list[_Member]]:
        """Split an ordered member list into contiguous runs by source folder."""
        blocks: list[list[_Member]] = []
        keys: list[str] = []
        for m in members:
            key = "target" if m.in_target else P.parent(m.src)
            if not blocks or keys[-1] != key:
                blocks.append([])
                keys.append(key)
            blocks[-1].append(m)
        return blocks

    def _emit_target(self, plan: _TargetPlan) -> None:
        sets = plan.sets
        kind = "set-new" if any((sd.target_mode or "") == "new" for sd in sets) else "set-merge"
        severity = "confirm" if any(sd.severity == "confirm" for sd in sets) else "auto"
        mode = plan.mode
        targets = Counter()
        for sd in sets:
            for f, n in sd.sources.items():
                targets[f] = n
        n_brought = sum(1 for m in plan.members if not m.in_target)
        reason = (f"set target {plan.final_folder}: {len(plan.members)} photographs, "
                  f"{n_brought} brought in, order {plan.decision}"
                  + (f" ({plan.analyze})" if plan.analyze else ""))
        it = self._intent(kind, plan.folder, reason, severity)
        it.data.update({"target": plan.final_folder, "mode": mode,
                        "clusters": sorted(getattr(sd, "cluster", -1) for sd in sets),
                        "photographs": len(plan.members), "brought": n_brought,
                        "order": plan.decision, "analyze": plan.analyze,
                        "label": plan.label, "sources": dict(targets)})
        for m, new in zip(plan.members, plan.order_names):
            dst = P.join(plan.folder, new)
            if self._too_long(dst):
                fitted = self._fit_member_name(plan.folder, new)
                if not fitted:
                    self._flag("path-too-long", m.src,
                               f"final name would exceed the path limit: {dst}", "not moved")
                    continue
                new = fitted
                dst = P.join(plan.folder, new)
                self._flag("path-too-long", m.src,
                           f"the numbered name was shortened to fit the path limit: {dst}",
                           "renamed with a shorter stem")
            # a replacement was already moved into the target name by batch 4
            cur = self.file_after.get(m.src, m.src)
            if cur == m.src:
                self._claim(m.src, kind)      # best effort; the move must not be skipped
            if P.rel(cur) == dst:
                continue
            it.moves.append(_Move(src=cur, dst=dst, role="media"))
            self.file_after[m.src] = dst
        # videos that follow their set keep their names; a name that is already taken
        # in the target is a genuine collision (dropped, reported, action confirm)
        for rel in sorted(plan.videos):
            rel = P.rel(rel)
            if P.key(P.parent(rel)) == P.key(plan.folder):
                continue
            if not self._claim(rel, kind):
                continue
            dst = self._video_dst(rel, plan.folder, kind)
            if not dst:
                continue                    # left in place (twin or reported collision)
            if self._too_long(dst):
                self._flag("path-too-long", rel, f"video destination too long: {dst}",
                           "left in place")
                continue
            it.moves.append(_Move(src=rel, dst=dst))
            self.file_after[rel] = dst
    def _video_label(self, rel: str) -> str:
        """A short ASCII label from the video's source folder, for a rename prefix."""
        parts = P.parts(P.parent(rel))
        leaf = parts[-1] if parts else ""
        return self._ascii_folder(leaf) if leaf else "video"

    def _video_dst(self, rel: str, folder: str, kind: str,
                   name: str | None = None) -> str:
        """Destination for a set video; ``""`` means it stays where it is.

        A name that is free (or whose occupant moves away) is kept. An occupant that
        stays -- in the catalog or already planned to arrive from another set -- is
        classified: same size or same duration (+-1 s) is a *twin* the dedup should
        probably have caught (recorded in ``video_twins``, video left in place);
        anything else is a different video, so the incoming one is renamed to
        ``<ascii source folder>_<name>`` (never ``_2``/``(1)`` suffixes).
        """
        name = name or P.name(P.rel(rel))
        dst = P.join(folder, name)
        key = f"{LIB}:{P.key(dst)}"
        occupant = None
        if key in self.planned_videos:
            occupant = self.cat.get(self.planned_videos[key])
        else:
            found = self.cat.lookup(dst)
            if found is not None and found.rel not in self.used \
                    and found.rel not in self.departing:
                occupant = found
        if occupant is None:
            self.planned_videos[key] = P.rel(rel)
            return dst
        src = self.cat.get(P.rel(rel))
        occ = self.cat.get(occupant.rel)
        if src is None or occ is None:
            self.planned_videos[key] = P.rel(rel)
            return dst
        # V2: a *twin* is decided only by membership in the dups.csv groups, never
        # by a size/duration heuristic (264 same-name pairs match heuristically, 220
        # of them are different videos)
        src_root = self.video_groups.get(P.rel(rel))
        occ_root = self.video_groups.get(P.rel(occ.rel))
        if src_root and occ_root and src_root == occ_root:
            self.video_twins.append({
                "source": P.rel(rel), "target_folder": P.join(folder),
                "occupant": occ.rel, "cause": "dups-csv",
                "source_size": src.size, "occupant_size": occ.size,
                "source_duration": round(src.duration, 3),
                "occupant_duration": round(occ.duration, 3)})
            return ""
        label = self._video_label(P.rel(rel))
        candidate = P.join(folder, f"{label}_{name}")
        if self._too_long(candidate) or self._video_taken(candidate):
            candidate = P.join(folder, self._safe_name(f"{label}_{P.stem(name)}")
                               + P.suffix(name))
        if self._too_long(candidate) or self._video_taken(candidate):
            self._flag("video-name-collision", P.rel(rel),
                       f"destination name {name!r} is taken by another video and no "
                       f"safe rename is free", "left in place; resolve by hand")
            return ""
        self._flag("video-name-collision", P.rel(rel),
                   f"destination name {name!r} is taken by a different video "
                   f"({occ.rel!r}); renamed to {P.name(candidate)!r}",
                   "the incoming video keeps its own name behind a folder label")
        self.planned_videos[f"{LIB}:{P.key(candidate)}"] = P.rel(rel)
        return candidate

    def _video_taken(self, rel: str) -> bool:
        if f"{LIB}:{P.key(rel)}" in self.planned_videos:
            return True
        return self.cat.lookup(rel) is not None

    def _is_uncertain(self, *rels: str) -> bool:
        """PhotoGroups' optional ``confirm`` flag for an uncertain version rank."""
        data = None
        for name in ("confirm", "uncertain", "rank_confirm"):
            data = getattr(self.groups, name, None) if self.groups is not None else None
            if data is not None:
                break
        if not data:
            return False
        for rel in rels:
            rel = P.rel(rel)
            keys = [rel, _photo(self.groups, rel)]
            if isinstance(data, dict):
                if any(data.get(k) for k in keys):
                    return True
            else:
                try:
                    if any(k in data for k in keys):
                        return True
                except TypeError:  # noqa: BLE001 - odd truthy flag
                    return False
        return False

    def _mark_uncertain(self, kind: str, folder: str, rel: str, keeper: str = "") -> None:
        intent = self._intent_by_key.get((kind, P.rel(folder).casefold()))
        if intent is None:
            return
        intent.severity = "confirm"
        self._flag("uncertain-version-rank", rel,
                   "the keeper ranking for this photograph is uncertain (PhotoGroups "
                   "confirm flag)", "check this version by eye before applying")

    def _set_videos(self) -> None:
        """Attribute the videos of each source folder to the set it belongs to.

        A folder feeding exactly one set gives its videos to that set. A folder feeding
        several sets (a download that mixes two sets) is resolved by capture day: the
        video goes to the set whose photos were shot closest to it. A video that cannot
        be attributed is reported and stays where it is (the folder then is not
        "absorbed", so the review does not demand it be empty).
        """
        claims: dict[str, list[_TargetPlan]] = defaultdict(list)
        for plan in self.target_plans:
            for sd in plan.sets:
                for folder in getattr(sd, "sources", {}):
                    if plan not in claims[P.key(folder)]:
                        claims[P.key(folder)].append(plan)
        if not claims:
            return
        all_source_keys = sorted(claims)
        videos = [f for f in self.cat if f.kind == "video" and not self._excluded(f.rel)]
        unattributed: Counter = Counter()
        max_gap = int(getattr(getattr(self.cfg, "cluster", None), "max_day_gap", 2))
        for v in sorted(videos, key=lambda f: f.rel):
            if v.rel in self.used:
                continue
            folder = v.folder
            owner = None
            for k in all_source_keys:
                if P.is_under(folder, k) and (owner is None or len(k) > len(owner)):
                    owner = k
            if owner is None:
                continue
            plans = claims[owner]
            if len(plans) == 1:
                target_plan = plans[0]
            else:
                target_plan = self._video_by_day(v, plans, max_gap)
                if target_plan is None:
                    unattributed[owner] += 1
                    continue
            if target_plan.folder == "":
                continue
            if self._tier(P.parent(v.rel)) == U and self._tier(target_plan.folder) in (D, C):
                self._flag("video-direction", v.rel,
                           "video would move from a user folder into a download/collection",
                           "left in place")
                continue
            if P.key(P.parent(v.rel)) == P.key(target_plan.folder):
                continue
            dst = self._video_dst(v.rel, target_plan.folder, "set-merge")
            if not dst:
                continue                    # left in place (twin or reported collision)
            if self._too_long(dst):
                self._flag("path-too-long", v.rel, f"video destination too long: {dst}",
                           "left in place")
                continue
            kind = "set-new" if target_plan.mode == "new" else "set-merge"
            if not self._claim(v.rel, kind):
                continue
            it = self._intent(kind, target_plan.folder,
                              f"set target {target_plan.final_folder}: videos move along "
                              f"with their names kept")
            it.moves.append(_Move(src=v.rel, dst=dst))
            self.file_after[v.rel] = dst
        for key, n in sorted(unattributed.items()):
            self._flag("video-needs-home", key,
                       f"{n} video(s) in a folder feeding several sets could not be "
                       f"attributed by capture day", "assign them by hand; folder stays")

    def _video_by_day(self, video, plans: list[_TargetPlan], max_gap: int):
        vday = _parse_date(video.taken)
        if vday is None:
            return None
        best = []
        for plan in plans:
            days = set()
            for sd in plan.sets:
                for rel in list(sd.bring) + list(sd.replace) + list(sd.redundant):
                    f = self.cat.get(P.rel(rel))
                    d = _parse_date(f.taken) if f is not None else None
                    if d is not None:
                        days.add(d)
                for m in plan.members:
                    f = self.cat.get(m.src)
                    d = _parse_date(f.taken) if f is not None else None
                    if d is not None:
                        days.add(d)
            if not days:
                continue
            dist = min(abs((vday - d).days) for d in days)
            best.append((dist, plan))
        if not best:
            return None
        best.sort(key=lambda t: t[0])
        if len(best) > 1 and best[0][0] == best[1][0]:
            return None
        return best[0][1] if best[0][0] <= max_gap else None

    # ------------------------------------------------------------ 7 order fixes
    def _plan_order_fix(self) -> None:
        if self.order_fn is None:
            return
        if hasattr(self, "_leaving"):
            del self._leaving
        departing_folders = {P.key(P.parent(r)) for r in self.departing}
        digits = int(getattr(getattr(self.cfg, "plan", None), "prefix_digits", 3))
        for folder in sorted(self.cat.by_folder):
            key = P.key(folder)
            if key in self.target_keys or key in departing_folders:
                continue
            if self._excluded(folder) or self._tier(folder) in (X, C):
                continue
            files = self.cat.by_folder[folder]
            images = [f for f in files if f.kind == "image" and self._staying(f.rel)]
            if len(images) < 2:
                continue
            if any(f.rel in self.departing for f in images):
                continue
            cur_of = {f.rel: self.file_after.get(f.rel, f.rel) for f in images}
            names = [P.name(cur_of[f.rel]) for f in images]
            meta = {P.name(cur_of[f.rel]): self._meta_of(P.name(cur_of[f.rel]), f.rel)
                    for f in images}
            res = self._run_analyze(names, meta)
            if res is None:
                continue
            verdict = str(self._result(res, "decision", "") or "").lower()
            self.analyze_decisions[folder] = verdict
            if verdict in ("fix",):
                order = _list_field(res, "order")
                by_name = {P.name(cur_of[f.rel]): f.rel for f in images}
                ordered = [by_name[n] for n in order if n in by_name]
                ordered += [f.rel for f in images if f.rel not in set(ordered)]
                strip_prefix = self._folder_has_prefix(names)
                new_names = _number_names([P.name(cur_of[r]) for r in ordered], digits,
                                          strip_prefix=strip_prefix)
                it = self._intent("order-fix", folder,
                                  "folder order does not follow the publisher numbering")
                for rel, new in zip(ordered, new_names):
                    cur = cur_of[rel]
                    if P.name(cur) == new:
                        continue
                    dst = P.join(folder, new)
                    if self._too_long(dst):
                        self._flag("path-too-long", rel, f"renamed path too long: {dst}",
                                   "not renamed")
                        continue
                    if not self._claim(rel, "order-fix"):
                        continue
                    it.moves.append(_Move(src=cur, dst=dst))
                    self.file_after[rel] = dst
                if it.moves:
                    self.order_decisions[folder] = "renumber"
                    # O1: the series are the ones order.analyze found, before ordering
                    for b in self._series_blocks(names, meta, order or names):
                        rels = [by_name[n] for n in b if n in by_name]
                        if len(rels) >= 2:
                            self.series.append(rels)
                            self.series_by_folder[folder].append(rels)
            elif verdict in ("review", "gated", "ambiguous"):
                self.order_decisions[folder] = "keep" if verdict != "ambiguous" else "review"

    # --------------------------------------------------------------- 11 relocate
    def _plan_relocate(self) -> None:
        for folder in sorted(self.decisions.relocate):
            folder = P.rel(folder)
            coser = P.rel(self.decisions.relocate[folder])
            if not folder or self._excluded(folder) or self._excluded(coser):
                continue
            dst = P.join(coser, P.name(folder))
            if P.key(dst) == P.key(folder):
                continue
            if self._too_long(dst):
                self._flag("path-too-long", folder, f"relocation target too long: {dst}",
                           "not moved")
                continue
            it = self._intent("relocate", folder,
                              f"top-level download folder named like a set of {coser!r}; "
                              f"moved under the coser with its name kept", "confirm")
            it.moves.append(_Move(src=folder, dst=dst, role="dir"))
            self.relocates.append((folder, dst))

    # ---------------------------------------------------------------- 12 cleanup
    def _plan_cleanup(self) -> None:
        for folder in sorted(self.decisions.folders):
            fate = self.decisions.folders[folder]
            if fate.state != "absorbed":
                continue
            if self._excluded(folder) or self._tier(folder) == X:
                continue
            files = [f for f in self.cat.by_folder.get(folder, [])]
            for f in files:
                if f.rel in self.used or f.kind in ("image", "video"):
                    continue
                if f.kind == "sidecar":
                    stem = f.stem.casefold()
                    if any(m.kind in ("image", "video") and m.stem.casefold() == stem
                           and m.rel not in self.used for m in files):
                        continue                    # sidecar of a media file that stays
                self._add("cleanup", folder, self._quarantine(f.rel, None),
                          "non-media leftover of an absorbed folder")
        # leftovers decide already collected (also contained in absorbed subfolders)
        for rel in sorted(getattr(self.decisions, "cleanup", ()) or ()):
            rel = P.rel(rel)
            f = self.cat.get(rel)
            if f is None or self._excluded(rel) or f.kind in ("image", "video"):
                continue
            if rel in self.used:
                continue
            if f.kind == "sidecar":
                stem = f.stem.casefold()
                if any(m.kind in ("image", "video") and m.stem.casefold() == stem
                       and m.rel not in self.used
                       for m in self.cat.by_folder.get(f.folder, [])):
                    continue                    # sidecar of a media file that stays
            self._add("cleanup", f.folder, self._quarantine(rel, None),
                      "non-media leftover of an absorbed folder")

    # ---------------------------------------------------------------- 13 names
    def _plan_name_fix(self) -> None:
        if hasattr(self, "_leaving"):
            del self._leaving
        file_fixes: list[tuple[str, str, dict]] = []
        folder_fixes: list[tuple[str, str, dict]] = []
        for row in self.names:
            path = P.rel(str(_field(row, "path", "rel", default="") or ""))
            if not path or self._excluded(path):
                continue
            raw_kind = str(_field(row, "kind", "type", default="") or "").lower()
            decoded = str(_field(row, "decoded", "new", "fix", default="") or "").strip()
            component = str(_field(row, "component", "name", default="") or "").strip()
            if not decoded:
                decoded = component or P.name(path)
            decoded = self._safe_name(P.name(decoded) if ("/" in decoded or "\\" in decoded)
                                      else decoded)
            if not decoded:
                continue
            if raw_kind in ("folder", "dir", "directory"):
                is_dir = True
            elif raw_kind in ("file", "media"):
                is_dir = False
            else:
                is_dir = (P.key(path) in self.folder_by_key
                          or path in self.locations.values())
            if is_dir:
                folder_fixes.append((path, decoded, row))
            elif path in self.cat:
                file_fixes.append((path, decoded, row))
        locs = {P.key(f): f for f in self.cat.folders()}
        locs.update(self.locations)
        # a garbled folder that is a byte-identical copy of a sibling is not renamed:
        # the whole folder goes to quarantine (its keeper is the sibling/its twin)
        quarantined_folders = set(self.dup_folders) - set(self.dup_folders.values())
        for folder in sorted(quarantined_folders):
            # whatever happens below, this folder is never renamed or cleaned file-wise
            folder_fixes = [f for f in folder_fixes
                            if not P.is_under(f[0], folder) and P.key(f[0]) != P.key(folder)]
            file_fixes = [f for f in file_fixes if not P.is_under(f[0], folder)]
            keeper = self.dup_folders[folder]
            if self._excluded(folder) or P.key(folder) in self.target_keys:
                self._flag("name-collision", folder,
                           "the garbled duplicate folder was chosen as a set target",
                           "merge or quarantine it by hand")
                continue
            if all(f.rel in self.used for f in self.cat.by_folder.get(folder, [])):
                continue                    # everything already left by earlier batches
            src = self._batch13_path(folder)
            keeper_file = self._first_file(keeper)
            it = self._intent("name-fix", folder,
                              "garbled folder is a byte-identical copy of "
                              f"{keeper!r}; quarantined, not renamed", "confirm")
            it.moves.append(_Move(src=src, dst=src, src_area=LIB, dst_area=QUAR,
                                  role="dir", keeper_src=keeper_file))

        # files first: a directory rename later changes only their parent
        for rel, new_name, row in sorted(file_fixes):
            if rel in self.used and rel not in self.file_after:
                self._flag("name-fix-skipped", rel,
                           "the file leaves the library in an earlier batch, so there is "
                           "no name to fix afterwards", "fix by hand after applying")
                continue
            src = self.file_after.get(rel, rel)
            if rel in self.file_after:
                m = _PREFIX_RE.match(P.name(src))
                if m:
                    new_name = m.group(0) + new_name
            new_rel = P.join(P.parent(src), new_name)
            if P.rel(new_rel) == P.rel(src):
                continue
            occupied = self.cat.lookup(new_rel)
            if occupied is not None and P.key(occupied.rel) != P.key(rel) \
                    and self._staying(occupied.rel):
                if self._identical(rel, occupied.rel, row):
                    if self._claim(rel, "name-fix"):
                        self._intent("name-fix", P.parent(src),
                                     "garbled name decodes onto a byte-identical sibling; "
                                     "the garbled copy goes to quarantine", "confirm").moves.append(
                            _Move(src=src, dst=src, src_area=LIB, dst_area=QUAR,
                                  keeper_src=occupied.rel))
                    continue
                self._flag("name-collision", src,
                           f"decoded name {new_name!r} is already used by another file",
                           "not renamed; resolve by hand")
                self._intent("name-fix", P.parent(src),
                             "garbled name collides with an existing sibling", "confirm")
                continue
            if self._too_long(new_rel):
                self._flag("path-too-long", rel, f"decoded path too long: {new_rel}",
                           "not renamed")
                continue
            if rel not in self.used:
                self._claim(rel, "name-fix")
            self._intent("name-fix", P.parent(src),
                         f"mojibake name decoded to {new_name!r}").moves.append(
                _Move(src=src, dst=new_rel))
            self.file_after[rel] = new_rel
        # directory renames last, ancestors before their children
        pending = sorted(folder_fixes, key=lambda t: (len(P.parts(t[0])), t[0]))
        for folder, new_name, row in pending:
            src = self._batch13_path(folder)
            new_folder = P.join(P.parent(src), new_name)
            if P.key(new_folder) == P.key(folder) and new_folder == src:
                continue
            occupied = locs.get(P.key(new_folder))
            if occupied is not None:
                if self._identical_folder(folder, occupied, row):
                    if self._claim(folder, "name-fix"):
                        keeper = self._first_file(occupied)
                        it = self._intent("name-fix", folder,
                                          "garbled folder is a byte-identical copy of a "
                                          "sibling; the copy goes to quarantine", "confirm")
                        it.moves.append(_Move(src=folder, dst=folder, src_area=LIB,
                                              dst_area=QUAR, role="dir",
                                              keeper_src=keeper))
                    continue
                self._flag("name-collision", folder,
                           f"decoded folder name {new_name!r} is already used",
                           "not renamed; resolve by hand")
                self._intent("name-fix", folder,
                             "garbled folder name collides with an existing sibling",
                             "confirm")
                continue
            if self._too_long(new_folder):
                self._flag("path-too-long", folder, f"decoded folder path too long: {new_folder}",
                           "not renamed")
                continue
            if self._claim(folder, "name-fix"):
                self._intent("name-fix", folder,
                             f"mojibake folder name decoded to {new_name!r}").moves.append(
                    _Move(src=src, dst=new_folder, role="dir"))
                self.dir_fixes.append((src, new_folder))
                locs[P.key(new_folder)] = new_folder

    @staticmethod
    def _decode(name: str) -> str:
        return name or ""

    def _identical(self, a: str, b: str, row=None) -> bool:
        fa, fb = self.cat.get(a), self.cat.get(b)
        if fa is None or fb is None:
            return False
        if fa.size != fb.size:
            return False
        if fa.hash and fb.hash:
            return fa.hash == fb.hash
        return bool(_field(row, "sibling_conflict", "conflict", default=False))

    def _folder_map(self, folder: str) -> dict[str, tuple]:
        out = {}
        for f in self.cat.by_folder.get(folder, []):
            out[P.name(f.rel).casefold()] = (f.kind, f.size, f.hash)
        return out

    def _identical_folder(self, a: str, b: str, row=None) -> bool:
        ma, mb = self._folder_map(a), self._folder_map(b)
        if ma.keys() != mb.keys():
            return False
        for name in ma:
            if not self._identical(P.join(a, name), P.join(b, name)):
                return bool(_field(row, "sibling_conflict", "conflict", default=False))
        return True

    def _first_file(self, folder: str) -> str:
        files = sorted(f.rel for f in self.cat.by_folder.get(folder, []))
        return files[0] if files else ""

    # ================================================================== emitting
    def _emit(self) -> list[Action]:
        self.state = State.from_catalog(self.cat)
        actions: list[Action] = []
        seq = 0
        tmp_marker = str(getattr(getattr(self.cfg, "plan", None), "tmp_marker",
                                 ".shashin-tmp"))
        sidecar_exts = tuple(getattr(getattr(self.cfg, "media", None), "sidecar_exts",
                                     (".xmp",)))
        intents = sorted(enumerate(self.intents), key=lambda t: (t[1].batch, t[0]))
        for _i, intent in intents:
            if not intent.moves:
                continue
            groups: list[list[Op]] = []
            for mv in intent.moves:
                base = self._op_for(mv, intent.kind)
                if base is None:
                    continue
                if mv.no_sidecar:
                    pair = [base]
                else:
                    pair = self._attach_sidecars(base, sidecar_exts, intent.kind)
                groups.append(pair)
            groups = self._dedupe(groups)
            dropped, problems = self._conflicts(groups)
            for cat_name, where, detail in problems:
                self._flag(cat_name, where, detail, "not moved; resolve by hand")
                intent.severity = "confirm"
            groups = [g for i, g in enumerate(groups) if i not in dropped]
            if not groups:
                continue
            flat = [op for g in groups for op in g]
            try:
                ordered = order_moves(flat, self.state, tmp_marker=tmp_marker,
                                      sidecar_exts=sidecar_exts)
            except CollisionError as exc:
                self._flag("order-conflict", intent.folder, str(exc),
                           "the whole action is left unplanned; resolve by hand")
                intent.severity = "confirm"
                continue
            applied: list[Op] = []
            for op in ordered:
                op = self._with_extra(op, intent.kind)   # order_moves rebuilds the ops
                if op.dst_area == QUAR and op.why is None:
                    op.why = QUAR_WHY.get(intent.kind, "cleanup")
                ok, reason = self.state.apply(op)
                if not ok:
                    self._flag("simulation-refused", intent.folder,
                               f"{op.op} {op.src_area}:{op.src} -> {op.dst_area}:{op.dst}: "
                               f"{reason}", "op dropped")
                    intent.severity = "confirm"
                    continue
                applied.append(op)
                if op.dst_area == QUAR and op.keeper:
                    self.keeper_ops.append((op, op.keeper))
            if not applied:
                continue
            seq += 1
            actions.append(Action(id=f"{intent.kind}-{seq:06d}", kind=intent.kind,
                                  reason=intent.reason, ops=applied,
                                  folder=intent.folder, severity=intent.severity,
                                  data={**intent.data, "dropped": len(dropped)}))

        for prob in self._sidecar_problems:
            self._flag(str(prob.get("category", "shared-sidecar")),
                       str(prob.get("where", "")), str(prob.get("detail", "")),
                       str(prob.get("advice", "")))
        return actions

    def _attach_sidecars(self, op: Op, sidecar_exts, kind: str = "") -> list[Op]:
        """The op plus its ``X.xmp``. The catalog knows the original sidecar; for a
        media file an earlier batch already moved, the simulated tree knows where the
        sidecar is now.

        A sidecar shared by several media files of one stem can only follow one of
        them: it follows the first media file the plan moves (the review only needs
        *a* media file with the same stem in the same final folder), and it is moved
        once.
        """
        pair = with_sidecar(self.cat, op, problems=self._sidecar_problems,
                            sidecar_exts=sidecar_exts)
        if len(pair) > 1:
            for i, extra in enumerate(pair[1:], 1):
                pair[i] = self._with_extra(extra, kind)
                self._sidecars_taken.add(P.key(pair[i].src))
            return pair
        if op.op == "mkdir" or op.role in ("dir", "sidecar") \
                or op.src_area != LIB:
            return pair
        target = None
        entries: list = []
        try:
            entries = self.state.by_folder(op.src_area).get(P.key(P.parent(op.src)), [])
            for e in entries:
                if e.kind == "sidecar" and \
                        P.stem(e.rel).casefold() == P.stem(op.src).casefold():
                    target = e
                    break
        except Exception:  # noqa: BLE001
            target = None
        if target is None or P.key(target.rel) in self._sidecars_taken:
            return pair
        dst_sc = P.join(P.parent(op.dst), P.stem(op.dst) + P.suffix(target.rel))
        if op.dst_area == LIB and P.rel(dst_sc) == P.rel(target.rel):
            return pair
        op_kind = "rename" if (op.dst_area == LIB
                               and P.key(P.parent(dst_sc)) == P.key(P.parent(target.rel))) \
            else "move"
        side = Op(op_kind, target.rel, dst_sc, src_area=LIB,
                  dst_area=op.dst_area, role="sidecar")
        self._sidecars_taken.add(P.key(target.rel))
        return pair + [self._with_extra(side, kind)]

    def _with_extra(self, op: Op, kind: str) -> Op:
        """Fill the model's expected size and quarantine reason on a file op."""
        f = self.cat.get(op.src) if op.src_area == LIB else None
        if f is not None and op.role != "dir":
            op.size = int(f.size or 0)
        if op.dst_area == QUAR:
            op.why = QUAR_WHY.get(kind, op.why or "cleanup")
        return op

    def _op_for(self, mv: _Move, kind: str = "") -> Op | None:
        src, dst = P.rel(mv.src), P.rel(mv.dst)
        if not src or not dst:
            return None
        if mv.role == "dir" or (src in self._dir_set()):
            op_kind = "rename" if (mv.src_area == mv.dst_area
                                   and P.key(P.parent(src)) == P.key(P.parent(dst))) else "move"
            op = Op(op_kind, src, dst, src_area=mv.src_area, dst_area=mv.dst_area,
                    role="dir", keeper=mv.keeper_src)
            if mv.dst_area == QUAR:
                op.why = mv.qwhy or QUAR_WHY.get(kind, "cleanup")
            return op
        if mv.src_area == mv.dst_area and P.key(P.parent(src)) == P.key(P.parent(dst)):
            op_kind = "rename"
        else:
            op_kind = "move"
        role = mv.role
        if role == "media":
            f = self.cat.get(src)
            if f is not None and f.kind == "sidecar":
                role = "sidecar"
        op = Op(op_kind, src, dst, src_area=mv.src_area, dst_area=mv.dst_area,
                role=role, keeper=mv.keeper_src)
        if mv.qwhy:
            op.why = mv.qwhy
        return self._with_extra(op, kind)

    def _dir_set(self) -> set[str]:
        if not hasattr(self, "_dirs"):
            self._dirs = set(self.cat.folders())
        return self._dirs

    @staticmethod
    def _dedupe(groups: list[list[Op]]) -> list[list[Op]]:
        seen: set[tuple[str, str]] = set()
        out = []
        for g in groups:
            key = (g[0].src_area, P.key(g[0].src))
            if key in seen:
                continue
            seen.add(key)
            out.append(g)
        return out

    def _conflicts(self, groups: list[list[Op]]) -> tuple[set[int], list[tuple]]:
        problems: list[tuple] = []
        flat = [(gi, op) for gi, g in enumerate(groups) for op in g]
        src_keys = {(op.src_area, P.key(op.src)) for _, op in flat}
        dst_count = Counter((op.dst_area, P.key(op.dst)) for _, op in flat)
        dropped: set[int] = set()
        for gi, g in enumerate(groups):
            for op in g:
                if op.op == "mkdir":
                    continue
                try:
                    op.validate_shape()
                except ValueError as exc:
                    problems.append(("invalid-op", op.src, str(exc)))
                    dropped.add(gi)
                    break
                if op.src_area == op.dst_area and P.key(op.src) == P.key(op.dst):
                    continue
                if self._excluded(op.src) or self._excluded(op.dst):
                    problems.append(("excluded", op.src,
                                     "the op touches an excluded folder"))
                    dropped.add(gi)
                    break
                if self._too_long(op.dst):
                    problems.append(("path-too-long", op.src,
                                     f"destination too long: {op.dst}"))
                    dropped.add(gi)
                    break
                k = (op.dst_area, P.key(op.dst))
                if dst_count[k] > 1:
                    problems.append(("collision", op.src,
                                     f"another move targets {op.dst_area}:{op.dst}"))
                    dropped.add(gi)
                    break
                if self.state.exists(op.dst_area, op.dst) and k not in src_keys:
                    problems.append(("collision", op.src,
                                     f"destination {op.dst_area}:{op.dst} is occupied by a "
                                     f"file that does not move"))
                    dropped.add(gi)
                    break
        kept: set[tuple[str, str]] = set()
        for gi, g in enumerate(groups):
            if gi in dropped:
                continue
            ks = {(op.dst_area, P.key(op.dst)) for op in g}
            if ks & kept:
                problems.append(("collision", g[0].src, "two actions target the same name"))
                dropped.add(gi)
            else:
                kept |= ks
        return dropped, problems

    # ================================================================= finalize
    def _finalize(self, plan: Plan) -> None:
        plan.sort()
        self._self_heal(plan)
        sim = simulate(plan, self.cat)
        if RMDIR_ENABLED and self._append_rmdirs(plan, sim):
            plan.sort()
            self._self_heal(plan)
            sim = simulate(plan, self.cat)
        if self._fix_straggler_names(plan, sim):
            plan.sort()
            self._self_heal(plan)
            sim = simulate(plan, self.cat)
        self._resolve_keepers(plan, sim)
        new_folders = sorted(e.rel for e in sim.state.entries.values()
                             if e.is_dir and e.area == LIB and e.origin is None)
        units = self._units(sim, new_folders)
        empty_folders = self._empty_folders(sim)
        summary = self._summary(plan, sim, units, empty_folders, new_folders)
        review = [ReviewItem(**r) for r in self._merged_review()]
        plan.review = review
        order = {}
        for folder, decision in sorted(self.order_decisions.items()):
            order[folder] = {"decision": decision,
                             "series": self.series_by_folder.get(folder, [])}
        extra_meta = {
            "clusters_split_by_coser": int(getattr(self.decisions, "split_clusters", 0) or 0),
            "affinity_gate": dict(getattr(self.decisions, "affinity_stats", {}) or {}),
            "resolve": dict(getattr(self.decisions, "resolve_stats", {}) or {}),
        }
        # the review recomputes every summary number; a new number may only live in
        # the summary once plan.review whitelists it, otherwise it goes top-level
        for key, value in extra_meta.items():
            if key in SUMMARY_UNCHECKED:
                summary[key] = value
        plan.meta = {
            "summary": summary,
            "units": units,
            "order": order,
            "series": self.series,
            "order_decision": dict(sorted(self.analyze_decisions.items())),
            "new_folders": new_folders,
            "empty_folders": empty_folders[:50],
            "notes": self.notes,
            "video_name_twins": list(self.video_twins),
            **extra_meta,
        }
        plan.meta.update(plan.counts())
        summary.update(plan.counts())
        summary["review_items"] = len(plan.review)
        summary["review_by_category"] = dict(Counter(r.category for r in plan.review))

    def _fix_straggler_names(self, plan: Plan, sim) -> bool:
        """Renumber images a renumbered folder still holds without a prefix.

        A resolve stay/retarget can leave an unplanned image in a folder the set
        merge renumbers; the review requires 1..n prefixes there, so give the
        stragglers the next free numbers (with their sidecars) in the name-fix batch.
        """
        digits = max(3, int(getattr(getattr(self.cfg, "plan", None),
                                    "prefix_digits", 3)))
        planned = {P.rel(op.src) for a in plan.actions for op in a.ops}
        ops: list[Op] = []
        for folder in sorted(f for f, d in self.order_decisions.items() if d == "renumber"):
            finals = [e for e in sim.state.files(LIB)
                      if e.kind == "image" and P.key(P.parent(e.rel)) == P.key(folder)
                      and e.area == LIB]
            if not finals:
                continue
            used = []
            for e in finals:
                m = re.match(r"^(\d{3,})_", P.name(e.rel))
                if m:
                    used.append(int(m.group(1)))
            used_set = set(used)
            nxt = 1
            while nxt in used_set:
                nxt += 1
            strays = [e for e in finals
                      if not re.match(r"^\d{3,}_", P.name(e.rel))
                      and P.rel(e.rel) not in planned]
            if not strays:
                continue
            for e in sorted(strays, key=lambda x: _natural_key(P.name(x.rel))):
                while nxt in used_set:
                    nxt += 1
                used_set.add(nxt)
                rel = P.rel(e.rel)
                stem = P.stem(P.name(rel))
                stem = re.sub(r"[_\-\s.]+\d{1,4}$", "", stem) or stem
                new = f"{nxt:0{digits}d}_{stem}{P.suffix(P.name(rel))}"
                nxt += 1
                if self._too_long(P.join(folder, new)):
                    new = self._fit_member_name(folder, new)
                    if not new:
                        continue
                ops.append(_Move(src=rel, dst=P.join(folder, new), role="media"))
                sc = self.cat.sidecar_of(rel)
                if sc is not None and sc.rel in self.cat:
                    sc_new = P.join(folder, P.stem(new) + P.suffix(sc.rel))
                    if sc.rel in sim.state.entries and not self._too_long(sc_new):
                        ops.append(_Move(src=P.rel(sc.rel), dst=sc_new, role="sidecar"))
        if not ops:
            return False
        plan.actions.append(Action(id="name-fix-999999", kind="name-fix",
                                   reason="renumber images a stay/retarget left behind",
                                   ops=ops, folder="", severity="auto",
                                   data={"strays": len([o for o in ops if o.role == "media"])}))
        return True

    def _append_rmdirs(self, plan: Plan, sim) -> bool:
        """Append cleanup ``rmdir`` ops for the empty shells (planner M7)."""
        created = {e.rel for e in sim.state.entries.values()
                   if e.is_dir and e.area == LIB and e.origin is None}
        units = self._units(sim, [])
        emptying = [u["folder"] for u in units
                    if u["mode"] in ("absorb", "relocate")]
        if not emptying:
            return False
        dir_srcs = {op.src for action in plan.actions for op in action.ops
                    if op.role == "dir" and op.op != "rmdir"}
        dir_dsts = {op.dst for action in plan.actions for op in action.ops
                    if op.role == "dir" and op.op != "rmdir"}
        ops = empty_folder_rmdirs(self._empty_folders(sim, origins=True), emptying,
                                  created=created, dir_op_sources=dir_srcs,
                                  is_excluded=self._excluded,
                                  dir_op_dests=dir_dsts)
        if not ops:
            return False
        plan.actions.append(Action(id="cleanup-rmdir-000001", kind="cleanup",
                                   reason="remove the empty folders the plan emptied",
                                   ops=list(ops), folder="", severity="auto",
                                   data={"rmdir": len(ops)}))
        return True

    def _self_heal(self, plan: Plan) -> None:
        """Simulate; drop any op the simulation refuses (never ship a refused op)."""
        for _round in range(6):
            sim = simulate(plan, self.cat)
            if not sim.refused:
                break
            by_id = {a.id: a for a in plan.actions}
            for r in sim.refused:
                action = by_id.get(r.action_id)
                if action is None:
                    continue
                action.ops = [op for op in action.ops if op is not r.op]
                self._flag("simulation-refused", action.folder,
                           f"{r.op.op} {r.op.src_area}:{r.op.src} -> "
                           f"{r.op.dst_area}:{r.op.dst}: {r.reason}", "op dropped")
                if action.kind in ("set-merge", "set-new", "order-fix", "name-fix"):
                    action.severity = "confirm"
            plan.actions = [a for a in plan.actions if a.ops]

    def _resolve_keepers(self, plan: Plan, sim) -> None:
        for op, keeper_src in self.keeper_ops:
            place = sim.final_of(keeper_src) if keeper_src else None
            if place is not None and place[0] == LIB:
                op.keeper = P.rel(place[1])
            else:
                op.keeper = None
                self._flag("keeper-lost", keeper_src or "",
                           "the kept version is no longer in the library after the plan",
                           "inspect this duplicate by hand")

    # ------------------------------------------------------------------ metadata
    def _merged_review(self) -> list[dict]:
        out: list[dict] = []
        seen: set[tuple] = set()
        for item in self.review:
            key = (item.get("category"), item.get("where"), item.get("detail"))
            if key in seen:
                continue
            seen.add(key)
            out.append(item)
        return out

    def _units(self, sim, new_folders: list[str] | None = None) -> list[dict]:
        """The model's unit table: ``[{folder, mode, target}]`` (mode in UNIT_MODES)."""
        media_folders = [e.folder for e in sim.state.files(LIB) if e.kind in ("image", "video")]
        units: list[dict] = []

        def main_target(targets: dict) -> str:
            real = {t: n for t, n in (targets or {}).items() if t != "(quarantine)"}
            return max(real, key=lambda t: (real[t], t)) if real else ""

        for folder in sorted(self.decisions.folders):
            fate = self.decisions.folders[folder]
            if self._tier(folder) == X:
                continue
            leftover = any(P.is_under(m, folder) for m in media_folders)
            if fate.state == "target":
                mode = "target"
            elif fate.state == "absorbed":
                mode = "relocate" if folder in self.decisions.relocate else "absorb"
            elif fate.state == "partial":
                mode = "partial"
            else:
                mode = "untouched"
            if leftover and mode in ("absorb", "relocate"):
                mode = "partial"
                self._flag("unit-not-empty", folder,
                           "a source unit still holds media, so it is not marked absorbed",
                           "the plan leaves those files in place")
            target = main_target(fate.targets)
            if mode == "relocate":
                coser = self.decisions.relocate.get(folder, "")
                target = P.join(coser, P.name(folder)) if coser else target
            units.append({"folder": folder, "mode": mode, "target": target})
        for folder in sorted(self.decisions.relocate):
            if any(u["folder"] == folder for u in units):
                continue
            leftover = any(P.is_under(m, folder) for m in media_folders)
            coser = self.decisions.relocate[folder]
            units.append({"folder": folder,
                          "mode": "partial" if leftover else "relocate",
                          "target": P.join(coser, P.name(folder))})
        for folder in new_folders or ():
            units.append({"folder": folder, "mode": "target", "target": folder})
        return units

    def _empty_folders(self, sim, origins: bool = False) -> list[str]:
        """Empty library folders; ``origins`` uses the pre-plan path (for rmdir ops,
        which run before the name-fix/relocate batches)."""
        if origins:
            dirs = {P.rel(e.origin) if e.origin else P.rel(e.rel)
                    for e in sim.state.entries.values() if e.is_dir and e.area == LIB}
        else:
            dirs = {P.rel(e.rel) for e in sim.state.entries.values()
                    if e.is_dir and e.area == LIB}
        used: set[str] = set()
        for e in sim.state.files(LIB):
            used.add(P.parent(e.rel))
            for a in P.ancestors(e.rel):
                used.add(a)
        return sorted(d for d in dirs if d and d not in used)

    def _summary(self, plan: Plan, sim, units: list[dict],
                 empty_folders: list[str], new_folders: list[str] | None = None) -> dict:
        kinds = sorted(set(a.kind for a in plan.actions), key=lambda k: KINDS[k])
        per_kind = {}
        for kind in kinds:
            actions = [a for a in plan.actions if a.kind == kind]
            ops = [op for a in actions for op in a.ops]
            files = [op for op in ops if op.role != "dir" and op.op != "mkdir"]
            per_kind[kind] = {"actions": len(actions), "ops": len(ops),
                              "files": len(files)}
        quarantine = [f for f in self.cat
                      if (sim.final_all.get((LIB, f.rel)) or (LIB, f.rel))[0] == QUAR]
        quar_bytes = sum(int(f.size or 0) for f in quarantine)
        moved = sum(1 for f in self.cat
                    if (sim.final_all.get((LIB, f.rel)) or (LIB, f.rel))[1] != f.rel)
        dirs_new = len(new_folders or ())
        renumbered = sum(1 for d in self.order_decisions.values()
                         if d not in KEEP_ORDER)
        absorbed = sum(1 for u in units if u["mode"] in ("absorb", "relocate"))
        q_ops = [op for a, op in plan.ops() if op.dst_area == QUAR]
        summary = {
            "per_kind": per_kind,
            "plan_actions": len(plan.actions),
            "plan_ops": sum(len(a.ops) for a in plan.actions),
            "files_in_library": len([f for f in self.cat
                                     if (sim.final_all.get((LIB, f.rel)) or (LIB, f.rel))[0] == LIB]),
            "files_in_quarantine": len(quarantine),
            "quarantine_bytes": quar_bytes,
            "quarantine_gib": round(quar_bytes / 2 ** 30, 3),
            "quarantine_ops": len(q_ops),
            "moved_or_renamed": moved,
            "folders_created": dirs_new,
            "folders_renumbered": renumbered,
            "folders_absorbed": absorbed,
            "folders_relocated": sum(1 for u in units if u["mode"] == "relocate"),
            "folders_renamed": len(self.dir_fixes) + sum(
                1 for a in plan.actions if a.kind == "name-fix" for op in a.ops
                if op.role == "dir" and op.dst_area == LIB),
            "empty_folders": len(empty_folders),
            "sets_merged": sum(1 for a in plan.actions
                               if a.kind == "set-merge" and a.ops
                               and str(a.data.get("mode", "")).lower() != "new"),
            "sets_new": sum(1 for a in plan.actions
                            if a.kind == "set-new" and a.ops
                            and str(a.data.get("mode", "new")).lower() == "new"),
            "loose_photographs": len(self.decisions.loose),
            "relocations": len(self.decisions.relocate),
            "review_items": 0,
        }
        return summary


def _photo(groups, rel: str) -> str:
    if groups is None:
        return rel
    try:
        return groups.group_of.get(rel, rel)
    except AttributeError:
        return rel


def _best(groups, rels: Iterable[str]) -> str:
    rels = sorted(rels)
    if not rels:
        return ""
    if groups is None:
        return rels[0]
    try:
        return min(rels, key=lambda r: (groups.rank.get(r, 1 << 20), r))
    except AttributeError:
        return rels[0]


def _same_tree(cat, a: str, b: str) -> bool:
    """True when two folders hold the same file names with the same content.

    Sizes are always compared; content hashes when both sides have one (the
    catalog hashes duplicate candidates, which is exactly this case).
    """
    fa = {P.name(f.rel).casefold(): f for f in cat.by_folder.get(a, [])}
    fb = {P.name(f.rel).casefold(): f for f in cat.by_folder.get(b, [])}
    if not fa or fa.keys() != fb.keys():
        return False
    for name, x in fa.items():
        y = fb[name]
        if x.size != y.size or x.kind != y.kind:
            return False
        if x.hash and y.hash and x.hash != y.hash:
            return False
    return True


def _notes_identical(note: str) -> bool:
    """The naming scan compared the contents itself (it has the catalog and hashes)."""
    low = (note or "").lower()
    return "byte-identical" in low and "no content hashes" not in low


def duplicate_folder_fixes(cat, names) -> dict[str, str]:
    """Flagged folders whose decoded name is taken by a byte-identical sibling.

    Returns ``{flagged folder: keeper folder}`` for
    ``|shashin.naming.scan_names|`` rows of kind ``dir``. Two flagged siblings that
    decode to the same name are byte-identical copies of one thing: the first is
    kept (and renamed), the others are quarantined. A flagged folder whose decoded
    name already exists as a clean, byte-identical sibling is quarantined; the
    sibling needs no rename. ``decide`` must not choose a quarantined folder as a
    set target, so the caller passes the keys away.
    """
    rows = []
    for row in names or ():
        kind = str(_field(row, "kind", "type", default="") or "").lower()
        path = P.rel(str(_field(row, "path", "rel", default="") or ""))
        decoded = str(_field(row, "decoded", "new", "fix", default="") or "").strip()
        if kind not in ("dir", "folder", "directory") or not path or not decoded:
            continue
        rows.append((path, P.name(decoded), str(_field(row, "sibling_conflict",
                                                       "conflict", default="") or "")))
    if not rows:
        return {}
    folders = {P.key(f): f for f in cat.folders()}
    groups: dict[tuple[str, str], list] = defaultdict(list)
    for path, decoded, note in rows:
        groups[(P.key(P.parent(path)), P.key(decoded))].append((path, decoded, note))
    out: dict[str, str] = {}
    for key in sorted(groups):
        rws = sorted(groups[key])
        flagged = {p for p, _d, _n in rws}
        parent = P.parent(rws[0][0])
        existing = folders.get(P.key(P.join(parent, rws[0][1])))
        if existing is not None and existing not in flagged \
                and (_same_tree(cat, rws[0][0], existing)
                     or _notes_identical(rws[0][2])):
            for path, _decoded, _note in rws:
                out[path] = existing
            continue
        if len(rws) >= 2:
            keeper = rws[0][0]
            for path, _decoded, _note in rws[1:]:
                if _same_tree(cat, path, keeper) or any(
                        _notes_identical(n) for _p, _d, n in rws):
                    out[path] = keeper
    return out


# --------------------------------------------------------------------------- entry
def build(cfg, cat, tiers, decisions, groups, clustering=None, video_dups=(),
          audit=None, names=(), order_fn=None) -> Plan:
    """Build the plan for ``decisions`` (see the module docstring).

    ``audit`` is a mapping (or object) with ``adverts``, ``formats`` and ``archives``
    rows, ``names`` the name-fix rows; ``video_dups`` the ``VideoDup`` list.
    ``order_fn`` overrides ``shashin.order.analyze`` (the tests use a fake).
    """
    return _Builder(cfg, cat, tiers, decisions, groups, clustering=clustering,
                    video_dups=video_dups, audit=audit, names=names,
                    order_fn=order_fn).run()


# --------------------------------------------------------------------------- tables
def write_tables(plan: Plan, sim, cat, out_dir: str) -> tuple[str, str]:
    """Write ``file_manifest.csv`` and ``folders.csv`` next to the saved plan."""
    import csv
    import os

    os.makedirs(out_dir, exist_ok=True)
    # deepest op that touches a path (a directory op covers its subtree)
    file_ops: dict[str, tuple] = {}
    dir_ops: list[tuple[str, str, str, str]] = []
    for action in plan.actions:
        for op in action.ops:
            if op.role == "dir":
                dir_ops.append((P.rel(op.src), P.rel(op.dst), action.kind,
                                action.reason))
            else:
                file_ops[P.rel(op.src)] = (action.kind, action.reason)
    dir_ops.sort(key=lambda t: len(P.parts(t[0])), reverse=True)
    groups = getattr(plan.meta, "get", lambda *a: None)("groups") or {}
    manifest_path = os.path.join(out_dir, "file_manifest.csv")
    rows = 0
    with open(manifest_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["orig_rel", "final_area", "final_rel", "kind", "reason",
                    "group", "keeper"])
        for f in sorted(cat, key=lambda m: m.rel):
            place = sim.final_all.get((LIB, f.rel))
            if place is None:
                continue
            final_area, final_rel = place
            if final_area == LIB and P.rel(final_rel) == P.rel(f.rel):
                continue
            info = file_ops.get(P.rel(f.rel))
            if info is None:
                for src, dst, kind, reason in dir_ops:
                    if P.is_under(f.rel, src):
                        info = (kind, reason)
                        break
            if info is None:
                info = ("", "")
            rows += 1
            w.writerow([f.rel, final_area, final_rel, info[0], info[1],
                        groups.get(f.rel, ""), ""])
    folders_path = os.path.join(out_dir, "folders.csv")
    with open(folders_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["folder", "mode", "tier", "sources", "n_before", "n_after",
                    "renumbered"])
        order = (plan.meta or {}).get("order") or {}

        def order_decision(folder: str) -> str:
            value = order.get(folder, "")
            if isinstance(value, dict):
                return str(value.get("decision", ""))
            return str(value or "")

        for unit in (plan.meta or {}).get("units") or []:
            folder = unit.get("folder", "")
            n_before = len(cat.by_folder.get(folder, []))
            final_folder = (unit.get("target") if unit.get("mode") == "relocate"
                            else folder) or folder
            finals = [e for e in sim.state.files(LIB)
                      if P.key(e.folder) == P.key(final_folder)]
            decision = order_decision(folder)
            w.writerow([folder, unit.get("mode", ""), unit.get("tier", ""),
                        unit.get("sources", 0) or 0,
                        n_before, len(finals),
                        int(bool(decision) and decision not in KEEP_ORDER)])
    return manifest_path, folders_path
