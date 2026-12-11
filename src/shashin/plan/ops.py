"""Op builders: name changes that can never overwrite a file.

The plan must not add collision suffixes (``__dup``, ``(1)``, ``_2``): a suffixed
name hides the fact that two different files wanted one name. Instead the ops are
*ordered* so that a name is free when it is used:

* a chain ``a -> b, b -> c`` is emitted backwards (``b -> c`` first);
* a cycle ``a -> b, b -> a`` (also a case-only rename pair, or renumbering
  ``1..n`` so the new names collide with the old ones) is broken with a temporary
  name carrying ``cfg.plan.tmp_marker``; the temporary file is moved to its real
  destination later in the same list, so no temporary name survives the plan;
* a destination occupied by a file that is *not* being moved is an error: the
  caller must not quietly rename around it.

Ops built here keep the model's extra fields: a source that carries ``size`` /
``why`` / ``keeper`` (or an existing ``Op``) keeps them through the ordering, so
the executor can check the size and the log can record why a file was quarantined.

``with_sidecar`` pairs ``X.xmp`` with the media op for ``X`` (same folder, same
stem, case-insensitive) so the sidecar always follows its image. A sidecar shared
by several media files of one stem is reported through ``problems`` instead of
being moved.
"""
from __future__ import annotations

from typing import Iterable, Sequence

from .. import paths as P
from ..paths import UnsafePath, check_rel
from .model import LIB, QUAR, Op
from .simulate import State


class CollisionError(RuntimeError):
    """A move list cannot be ordered without overwriting a file that stays."""


def _check_src(rel: str) -> str:
    try:
        return check_rel(rel, strict=False)
    except UnsafePath as exc:
        raise CollisionError(f"bad source path: {exc}") from None


def _check_dst(rel: str) -> str:
    try:
        return check_rel(rel, strict=True)
    except UnsafePath as exc:
        raise CollisionError(f"bad destination path: {exc}") from None


def _norm(moves: Iterable) -> list[dict]:
    out: list[dict] = []
    for m in moves:
        if isinstance(m, Op):
            src, dst = m.src, m.dst
            src_area = m.src_area
            dst_area = m.dst_area
            role = m.role
            keeper = m.keeper
            size = m.size
            why = m.why
        else:
            if len(m) == 2:
                (src, dst), src_area, dst_area = m, LIB, LIB
            elif len(m) == 4:
                src, dst, src_area, dst_area = m
            else:
                raise CollisionError(
                    f"a move is (src, dst) or (src, dst, src_area, dst_area), got {m!r}")
            role, keeper, size, why = None, None, None, None
        src, dst = _check_src(src), _check_dst(dst)
        out.append({"src": src, "dst": dst, "src_area": src_area, "dst_area": dst_area,
                    "role": role, "keeper": keeper, "size": size, "why": why,
                    "src_key": (src_area, P.key(src)), "dst_key": (dst_area, P.key(dst))})
    return out


def _op_kind(item: dict) -> str:
    if item["src_area"] == item["dst_area"] and \
            P.key(P.parent(item["src"])) == P.key(P.parent(item["dst"])):
        return "rename"
    return "move"


def _role(item: dict, sidecar_exts: Sequence[str]) -> str:
    if item["role"]:
        return item["role"]
    return "sidecar" if P.suffix(item["src"]) in sidecar_exts else "media"


def _make(item: dict, kind: str, src: str, dst: str, tmp: bool,
          sidecar_exts: Sequence[str]) -> Op:
    return Op(kind, src, dst, src_area=item["src_area"], dst_area=item["dst_area"],
              role=_role(item, sidecar_exts), tmp=tmp, keeper=item["keeper"],
              size=item["size"], why=item["why"])


def order_moves(moves: Iterable, state: State | None = None, *,
                tmp_marker: str = ".shashin-tmp",
                sidecar_exts: Sequence[str] = (".xmp",)) -> list[Op]:
    """Order a set of moves/renames so that no destination is occupied when used.

    ``moves`` is a list of ``(src, dst)`` pairs in the library, or
    ``(src, dst, src_area, dst_area)`` when an op crosses areas. ``state`` is the
    tree *before* these ops; it decides whether a destination is occupied by a
    file that stays (an error) or by one of the moved files (order the moves).
    Without a state only collisions between the ops themselves are detected.
    """
    items = _norm(moves)
    if not items:
        return []
    n = len(items)
    src_index: dict[tuple[str, str], int] = {}
    dst_index: dict[tuple[str, str], int] = {}
    for i, it in enumerate(items):
        if it["src_key"] in src_index:
            raise CollisionError(f"two ops move the same source: {it['src']!r}")
        src_index[it["src_key"]] = i
        if it["dst_key"] in dst_index:
            raise CollisionError(f"two ops target the same name: {it['dst']!r}")
        dst_index[it["dst_key"]] = i

    dep: list[int | None] = [None] * n          # dep[i] = op that must run first
    for i, it in enumerate(items):
        if it["dst_key"] == it["src_key"]:
            continue                             # case-only rename of one entry
        if state is not None and it["dst_key"] in state.entries:
            j = src_index.get(it["dst_key"])
            if j is None:
                where = "file" if not state.entries[it["dst_key"]].is_dir else "directory"
                raise CollisionError(
                    f"destination occupied by a {where} that is not being moved: "
                    f"{it['dst_area']}:{it['dst']!r} (for {it['src']!r})")
            if j != i:
                dep[i] = j

    dependent: dict[int, int] = {}
    for i, j in enumerate(dep):
        if j is not None:
            if j in dependent:
                raise CollisionError(f"cannot order the moves: two ops wait for {items[j]['src']!r}")
            dependent[j] = i

    used_tmp: set[tuple[str, str]] = set()

    def tmp_rel(it: dict) -> str:
        folder, stem, suffix = P.parent(it["src"]), P.stem(it["src"]), P.suffix(it["src"])
        area = it["src_area"]
        n = 1
        while True:
            cand = P.join(folder, f"{stem}{tmp_marker}{n}{suffix}")
            k = (area, P.key(cand))
            if k in used_tmp or k == it["src_key"] or k in src_index or k in dst_index:
                n += 1
                continue
            if state is not None and k in state.entries:
                n += 1
                continue
            used_tmp.add(k)
            return cand

    out: list[Op] = []
    done = [False] * n
    # chains start where a destination is free
    for i, it in enumerate(items):
        if dep[i] is not None or done[i]:
            continue
        cur: int | None = i
        while cur is not None and not done[cur]:
            done[cur] = True
            out.append(_make(items[cur], _op_kind(items[cur]),
                             items[cur]["src"], items[cur]["dst"], False, sidecar_exts))
            cur = dependent.get(cur)
    # what remains is one or more cycles: break each with a temporary name
    for i, it in enumerate(items):
        if done[i]:
            continue
        if dep[i] is None:                        # pragma: no cover - chain
            raise CollisionError("internal ordering error: unvisited chain")
        tmp = tmp_rel(it)
        out.append(Op("rename", it["src"], tmp, src_area=it["src_area"],
                      dst_area=it["src_area"], role=_role(it, sidecar_exts),
                      tmp=True, size=it["size"], why=it["why"]))
        cur = dependent.get(i)
        while cur is not None and cur != i and not done[cur]:
            done[cur] = True
            out.append(_make(items[cur], _op_kind(items[cur]),
                             items[cur]["src"], items[cur]["dst"], False, sidecar_exts))
            cur = dependent.get(cur)
        done[i] = True
        final = _make(it, _op_kind(it), tmp, it["dst"], True, sidecar_exts)
        out.append(final)
    return out


# --------------------------------------------------------------------------- sidecars
def _sidecar_of(cat, media_rel: str):
    getter = getattr(cat, "sidecar_of", None)
    if getter is not None:
        return getter(media_rel)
    f = cat.get(media_rel) if hasattr(cat, "get") else None
    if f is None:
        return None
    for s in cat.by_folder.get(f.folder, []):
        if s.kind == "sidecar" and s.stem.casefold() == f.stem.casefold():
            return s
    return None


def _media_with_stem(cat, media_rel: str) -> list:
    f = cat.get(media_rel) if hasattr(cat, "get") else None
    if f is None:
        return []
    out = []
    for s in cat.by_folder.get(f.folder, []):
        if s.kind in ("image", "video") and s.stem.casefold() == f.stem.casefold():
            out.append(s)
    return out


def shared_sidecars(cat) -> list[dict]:
    """Sidecars that belong to more than one media file of the same stem.

    A plan can move such a sidecar with only one of the files, which would break
    pairing for the others, so the builder should report it for a human instead.
    """
    out: list[dict] = []
    for folder, files in getattr(cat, "by_folder", {}).items():
        media: dict[str, list[str]] = {}
        sidecars: dict[str, list[str]] = {}
        for f in files:
            key = f.stem.casefold()
            if f.kind == "sidecar":
                sidecars.setdefault(key, []).append(f.rel)
            elif f.kind in ("image", "video"):
                media.setdefault(key, []).append(f.rel)
        for stem, scs in sidecars.items():
            if len(media.get(stem, [])) > 1:
                out.append({"folder": folder, "stem": stem, "media": sorted(media[stem]),
                            "sidecars": sorted(scs)})
    out.sort(key=lambda d: (d["folder"], d["stem"]))
    return out


def with_sidecar(cat, op: Op, problems: list | None = None,
                 sidecar_exts: Sequence[str] = (".xmp",)) -> list[Op]:
    """The media op plus the op for its ``X.xmp`` sidecar, if any.

    The sidecar gets the same destination stem as its media file and, when the
    media op quarantines, the same quarantine reason. Ops on directories,
    sidecars and quarantine sources are returned unchanged. A sidecar shared by
    several media files of one stem is appended to ``problems`` and not moved
    (which media file owns it would be a guess).
    """
    if op.op in ("mkdir", "rmdir") or op.role in ("dir", "sidecar") or op.src_area != LIB:
        return [op]
    sc = _sidecar_of(cat, op.src)
    if sc is None:
        return [op]
    if P.suffix(sc.rel) not in sidecar_exts:
        return [op]
    media = _media_with_stem(cat, op.src)
    if len(media) > 1:
        if problems is not None:
            problems.append({
                "category": "shared-sidecar", "where": sc.rel,
                "detail": f"{len(media)} media files share this sidecar: "
                          + ", ".join(sorted(m.rel for m in media)),
                "advice": "decide by hand which file owns the sidecar",
            })
        return [op]
    dst_sc = P.join(P.parent(op.dst), P.stem(op.dst) + P.suffix(sc.rel))
    if op.dst_area == LIB and P.rel(dst_sc) == P.rel(sc.rel):
        return [op]                              # media changed, sidecar name did not
    kind = "rename" if (op.dst_area == LIB and
                        P.key(P.parent(dst_sc)) == P.key(P.parent(sc.rel))) else "move"
    size = int(getattr(sc, "size", 0) or 0) or None
    why = op.why if op.dst_area == QUAR else None
    return [op, Op(kind, sc.rel, dst_sc, src_area=LIB, dst_area=op.dst_area,
                   role="sidecar", size=size, why=why)]


def quarantine_op(rel: str, keeper: str | None = None, why: str | None = None,
                  size: int | None = None,
                  sidecar_exts: Sequence[str] = (".xmp",)) -> Op:
    """Move one library file into the quarantine root, keeping its relative path.

    The mirror layout is what makes a restore (undo) and a human review simple:
    ``A/B/x.jpg`` becomes ``<quarantine>/A/B/x.jpg``. ``why`` is one of the model's
    quarantine reasons and is copied into the apply log; ``size`` lets the
    executor refuse if the file changed since the plan was built.
    """
    r = _check_src(rel)
    role = "sidecar" if P.suffix(r) in sidecar_exts else "media"
    keeper_rel = None
    if keeper:
        keeper_rel = _check_dst(keeper)
    return Op("move", r, r, src_area=LIB, dst_area=QUAR, role=role,
              keeper=keeper_rel, size=size, why=why)
