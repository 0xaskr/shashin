"""Plan data model.

A plan is an ordered list of actions; an action is an ordered list of file ops.
Paths in ops are *relative* and carry an area: ``lib`` (the library) or ``quar``
(the quarantine root, which mirrors the library's relative layout). Absolute paths
are produced only by the executor, from the configured roots.

Ops:
  move    src -> dst, any areas (lib->lib relocates, lib->quar quarantines)
  rename  same folder, same area (also used for directories by name-fix)
  mkdir   create an empty folder (rarely needed: move creates parents)
  rmdir   remove a folder the plan has emptied (src == dst, role "dir", kind cleanup);
          the executor uses os.rmdir, which fails on a non-empty folder

Kinds are executed in batch order (``KINDS``); every batch assumes all earlier
batches were applied, so a dry run simulates them in order.

Serialised as JSONL, one action per line:
  {"id": "...", "kind": "...", "batch": 9, "severity": "auto", "reason": "...",
   "folder": "...", "ops": [{"op": "move", "src": "a/b.jpg", "src_area": "lib",
   "dst": "a/001_b.jpg", "dst_area": "lib", "role": "media", "keeper": null,
   "size": 123456, "why": null}]}

``Plan.meta`` carries what the review needs besides the ops:

  units        [{"folder", "mode", "target"}], mode in ``UNIT_MODES``
  order        {folder: {"decision": "fix|keep|gated|review|...", "series": [[name, ...], ...]}}
  new_folders  [rel, ...]   folders the plan creates (their names must be ASCII)
  summary      every number the report quotes, recomputed from the plan
"""
from __future__ import annotations

import json
import os
from collections import Counter
from dataclasses import asdict, dataclass, field
from typing import Iterable, Iterator

LIB, QUAR = "lib", "quar"

# Why a file goes to quarantine (Op.why). Required on every op with dst_area == quar.
WHY = frozenset({"version", "dup-exact", "dup-video", "ad", "archive", "cleanup", "name-dup"})
REQUIRE_WHY = True

# Unit modes in Plan.meta["units"]:
#   target    the folder stays and receives files
#   absorb    every media file leaves (invariant 8: nothing left behind)
#   relocate  the whole folder moves elsewhere (invariant 8 applies to its old place)
#   partial   some media leave, some stay (each such folder needs a review item)
#   untouched nothing moves
UNIT_MODES = ("target", "absorb", "relocate", "partial", "untouched")
EMPTYING_MODES = frozenset({"absorb", "relocate"})

# Kinds that may operate on directories (role "dir"): relocate moves a folder to a
# new parent, name-fix renames one in place, cleanup removes folders the plan
# emptied (rmdir, the only kind that may). Every other kind moves files only.
DIR_OP_KINDS = frozenset({"relocate", "name-fix", "cleanup"})
RMDIR_KINDS = frozenset({"cleanup"})

# kind -> batch number. Order matters: duplicates leave first, so later batches
# see fewer files; renames inside a folder come before moves into it; name fixes
# (directory renames) come last because they change parents of everything else.
KINDS: dict[str, int] = {
    "ad-quarantine": 1,
    "dup-exact": 2,
    "dup-video": 3,
    "version-merge": 4,
    "format-fix": 5,
    "archive-quarantine": 6,
    "order-fix": 7,
    "set-split": 8,
    "set-merge": 9,
    "set-new": 10,
    "relocate": 11,
    "cleanup": 12,
    "name-fix": 13,
}


@dataclass
class Op:
    op: str                       # move | rename | mkdir
    src: str                      # relative path ('' for mkdir)
    dst: str                      # relative path
    src_area: str = LIB
    dst_area: str = LIB
    role: str = "media"           # media | sidecar | other | dir
    keeper: str | None = None     # for quarantined redundant copies: final rel path of the kept version
    tmp: bool = False             # temporary name inside a rename cycle
    size: int | None = None       # expected size of src in bytes (files); apply refuses on mismatch
    why: str | None = None        # reason for a quarantine op, one of WHY

    def validate_shape(self) -> None:
        from ..paths import check_rel, parent
        if self.op not in ("move", "rename", "mkdir", "rmdir"):
            raise ValueError(f"unknown op {self.op!r}")
        if self.src_area not in (LIB, QUAR) or self.dst_area not in (LIB, QUAR):
            raise ValueError("bad area")
        if self.op != "mkdir" and not self.src:
            raise ValueError("missing src")
        if not self.dst:
            raise ValueError("missing dst")
        if self.op == "rmdir":
            if self.src != self.dst or self.src_area != self.dst_area or self.role != "dir":
                raise ValueError("rmdir needs src == dst, one area and role 'dir'")
        elif self.dst_area == QUAR and self.why is None and REQUIRE_WHY:
            raise ValueError("quarantine op without a reason (why)")
        if self.op != "mkdir":
            try:
                check_rel(self.src, strict=False)
            except ValueError as e:
                raise ValueError(f"bad source path: {e}") from None
        try:
            check_rel(self.dst, strict=True)
        except ValueError as e:
            raise ValueError(f"bad destination path: {e}") from None
        if self.why is not None and self.why not in WHY:
            raise ValueError(f"unknown quarantine reason {self.why!r}")
        if self.op == "rename":
            if self.src_area != self.dst_area or parent(self.src).casefold() != parent(self.dst).casefold():
                raise ValueError("rename must stay in one folder and area")


@dataclass
class Action:
    id: str
    kind: str
    reason: str
    ops: list[Op] = field(default_factory=list)
    folder: str = ""                 # the folder this action is about (for reports)
    severity: str = "auto"           # auto | confirm
    batch: int = 0
    data: dict = field(default_factory=dict)   # structured evidence for reports/review

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError(f"unknown kind {self.kind!r}")
        self.batch = KINDS[self.kind]


@dataclass
class ReviewItem:
    category: str
    where: str
    detail: str
    advice: str = ""
    data: dict = field(default_factory=dict)


@dataclass
class Plan:
    actions: list[Action] = field(default_factory=list)
    review: list[ReviewItem] = field(default_factory=list)
    meta: dict = field(default_factory=dict)

    def __iter__(self) -> Iterator[Action]:
        return iter(self.actions)

    def ops(self) -> Iterator[tuple[Action, Op]]:
        for a in self.actions:
            for o in a.ops:
                yield a, o

    def sort(self) -> None:
        """Stable sort by batch; actions keep their relative order inside a batch."""
        self.actions.sort(key=lambda a: a.batch)

    def counts(self) -> dict:
        ka, ko = Counter(), Counter()
        for a in self.actions:
            ka[a.kind] += 1
            ko[a.kind] += len(a.ops)
        return {"actions_by_kind": dict(ka), "ops_by_kind": dict(ko),
                "review_by_category": dict(Counter(r.category for r in self.review))}

    # ------------------------------------------------------------- io
    def save(self, folder: str) -> None:
        os.makedirs(folder, exist_ok=True)
        with open(os.path.join(folder, "plan.jsonl"), "w", encoding="utf-8") as f:
            for a in self.actions:
                f.write(json.dumps(asdict(a), ensure_ascii=False) + "\n")
        with open(os.path.join(folder, "review.jsonl"), "w", encoding="utf-8") as f:
            for r in self.review:
                f.write(json.dumps(asdict(r), ensure_ascii=False) + "\n")
        with open(os.path.join(folder, "plan_meta.json"), "w", encoding="utf-8") as f:
            json.dump({**self.meta, **self.counts()}, f, ensure_ascii=False, indent=1)

    @classmethod
    def load(cls, folder: str) -> "Plan":
        p = cls()
        with open(os.path.join(folder, "plan.jsonl"), encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    d = json.loads(line)
                    d["ops"] = [Op(**o) for o in d.get("ops", [])]
                    d.pop("batch", None)
                    p.actions.append(Action(**d))
        rp = os.path.join(folder, "review.jsonl")
        if os.path.exists(rp):
            with open(rp, encoding="utf-8") as f:
                p.review = [ReviewItem(**json.loads(x)) for x in f if x.strip()]
        mp = os.path.join(folder, "plan_meta.json")
        if os.path.exists(mp):
            with open(mp, encoding="utf-8") as f:
                p.meta = json.load(f)
        return p


def iter_jsonl(path: str) -> Iterable[dict]:
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)
