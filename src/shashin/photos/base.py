"""Photograph identity: which files are versions of the same photograph.

A *photograph* is one exposure. It may exist as several files (re-encoded,
rescaled, cropped, watermarked, renamed). ``PhotoGroups`` holds the verified
grouping and the chosen best version (keeper) of every group.

Grouping is evidence-only: byte-identical files, plus candidate pairs (SSCD cosine)
that passed geometric verification as ``same``. Pairs judged ``edit`` (retouched)
or ``different`` (another frame of the burst) are kept apart and listed, as are
crop pairs where the tighter crop has more pixels (both are kept).

Stored as ``<workdir>/photos/groups.csv`` (rel, group, keeper 0/1, rank, and the
optional ranked_by, confirm 0/1, fingerprint), ``<workdir>/photos/kept_apart.csv``
(a, b, relation, why) and ``<workdir>/photos/kept_apart_conflicts.csv`` (unions that
were refused because they would join a kept-apart pair). Files written before the
optional columns existed still load; the missing facts come back empty.
"""
from __future__ import annotations

import csv
import os
from collections import defaultdict
from dataclasses import dataclass, field

GROUP_COLUMNS = ["rel", "group", "keeper", "rank", "ranked_by", "confirm", "fingerprint"]
PAIR_COLUMNS = ["a", "b", "relation", "why"]


@dataclass
class PhotoGroups:
    group_of: dict[str, str] = field(default_factory=dict)      # rel -> group id
    keeper: dict[str, str] = field(default_factory=dict)        # group id -> rel of best version
    rank: dict[str, int] = field(default_factory=dict)          # rel -> 0 for keeper, 1.. for the rest
    kept_apart: list[dict] = field(default_factory=list)        # {a, b, relation, why}
    confirm: set[str] = field(default_factory=set)              # group ids whose keeper choice needs review
    ranked_by: dict[str, str] = field(default_factory=dict)     # rel -> criterion that decided its rank
    fingerprint: dict[str, str] = field(default_factory=dict)   # rel -> "<size>:<blake2b-160 or ''>"
    conflicts: list[dict] = field(default_factory=list)         # refused unions {a, b, relation, why}

    def needs_confirm(self, rel: str) -> bool:
        """True when the group of ``rel`` has an uncertain keeper choice."""
        g = self.group_of.get(rel)
        return g is not None and g in self.confirm

    @property
    def members(self) -> dict[str, list[str]]:
        m: dict[str, list[str]] = defaultdict(list)
        for r, g in self.group_of.items():
            m[g].append(r)
        for v in m.values():
            v.sort(key=lambda r: (self.rank.get(r, 1 << 30), r))
        return dict(m)

    def multi(self) -> dict[str, list[str]]:
        """Only groups with two or more files."""
        return {g: v for g, v in self.members.items() if len(v) > 1}

    def is_keeper(self, rel: str) -> bool:
        g = self.group_of.get(rel)
        return g is not None and self.keeper.get(g) == rel

    # ------------------------------------------------------------- io
    @staticmethod
    def dir_for(cfg) -> str:
        return os.path.join(cfg.work, "photos")

    def save(self, folder: str) -> None:
        os.makedirs(folder, exist_ok=True)
        with open(os.path.join(folder, "groups.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(GROUP_COLUMNS)
            for r in sorted(self.group_of):
                g = self.group_of[r]
                w.writerow([r, g, int(self.keeper.get(g) == r), self.rank.get(r, 0),
                            self.ranked_by.get(r, ""), int(g in self.confirm),
                            self.fingerprint.get(r, "")])
        _write_pairs(os.path.join(folder, "kept_apart.csv"), self.kept_apart)
        _write_pairs(os.path.join(folder, "kept_apart_conflicts.csv"), self.conflicts)

    @classmethod
    def load(cls, folder: str) -> "PhotoGroups":
        pg = cls()
        with open(os.path.join(folder, "groups.csv"), encoding="utf-8") as f:
            for row in csv.DictReader(f):
                rel, g = row["rel"], row["group"]
                pg.group_of[rel] = g
                pg.rank[rel] = int(row["rank"])
                if row["keeper"] == "1":
                    pg.keeper[g] = rel
                if row.get("ranked_by"):
                    pg.ranked_by[rel] = row["ranked_by"]
                if row.get("confirm") == "1":
                    pg.confirm.add(g)
                if row.get("fingerprint"):
                    pg.fingerprint[rel] = row["fingerprint"]
        pg.kept_apart = _read_pairs(os.path.join(folder, "kept_apart.csv"))
        pg.conflicts = _read_pairs(os.path.join(folder, "kept_apart_conflicts.csv"))
        return pg


def _write_pairs(path: str, rows: list[dict]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=PAIR_COLUMNS)
        w.writeheader()
        for row in rows:
            w.writerow({k: row.get(k, "") for k in PAIR_COLUMNS})


def _read_pairs(path: str) -> list[dict]:
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))
