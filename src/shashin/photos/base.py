"""Photograph identity: which files are versions of the same photograph.

A *photograph* is one exposure. It may exist as several files (re-encoded,
rescaled, cropped, watermarked, renamed). ``PhotoGroups`` holds the verified
grouping and the chosen best version (keeper) of every group.

Grouping is evidence-only: byte-identical files, plus candidate pairs (SSCD cosine)
that passed geometric verification as ``same``. Pairs judged ``edit`` (retouched)
or ``different`` (another frame of the burst) are kept apart and listed, as are
crop pairs where the tighter crop has more pixels (both are kept).

Stored as ``<workdir>/photos/groups.csv`` (rel, group, keeper 0/1, rank) and
``<workdir>/photos/kept_apart.csv`` (a, b, relation, why).
"""
from __future__ import annotations

import csv
import os
from collections import defaultdict
from dataclasses import dataclass, field


@dataclass
class PhotoGroups:
    group_of: dict[str, str] = field(default_factory=dict)      # rel -> group id
    keeper: dict[str, str] = field(default_factory=dict)        # group id -> rel of best version
    rank: dict[str, int] = field(default_factory=dict)          # rel -> 0 for keeper, 1.. for the rest
    kept_apart: list[dict] = field(default_factory=list)        # {a, b, relation, why}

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
            w.writerow(["rel", "group", "keeper", "rank"])
            for r in sorted(self.group_of):
                g = self.group_of[r]
                w.writerow([r, g, int(self.keeper.get(g) == r), self.rank.get(r, 0)])
        with open(os.path.join(folder, "kept_apart.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["a", "b", "relation", "why"])
            w.writeheader()
            for row in self.kept_apart:
                w.writerow({k: row.get(k, "") for k in ("a", "b", "relation", "why")})

    @classmethod
    def load(cls, folder: str) -> "PhotoGroups":
        pg = cls()
        with open(os.path.join(folder, "groups.csv"), encoding="utf-8") as f:
            for row in csv.DictReader(f):
                pg.group_of[row["rel"]] = row["group"]
                pg.rank[row["rel"]] = int(row["rank"])
                if row["keeper"] == "1":
                    pg.keeper[row["group"]] = row["rel"]
        kp = os.path.join(folder, "kept_apart.csv")
        if os.path.exists(kp):
            with open(kp, encoding="utf-8") as f:
                pg.kept_apart = list(csv.DictReader(f))
        return pg
