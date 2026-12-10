"""Set clustering: data model and the clusterer interface.

A *set* is the photos of one costume and one shoot. A clusterer takes an
``EmbeddingSet`` plus the catalog and returns a ``Clustering``: every image row is
assigned to one ``SetCluster`` or left as noise (-1).

Embeddings say "looks alike". The constraints that turn that into "same set" are
part of the clusterer contract, and are applied by every implementation:

* time: members of one set are shot within ``cfg.cluster.max_day_gap`` days when
  both have a real capture time;
* identity: verified versions of one photograph (``photos`` groups) always land in
  the same cluster and count once;
* excluded folders are never clustered.

Clusterings are saved under ``<workdir>/clusterings/<name>/`` as
``assign.csv`` (rel, cluster, score) and ``clusters.json``.
"""
from __future__ import annotations

import abc
import csv
import json
import os
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field

from ..config import Config

_REGISTRY: dict[str, type] = {}


def register(name: str):
    def deco(cls):
        _REGISTRY[name] = cls
        cls.name = name
        return cls
    return deco


def available_clusterers() -> dict[str, type]:
    """Registered clusterers by name (imports the built-ins, which import nothing heavy)."""
    from . import algorithms  # noqa: F401  (registers built-ins)
    return dict(_REGISTRY)


def get_clusterer(cfg: Config, name: str) -> "Clusterer":
    from . import algorithms  # noqa: F401  (registers built-ins)
    if name not in _REGISTRY:
        raise KeyError(f"unknown clusterer '{name}'; available: {', '.join(sorted(_REGISTRY))}")
    return _REGISTRY[name](cfg)


@dataclass
class SetCluster:
    id: int
    members: list[str] = field(default_factory=list)     # relative paths
    folders: dict[str, int] = field(default_factory=dict)  # folder -> member count
    days: dict[str, int] = field(default_factory=dict)     # capture day -> count
    cohesion: float = 0.0                                   # mean cosine to centroid
    label: str = ""                                         # suggested name, if any

    @property
    def size(self) -> int:
        return len(self.members)

    def main_folder(self) -> str:
        return max(self.folders.items(), key=lambda t: (t[1], t[0]))[0] if self.folders else ""


@dataclass
class Clustering:
    clusters: list[SetCluster]
    assign: dict[str, int]                 # rel -> cluster id, -1 = noise
    score: dict[str, float] = field(default_factory=dict)   # rel -> confidence of the assignment
    meta: dict = field(default_factory=dict)

    def by_id(self) -> dict[int, SetCluster]:
        return {c.id: c for c in self.clusters}

    def of(self, rel: str) -> int:
        return self.assign.get(rel, -1)

    @classmethod
    def from_assign(cls, assign: dict[str, int], catalog=None, score=None, meta=None) -> "Clustering":
        groups: dict[int, list[str]] = defaultdict(list)
        for r, c in assign.items():
            if c >= 0:
                groups[c].append(r)
        cl = []
        for cid, ms in sorted(groups.items()):
            ms.sort()
            folders = Counter(r.rsplit("/", 1)[0] if "/" in r else "" for r in ms)
            days = Counter()
            if catalog is not None:
                for r in ms:
                    f = catalog.get(r)
                    if f and f.day:
                        days[f.day] += 1
            cl.append(SetCluster(id=cid, members=ms, folders=dict(folders), days=dict(days)))
        return cls(cl, dict(assign), dict(score or {}), dict(meta or {}))

    # ------------------------------------------------------------- io
    @staticmethod
    def dir_for(cfg: Config, name: str) -> str:
        return os.path.join(cfg.work, "clusterings", name)

    def save(self, folder: str) -> None:
        os.makedirs(folder, exist_ok=True)
        with open(os.path.join(folder, "assign.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["rel", "cluster", "score"])
            for r in sorted(self.assign):
                w.writerow([r, self.assign[r], f"{self.score.get(r, 0.0):.4f}"])
        with open(os.path.join(folder, "clusters.json"), "w", encoding="utf-8") as f:
            json.dump({"meta": self.meta, "clusters": [asdict(c) for c in self.clusters]},
                      f, ensure_ascii=False, indent=1)

    @classmethod
    def load(cls, folder: str) -> "Clustering":
        assign, score = {}, {}
        with open(os.path.join(folder, "assign.csv"), encoding="utf-8") as f:
            for row in csv.DictReader(f):
                assign[row["rel"]] = int(row["cluster"])
                score[row["rel"]] = float(row["score"])
        with open(os.path.join(folder, "clusters.json"), encoding="utf-8") as f:
            d = json.load(f)
        return cls([SetCluster(**c) for c in d["clusters"]], assign, score, d.get("meta", {}))


class Clusterer(abc.ABC):
    name: str = ""

    def __init__(self, cfg: Config):
        self.cfg = cfg

    @abc.abstractmethod
    def fit(self, emb, catalog, photo_groups: dict[str, str] | None = None) -> Clustering:
        """emb: EmbeddingSet (images only). photo_groups: rel -> photograph group id."""
