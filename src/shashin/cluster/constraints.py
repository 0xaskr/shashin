"""Constraints every clusterer applies: time, identity, excluded folders.

Embeddings say "looks alike". These rules say what can *not* be one set, so they
are applied the same way by every algorithm (see the contract in ``cluster.base``):

* **time**: one set is one shoot. Two images whose real capture days are more than
  ``cfg.cluster.max_day_gap`` days apart are never linked, and a finished cluster is
  cut wherever its sorted capture days jump by more than the gap. Images without a
  real time are compatible with everything and follow the day group they look most
  like. A time is not real when it is missing, unparsable, before ``MIN_YEAR``, or
  batch-written: a folder whose times span less than ``fake_time_span`` seconds over
  more than ``fake_time_files`` files, or one second shared by more than that many
  files of a folder (a tool stamped them, a camera did not).
* **identity**: versions of one photograph (``photo_groups``) are collapsed into one
  *unit* before clustering, so they cannot be separated and count once.
* **exclusion**: images in excluded folders, and units without a single readable
  embedding, are never clustered (noise, -1).

``Units`` is the common input of the algorithms; ``finalize`` turns per-unit labels
back into a ``Clustering`` after the time cut and the minimum-size rule.
"""
from __future__ import annotations

import datetime as _dt
import os
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Iterable

import numpy as np

from .. import paths as P
from .base import Clustering

MIN_YEAR = 1990          # earlier capture times are unset camera clocks
FAKE_TIME_SPAN = 60.0    # seconds; see module docstring
FAKE_TIME_FILES = 10


def cluster_opt(cfg, key: str, default):
    """A ``[cluster]`` option; unset (None) or unknown keys give the caller's default."""
    if cfg is None:
        return default
    v = getattr(cfg.cluster, key, None)
    return default if v is None else v


# ----------------------------------------------------------------- time
def parse_taken(s: str) -> _dt.datetime | None:
    """'YYYY-MM-DD HH:MM:SS' (EXIF ':' date separators accepted) -> datetime, None if unusable."""
    s = (s or "").strip()
    if len(s) < 19:
        return None
    try:
        t = _dt.datetime.strptime(s[:10].replace(":", "-") + " " + s[11:19], "%Y-%m-%d %H:%M:%S")
    except ValueError:
        return None
    return t if t.year >= MIN_YEAR else None


def folder_times(files, span_s: float = FAKE_TIME_SPAN,
                 max_files: int = FAKE_TIME_FILES) -> dict[str, _dt.datetime]:
    """rel -> real capture time for the images of one folder (fake times dropped)."""
    ts = [(f.rel, parse_taken(f.taken)) for f in files]
    ts = [(r, t) for r, t in ts if t is not None]
    if not ts:
        return {}
    if len(ts) > max_files:
        lo, hi = min(t for _, t in ts), max(t for _, t in ts)
        if (hi - lo).total_seconds() < span_s:
            return {}
    same = Counter(t for _, t in ts)
    stamped = {t for t, n in same.items() if n > max_files}
    return {r: t for r, t in ts if t not in stamped}


def real_times(catalog, rels: Iterable[str] | None = None, cfg=None) -> dict[str, _dt.datetime]:
    """rel -> real capture time, judged per folder over all its catalogued images."""
    if catalog is None:
        return {}
    span = float(cluster_opt(cfg, "fake_time_span", FAKE_TIME_SPAN))
    nmax = int(cluster_opt(cfg, "fake_time_files", FAKE_TIME_FILES))
    want = None if rels is None else set(rels)
    folders = set(catalog.by_folder) if want is None else {P.parent(r) for r in want}
    out: dict[str, _dt.datetime] = {}
    for d in sorted(folders):
        out.update(folder_times(catalog.images(d), span, nmax))
    if want is not None:
        out = {r: t for r, t in out.items() if r in want}
    return out


def day_ordinal(t: _dt.datetime | None) -> int:
    return t.date().toordinal() if t is not None else -1


def time_compatible(day_a, day_b, gap: int):
    """Vectorised gate: True unless both days are known and more than ``gap`` apart."""
    a, b = np.asarray(day_a), np.asarray(day_b)
    return (a < 0) | (b < 0) | (np.abs(a - b) <= gap)


def day_groups(days: Iterable[int], gap: int) -> dict[int, int]:
    """Known days -> group index; a new group starts where sorted days jump by more than gap."""
    out: dict[int, int] = {}
    prev, g = None, -1
    for d in sorted({int(x) for x in days if x >= 0}):
        if prev is None or d - prev > gap:
            g += 1
        out[d] = g
        prev = d
    return out


# ----------------------------------------------------------------- identity
def load_photo_groups(cfg, catalog=None, use_hash: bool = True) -> dict[str, str]:
    """rel -> photograph group id: verified groups when present, plus byte-identical files.

    ``<workdir>/photos/groups.csv`` is written by the photo-identity step. Files with
    the same full-content hash are the same photograph whatever that step decided,
    so they are always joined (union-find over both sources).
    """
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    folder = os.path.join(cfg.work, "photos")
    if os.path.exists(os.path.join(folder, "groups.csv")):
        from ..photos.base import PhotoGroups
        first: dict[str, str] = {}
        for r, g in PhotoGroups.load(folder).group_of.items():
            r = P.rel(r)
            union(first.setdefault(g, r), r)
    if use_hash and catalog is not None:
        first = {}
        for f in catalog:
            if f.kind == "image" and f.hash:
                union(first.setdefault(f.hash, f.rel), f.rel)
    groups: dict[str, list[str]] = defaultdict(list)
    for r in list(parent):
        groups[find(r)].append(r)
    return {r: root for root, ms in groups.items() if len(ms) > 1 for r in ms}


# ----------------------------------------------------------------- units
@dataclass
class Units:
    """Images collapsed to photographs: the nodes every clusterer works on."""
    rels: list[str]                       # clustered rows (one per image file)
    members: list[list[int]]              # unit -> indices into rels
    vectors: np.ndarray                   # (u, d) float32, rows L2-normalised
    day: np.ndarray                       # (u,) int64 day ordinal, -1 = no real time
    folder: np.ndarray                    # (u,) int64 main folder id
    folder_sets: list[frozenset[int]]     # unit -> all its folder ids
    folder_names: list[str]
    skipped: list[str] = field(default_factory=list)   # never clustered (excluded / unreadable)
    meta: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.members)

    def neighbours(self, k: int, device: str = "auto") -> tuple[np.ndarray, np.ndarray]:
        """Cosine kNN of the unit vectors (cached; a smaller k reuses a larger run).

        Padding entries are -1 / -inf (``shashin.index.knn``); callers skip them.
        """
        cache = self.meta.setdefault("_knn", {})
        have = max((kk for kk in cache), default=0)
        if have < k:
            from ..index import knn
            cache.clear()
            cache[k] = knn(self.vectors, k, device=device)
            have = k
        idx, sim = cache[have]
        return idx[:, :k], sim[:, :k]

    def same_folder(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Per edge: do units a[i] and b[i] share a folder?"""
        same = self.folder[a] == self.folder[b]
        multi = np.array([len(s) > 1 for s in self.folder_sets], bool)
        for e in np.nonzero(~same & (multi[a] | multi[b]))[0]:
            same[e] = bool(self.folder_sets[a[e]] & self.folder_sets[b[e]])
        return same


def build_units(cfg, emb, catalog=None, photo_groups: dict[str, str] | None = None) -> Units:
    """Apply exclusion and identity to an EmbeddingSet and compute per-unit time and folder."""
    from ..tiers import TierContext, Tiers
    excluded = Tiers(cfg, TierContext()).excluded
    groups = photo_groups or {}
    kept: list[int] = []
    skipped: list[str] = []
    ex_cache: dict[str, bool] = {}
    for i, r in enumerate(emb.paths):
        d = P.parent(r)
        if d not in ex_cache:
            ex_cache[d] = bool(cfg.exclude) and excluded(d)
        (skipped.append(r) if ex_cache[d] else kept.append(i))
    rels = [emb.paths[i] for i in kept]
    ok = emb.ok[kept]
    by_key: dict[str, list[int]] = defaultdict(list)
    for j, r in enumerate(rels):
        by_key[groups.get(r, "\0" + r)].append(j)
    members, valid = [], []
    for ms in sorted(by_key.values(), key=lambda m: rels[min(m, key=lambda j: rels[j])]):
        ms.sort(key=lambda j: rels[j])
        if ok[ms].any():
            members.append(ms)
        else:
            skipped.extend(rels[j] for j in ms)
    vec = np.zeros((len(members), emb.vectors.shape[1]), np.float32)
    rows = np.asarray(kept)
    for u, ms in enumerate(members):
        good = [j for j in ms if ok[j]]
        v = emb.vectors[rows[good]].astype(np.float32).mean(axis=0)
        vec[u] = v / max(float(np.linalg.norm(v)), 1e-12)
    times = real_times(catalog, rels, cfg)
    fid: dict[str, int] = {}
    day = np.full(len(members), -1, np.int64)
    folder = np.zeros(len(members), np.int64)
    fsets: list[frozenset[int]] = []
    for u, ms in enumerate(members):
        ds = Counter(day_ordinal(times.get(rels[j])) for j in ms if rels[j] in times)
        if ds:
            day[u] = max(ds.items(), key=lambda t: (t[1], -t[0]))[0]
        fc = Counter(P.parent(rels[j]) for j in ms)
        main = max(fc.items(), key=lambda t: (t[1], t[0]))[0]
        ids = frozenset(fid.setdefault(f, len(fid)) for f in fc)
        folder[u] = fid[main]
        fsets.append(ids)
    names = [""] * len(fid)
    for f, i in fid.items():
        names[i] = f
    meta = {"images": len(emb.paths), "clustered_images": len(rels), "units": len(members),
            "identity_units": sum(1 for m in members if len(m) > 1),
            "skipped": len(skipped), "with_time": int((day >= 0).sum())}
    return Units(rels, members, vec, day, folder, fsets, names, sorted(skipped), meta)


# ----------------------------------------------------------------- finishing
def split_by_time(units: Units, labels: np.ndarray, gap: int) -> np.ndarray:
    """Cut every cluster into day groups; units without a time join the most similar group."""
    labels = np.asarray(labels, np.int64).copy()
    nxt = int(labels.max(initial=-1)) + 1
    by: dict[int, list[int]] = defaultdict(list)
    for u, c in enumerate(labels):
        if c >= 0:
            by[int(c)].append(u)
    for c in sorted(by):
        ms = np.asarray(by[c])
        dg = day_groups(units.day[ms], gap)
        if len(set(dg.values())) <= 1:
            continue
        g = np.array([dg.get(int(d), -1) for d in units.day[ms]])
        timed = g >= 0
        if (~timed).any():
            cents = np.stack([units.vectors[ms[g == k]].mean(axis=0) for k in range(g.max() + 1)])
            cents /= np.maximum(np.linalg.norm(cents, axis=1, keepdims=True), 1e-12)
            g[~timed] = np.argmax(units.vectors[ms[~timed]] @ cents.T, axis=1)
        for k in range(1, g.max() + 1):
            labels[ms[g == k]] = nxt
            nxt += 1
    return labels


def drop_small(labels: np.ndarray, min_size: int) -> np.ndarray:
    labels = np.asarray(labels, np.int64).copy()
    if min_size > 1:
        ids, n = np.unique(labels[labels >= 0], return_counts=True)
        small = ids[n < min_size]
        labels[np.isin(labels, small)] = -1
    return labels


def relabel(units: Units, labels: np.ndarray) -> np.ndarray:
    """Dense ids 0..k-1 in order of each cluster's first member path (stable across runs)."""
    labels = np.asarray(labels, np.int64)
    first: dict[int, int] = {}
    for u, c in enumerate(labels):        # units are sorted by their first path
        if c >= 0 and c not in first:
            first[int(c)] = u
    order = {c: i for i, c in enumerate(sorted(first, key=first.get))}
    return np.array([order.get(int(c), -1) for c in labels], np.int64)


def finalize(cfg, units: Units, labels: np.ndarray, catalog=None,
             unit_score: np.ndarray | None = None, meta: dict | None = None) -> Clustering:
    """Time cut, minimum size, stable ids, then expand units back to image paths."""
    gap = int(cluster_opt(cfg, "max_day_gap", 2))
    min_cluster = int(cluster_opt(cfg, "min_cluster", 3))
    lab = split_by_time(units, labels, gap)
    lab = relabel(units, drop_small(lab, min_cluster))
    k = int(lab.max(initial=-1)) + 1
    cents = np.zeros((k, units.vectors.shape[1]), np.float32)
    if k:
        np.add.at(cents, lab[lab >= 0], units.vectors[lab >= 0])
        cents /= np.maximum(np.linalg.norm(cents, axis=1, keepdims=True), 1e-12)
    cos = np.zeros(len(units), np.float32)
    inside = lab >= 0
    cos[inside] = np.einsum("ij,ij->i", units.vectors[inside], cents[lab[inside]])
    score = cos if unit_score is None else np.asarray(unit_score, np.float32)
    assign = {r: -1 for r in units.skipped}
    sc: dict[str, float] = {}
    for u, ms in enumerate(units.members):
        for j in ms:
            assign[units.rels[j]] = int(lab[u])
            sc[units.rels[j]] = float(score[u]) if lab[u] >= 0 else 0.0
    m = {k: v for k, v in (meta or {}).items() if not str(k).startswith("_")}
    m.update({"clusters": k, "noise_units": int((~inside).sum()), "units": len(units),
              "images": len(assign),
              "noise_rate": round(float((~inside).sum()) / max(len(units), 1), 4)})
    cl = Clustering.from_assign(assign, catalog, sc, m)
    if k:
        coh = np.bincount(lab[inside], weights=cos[inside], minlength=k) / \
            np.maximum(np.bincount(lab[inside], minlength=k), 1)
        for c in cl.clusters:
            c.cohesion = round(float(coh[c.id]), 4)
    return cl
