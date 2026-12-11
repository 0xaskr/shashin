"""Evidence-based resolver for the D/C folder parts the clustering cannot place.

The owner decided that residual links are decided by script evidence, accepting a
small error. A *part* is the images of one D/C folder inside one cluster (including
clusters with no U folder, which the plan would otherwise turn into a new folder).
For every part, the U leaf folders of the same coser are candidates; a small
explainable logistic model decides between ``identity``, ``auto``, ``confirm``,
``stay`` and ``new``.

Deterministic features per (part, candidate):
1. emb   pair score (median over part images of the mean of their top-3 cosines to the
         candidate's images) minus the size-bucket threshold (continuous, never the
         strong/weak verdict).
2. name  exact cleaned leaf-name match, shared running number and token overlap for
         the paths below the coser (case/full-width/traditional normalised; size tags,
         NO. numbers and generic words dropped).
3. date  share of part images whose real EXIF day is within +-1 day of a candidate day,
         minus the best other candidate's share.
4. size  share of part images matching a frequent candidate image size (or long side and
         aspect).
5. camera equality of a known make/model.

Calibration never leaks: (a) D/C parts with a verified identity partner, using only the
part images *without* a partner; (b) a seeded 20% holdout of every U leaf folder, with
the name features excluded. All negatives are other same-coser candidates (the hard
case), so a high embedding score without name or date support is not enough.
"""
from __future__ import annotations

import csv
import datetime as _dt
import json
import os
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass, field

import numpy as np

from .. import paths as P
from ..embed.base import EmbeddingSet
from ..tiers import C, D, Tiers, TierContext
from .affinity import (PAIR_BUCKETS, _bucket_of, _part_score, _valid_rows,
                       calibrate_pairs, coser_fn, folder_rng_seed, pair_row_scores)

RESOLVE_COLUMNS = ["source_folder", "cluster", "n", "cluster_target", "final_target",
                   "verdict", "prob", "second_target", "second_prob", "evidence"]
FEATURE_NAMES = ["emb_delta", "name_exact", "name_number", "name_overlap",
                 "date_relative", "size_share", "camera_eq"]
VERDICTS = ("identity", "auto", "confirm", "stay", "new")
GENERIC = {"cosplay", "photobook", "写真", "set", "video", "cos", "coser"}
SPLIT_RE = re.compile(r"[_\-\[\]\(\)【】+&\s/]+")
SIZE_TAG_RE = re.compile(r"\[[^\]]*\d+\s*[pPvV][^\]]*\]|\([^)]*\d+\s*[pPvV][^)]*\)")
NO_RE = re.compile(r"\bno\.\s*", re.I)
NUM_RE = re.compile(r"\d{2,4}")
MIN_LEAF_IMAGES = 5          # a U folder needs this many images to be a candidate


# ----------------------------------------------------------------------- text
def normalise_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", str(text)).casefold()
    try:
        import zhconv                                   # optional, pure python
        text = zhconv.convert(text, "zh-cn")
    except Exception:                                   # noqa: BLE001 - optional
        pass
    return text


def name_tokens(text: str) -> list[str]:
    text = normalise_text(text)
    text = SIZE_TAG_RE.sub(" ", text)
    text = NO_RE.sub(" ", text)
    text = re.sub(r"\b(?:mb|gb|kb)\b", " ", text)
    out = []
    for tok in SPLIT_RE.split(text):
        tok = tok.strip(".·,，、")
        if not tok or tok in GENERIC:
            continue
        if re.fullmatch(r"\d+(?:\.\d+)?(?:[pv]|mb|gb|kb)", tok):
            continue
        out.append(tok)
    return out


def leaf_clean(path: str) -> str:
    parts = P.parts(path)
    leaf = parts[-1] if parts else ""
    return " ".join(name_tokens(leaf))


def running_numbers(path: str) -> set[str]:
    parts = P.parts(path)
    leaf = parts[-1] if parts else ""
    return set(NUM_RE.findall(normalise_text(leaf)))


def overlap_score(a: list[str], b: list[str]) -> float:
    if not a or not b:
        return 0.0
    return len(set(a) & set(b)) / min(len(set(a)), len(set(b)))


def path_below_coser(folder: str, coser: str) -> str:
    parts = P.parts(folder)
    if parts and coser and parts[0].casefold() == coser.casefold():
        return "/".join(parts[1:])
    return folder


# ----------------------------------------------------------------------- image facts
def _real_day(f):
    if f is None or not (f.extra or {}).get("dt"):
        return None
    day = (f.taken or "")[:10]
    return day if len(day) == 10 else None


def _day_no(day: str) -> int:
    try:
        return _dt.date.fromisoformat(day).toordinal()
    except ValueError:
        return -10 ** 6


def _camera(f) -> str:
    return normalise_text((f.camera if f is not None else "") or
                          ((f.extra or {}).get("make") if f is not None else "") or "")


def _aspect(w: int, h: int) -> float:
    return (w / h) if w and h else 0.0


def _size_share(part_sizes, candidate_sizes) -> float:
    if not part_sizes or not candidate_sizes:
        return 0.0
    counts = Counter(candidate_sizes)
    frequent = {s for s, c in counts.items() if c >= 2 or len(candidate_sizes) <= 3}
    if not frequent:
        return 0.0
    long_freq = {(max(s), round(_aspect(*s), 3)) for s in frequent}
    hits = 0
    for size in part_sizes:
        if size in frequent:
            hits += 1
            continue
        ls, aspect = max(size), _aspect(*size)
        if any(lf == ls and abs(aspect - fa) <= 0.02 for lf, fa in long_freq):
            hits += 1
    return hits / len(part_sizes)


# ----------------------------------------------------------------------- folder meta
@dataclass
class FolderMeta:
    rels: list[str]
    coser: str
    tokens: list[str]
    leaf: str
    numbers: set[str] = field(default_factory=set)
    days: set[str] = field(default_factory=set)
    timestamps: list[_dt.datetime] = field(default_factory=list)
    sizes: list[tuple[int, int]] = field(default_factory=list)
    cameras: set[str] = field(default_factory=set)


def _real_timestamps(files) -> list[_dt.datetime]:
    """Real EXIF timestamps of a folder; empty when the folder looks batch-written."""
    if not files:
        return []
    texts = [f.taken for f in files if f is not None and (f.extra or {}).get("dt")
             and f.taken and len(f.taken) >= 19]
    if len(texts) < max(3, 0.8 * len(files)):
        return []
    from ..order import real_capture_times
    if not real_capture_times(texts):
        return []
    out = []
    for text in texts:
        try:
            out.append(_dt.datetime.strptime(text[:19], "%Y-%m-%d %H:%M:%S"))
        except ValueError:
            continue
    return out


def build_meta(cfg, emb, catalog, coser) -> dict[str, FolderMeta]:
    valid = _valid_rows(emb)
    folders: dict[str, list[str]] = defaultdict(list)
    for f in catalog.images():
        if f.rel in valid:
            folders[f.folder].append(f.rel)
    out = {}
    for folder, rels in folders.items():
        rels = sorted(rels)
        files = [catalog.get(r) for r in rels]
        c = coser(folder)
        ts = _real_timestamps(files)
        days = {t.date().isoformat() for t in ts}
        out[folder] = FolderMeta(
            rels=rels, coser=c, tokens=name_tokens(path_below_coser(folder, c)),
            leaf=leaf_clean(folder), numbers=running_numbers(folder),
            days=days, timestamps=ts,
            sizes=[(f.width, f.height) for f in files if f.width and f.height],
            cameras={_camera(f) for f in files if _camera(f)})
    return out


def leaf_candidates(meta: dict[str, FolderMeta], coser: str,
                    min_images: int = MIN_LEAF_IMAGES) -> list[str]:
    return sorted(f for f, m in meta.items()
                  if m.coser == coser and len(m.rels) >= min_images)


# ----------------------------------------------------------------------- featurizer
class Featurizer:
    def __init__(self, cfg, emb, catalog, tiers, group_of, pair_cal, meta):
        self.cfg, self.emb, self.catalog, self.tiers = cfg, emb, catalog, tiers
        self.group_of = group_of
        self.meta = meta
        self.group_code: dict[str, int] = {}
        self.thresholds = {b["bucket"]: b["threshold"] for b in pair_cal["buckets"]}
        self.fallback_threshold = min(self.thresholds.values()) if self.thresholds else 0.9
        self.group_members: dict[str, list[str]] = defaultdict(list)
        for r, g in group_of.items():
            self.group_members[g].append(r)
        # real timestamps per rel, and the day/folder rarity for each coser
        self.rel_ts: dict[str, _dt.datetime] = {}
        self.rarity: dict[str, Counter] = defaultdict(Counter)
        for folder, m in meta.items():
            for rel, ts in zip(m.rels, m.timestamps):
                self.rel_ts[rel] = ts
            if self.tiers.of(folder) == "U":
                for day in m.days:
                    self.rarity[m.coser][day] += 1
        self.bulk_source: set[str] = set()
        for folder, m in meta.items():
            if self.tiers.of(folder) not in (D, C) or len(m.timestamps) < 5:
                continue
            days = Counter(t.date().isoformat() for t in m.timestamps)
            if max(days.values()) >= 0.8 * len(m.timestamps):
                self.bulk_source.add(folder)       # a collection's single bulk-written day
        self._facts_cache: dict = {}

    # ------------------------------------------------------------- vectors / score
    def _vec(self, rels):
        rows = [self.emb.row(r) for r in rels]
        groups = [self.group_of.get(r, "\0" + r) for r in rels]
        return (np.asarray(self.emb.vectors[rows], np.float32),
                np.asarray([self.group_code.setdefault(g, len(self.group_code))
                            for g in groups], np.int64))

    def _target_rels(self, candidate: str, exclude=None) -> list[str]:
        return [r for r in self.meta[candidate].rels if r not in (exclude or ())]

    def emb_score(self, rels, candidate: str, exclude=None) -> float:
        s_vec, s_groups = self._vec(rels)
        t_vec, t_groups = self._vec(self._target_rels(candidate, exclude))
        if len(s_vec) == 0 or len(t_vec) == 0:
            return -1.0
        return _part_score(pair_row_scores(s_vec, s_groups, t_vec, t_groups))

    def threshold(self, n: int) -> float:
        return self.thresholds.get(_bucket_of(n) or PAIR_BUCKETS[0],
                                   self.fallback_threshold)

    # ------------------------------------------------------------- candidate facts
    def _facts(self, candidate: str, exclude=None) -> dict:
        key = (candidate, tuple(sorted(exclude or ())))
        if key not in self._facts_cache:
            rels = self._target_rels(candidate, exclude)
            files = [self.catalog.get(r) for r in rels]
            self._facts_cache[key] = {
                "days": {d for d in (_real_day(f) for f in files) if d},
                "timestamps": [self.rel_ts[r] for r in rels if r in self.rel_ts],
                "sizes": [(f.width, f.height) for f in files if f.width and f.height],
                "cameras": {_camera(f) for f in files if _camera(f)},
            }
        return self._facts_cache[key]

    # ------------------------------------------------------------- features
    def date_shares(self, rels, source_folder: str, coser: str, candidates,
                    exclude_map=None) -> dict[str, float]:
        """Specific date evidence: +-30 min window first, rare-day match second."""
        exclude_map = exclude_map or {}
        if source_folder in self.bulk_source:
            return {c: 0.0 for c in candidates}
        part_ts = [self.rel_ts.get(r) for r in rels]
        known = [t for t in part_ts if t is not None]
        if not known:
            return {c: 0.0 for c in candidates}
        rarity = self.rarity.get(coser, Counter())
        out = {}
        for cand in candidates:
            facts = self._facts(cand, exclude_map.get(cand))
            cand_ts = facts["timestamps"]
            window = 0
            if cand_ts:
                for t in known:
                    if any(abs((t - ct).total_seconds()) <= 1800 for ct in cand_ts):
                        window += 1
            day_weight = 0.0
            for t in known:
                day = t.date().isoformat()
                best = 0.0
                for cd in facts["days"]:
                    if abs(_day_no(day) - _day_no(cd)) <= 1:
                        n_folders = rarity.get(cd, 0)
                        if n_folders and n_folders <= 2:
                            best = max(best, 1.0 / n_folders)
                day_weight += best
            out[cand] = min(1.0, (window + 0.25 * day_weight) / len(part_ts))
        return out

    def identity_folders(self, rels) -> set[str]:
        out = set()
        for r in rels:
            g = self.group_of.get(r)
            if not g:
                continue
            for other in self.group_members.get(g, ()):
                if other != r:
                    out.add(P.parent(other))
        return out

    def features(self, rels, source_folder: str, coser: str, candidates,
                 include_name: bool = True, exclude_map=None) -> dict[str, dict]:
        exclude_map = exclude_map or {}
        src_tokens = name_tokens(path_below_coser(source_folder, coser)) if include_name else []
        src_leaf = leaf_clean(source_folder) if include_name else ""
        src_numbers = running_numbers(source_folder) if include_name else set()
        files = [self.catalog.get(r) for r in rels]
        sizes = [(f.width, f.height) for f in files if f.width and f.height]
        cams = {_camera(f) for f in files if _camera(f)}
        shares = self.date_shares(rels, source_folder, coser, candidates, exclude_map)
        out = {}
        for cand in candidates:
            m = self.meta[cand]
            facts = self._facts(cand, exclude_map.get(cand))
            others = [shares[c] for c in candidates if c != cand]
            best_other = max(others) if others else 0.0
            score = self.emb_score(rels, cand, exclude_map.get(cand))
            out[cand] = {
                "emb_delta": float(score - self.threshold(len(rels))),
                "name_exact": 1.0 if (include_name and src_leaf and src_leaf == m.leaf) else 0.0,
                "name_number": 1.0 if (include_name and (src_numbers & m.numbers)) else 0.0,
                "name_overlap": float(overlap_score(src_tokens, m.tokens)) if include_name else 0.0,
                "date_relative": float(shares[cand] - best_other),
                "date_share": float(shares[cand]),
                "size_share": float(_size_share(sizes, facts["sizes"])),
                "camera_eq": 1.0 if (cams and facts["cameras"] and cams & facts["cameras"]) else 0.0,
                "score": float(score),
            }
        return out


# ----------------------------------------------------------------------- candidates
def choose_candidates(meta, source_folder: str, coser: str, scores: dict[str, float],
                      pool: list[str], true_target: str | None = None,
                      use_name_evidence: bool = True, top: int = 10) -> list[str]:
    """Top-10 by embedding score plus any folder with name evidence (and the true target)."""
    ranked = sorted(pool, key=lambda f: (-scores.get(f, -2.0), f))[:top]
    keep = set(ranked)
    if true_target:
        keep.add(true_target)
    if use_name_evidence:
        src_leaf = leaf_clean(source_folder)
        src_numbers = running_numbers(source_folder)
        for f in pool:
            if f in keep:
                continue
            m = meta[f]
            if (src_leaf and src_leaf == m.leaf) or (src_numbers & m.numbers):
                keep.add(f)
    return sorted(keep)


def part_scores(fz: Featurizer, rels, candidates, exclude_map=None) -> dict[str, float]:
    exclude_map = exclude_map or {}
    return {c: fz.emb_score(rels, c, exclude_map.get(c)) for c in candidates}


# ----------------------------------------------------------------------- training
@dataclass
class TrainRows:
    X: list[list[float]] = field(default_factory=list)
    y: list[int] = field(default_factory=list)
    groups: list[str] = field(default_factory=list)
    kinds: list[str] = field(default_factory=list)


def _dc_parts(clustering, tiers, valid: set[str]) -> list[tuple[int, str, list[str]]]:
    cluster_folders: dict[int, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    for rel, c in clustering.assign.items():
        if c < 0 or rel not in valid:
            continue
        folder = P.parent(rel)
        if tiers.of(folder) in (D, C):
            cluster_folders[int(c)][folder].append(rel)
    out = []
    for cluster in sorted(cluster_folders):
        for folder in sorted(cluster_folders[cluster]):
            out.append((cluster, folder, sorted(cluster_folders[cluster][folder])))
    return out


def build_training(cfg, emb, catalog, tiers, groups, meta, fz, leaves: list[str],
                   clustering, seed: int = 0) -> tuple[TrainRows, dict]:
    tr = TrainRows()
    stats = Counter()
    valid = _valid_rows(emb)
    parts = _dc_parts(clustering, tiers, set(valid))
    leaf_set = set(leaves)
    # (a) identity parts (all of them): remove the partner photographs from the TARGET
    # side instead of skipping the part, so realistic D/C parts train the name features.
    for cluster, folder, rels in parts:
        m = meta.get(folder)
        if m is None:
            continue
        partners = [r for r in rels if groups.get(r)]
        if not partners:
            continue
        targets = Counter()
        exclude: dict[str, set[str]] = defaultdict(set)
        for r in partners:
            for other in fz.group_members.get(groups[r], ()):
                if other == r:
                    continue
                target_folder = P.parent(other)
                if target_folder in leaf_set:
                    targets[target_folder] += 1
                    exclude[target_folder].add(other)
        if not targets:
            continue
        target = max(targets.items(), key=lambda kv: (kv[1], kv[0]))[0]
        pool = [f for f in leaves if meta[f].coser == m.coser]
        if target not in pool:
            pool.append(target)
        scores = part_scores(fz, rels, pool, exclude_map=exclude)
        chosen = choose_candidates(meta, folder, m.coser, scores, pool, target)
        feats = fz.features(rels, folder, m.coser, chosen, exclude_map=exclude)
        for cand, feat in feats.items():
            tr.X.append([feat[k] for k in FEATURE_NAMES])
            tr.y.append(1 if cand == target else 0)
            tr.groups.append(f"part:{folder}#{cluster}")
            tr.kinds.append("identity")
        stats["identity_parts"] += 1
    # (b) 20% holdout of every U leaf folder as a pseudo-part, without name features
    for folder in leaves:
        m = meta[folder]
        if len(m.rels) < 5:
            continue
        rng = np.random.default_rng(folder_rng_seed(seed, "holdout|" + folder))
        perm = rng.permutation(len(m.rels))
        h = max(1, int(round(0.2 * len(m.rels))))
        held = sorted(m.rels[int(i)] for i in perm[:h])
        others = [f for f in leaves if f != folder and meta[f].coser == m.coser]
        if not others:
            continue
        pool = [folder] + others
        scores = part_scores(fz, held, pool)
        chosen = choose_candidates(meta, folder, m.coser, scores, pool, folder,
                                   use_name_evidence=False)
        feats = fz.features(held, folder, m.coser, chosen, include_name=False)
        for cand, feat in feats.items():
            tr.X.append([feat[k] for k in FEATURE_NAMES])
            tr.y.append(1 if cand == folder else 0)
            tr.groups.append("holdout:" + folder)
            tr.kinds.append("holdout")
        stats["holdout_parts"] += 1
    stats["rows"] = len(tr.y)
    stats["positives"] = int(sum(tr.y))
    return tr, dict(stats)


# ----------------------------------------------------------------------- model
def choose_cutoff(probs: np.ndarray, y: np.ndarray, target: float) -> float:
    order = np.argsort(-probs)
    ys = y[order]
    tp = fp = 0
    best = None
    best_prec, best_fallback = -1.0, 0.5
    for i, lab in enumerate(ys):
        tp += 1 if lab else 0
        fp += 0 if lab else 1
        prec = tp / (tp + fp)
        if prec > best_prec:
            best_prec, best_fallback = prec, float(probs[order[i]])
        if prec >= target:
            best = float(probs[order[i]])
    return float(best if best is not None else best_fallback)


def fit_model(train: TrainRows, target_precision: float):
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    X = np.asarray(train.X, np.float64)
    y = np.asarray(train.y, np.int64)
    groups = np.asarray(train.groups)
    kinds = np.asarray(train.kinds)
    cv = {"rows": int(len(y)), "positives": int(y.sum()), "folds": 0,
          "precision": 0.0, "recall": 0.0, "error": 1.0, "cutoff": 0.5,
          "target_reached": False, "identity": {}, "holdout": {}}
    n_groups = len(set(groups.tolist()))
    if n_groups >= 3 and len(set(y.tolist())) == 2:
        probs = np.zeros(len(y))
        for tr_idx, te_idx in GroupKFold(n_splits=min(5, n_groups)).split(X, y, groups):
            if len(set(y[tr_idx].tolist())) < 2:
                probs[te_idx] = float(y[tr_idx].mean())
                continue
            m = LogisticRegression(max_iter=2000, class_weight="balanced", C=1.0)
            m.fit(X[tr_idx], y[tr_idx])
            probs[te_idx] = m.predict_proba(X[te_idx])[:, 1]
            cv["folds"] += 1
        cutoff = choose_cutoff(probs, y, target_precision)
        for kind in ("identity", "holdout"):
            mask = kinds == kind
            if not mask.any():
                continue
            yk = y[mask]
            pred = probs[mask] >= cutoff
            tp = int((pred & (yk == 1)).sum())
            fp = int((pred & (yk == 0)).sum())
            prec = tp / (tp + fp) if tp + fp else 0.0
            rec = tp / max(int((yk == 1).sum()), 1)
            cv[kind] = {"rows": int(mask.sum()), "positives": int(yk.sum()),
                        "precision": round(prec, 4), "recall": round(rec, 4)}
        pred = probs >= cutoff
        tp = int((pred & (y == 1)).sum())
        fp = int((pred & (y == 0)).sum())
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / max(int((y == 1).sum()), 1)
        cv.update({"precision": round(prec, 4), "recall": round(rec, 4),
                   "error": round(1 - prec, 4), "cutoff": round(cutoff, 4),
                   "target_reached": bool(prec >= target_precision)})
    else:
        cutoff = 0.5
    model = LogisticRegression(max_iter=2000, class_weight="balanced", C=1.0)
    model.fit(X, y)
    coef = {name: round(float(c), 4) for name, c in zip(FEATURE_NAMES, model.coef_[0])}
    return model, cv, coef, cutoff


def predict_one(model, feat: dict) -> float:
    x = np.asarray([[feat[k] for k in FEATURE_NAMES]], np.float64)
    return float(model.predict_proba(x)[0, 1])


# ----------------------------------------------------------------------- decision
def _evidence(feat: dict | None) -> str:
    if not feat:
        return ""
    bits = [f"emb {feat['score']:.3f} thr {feat['score'] - feat['emb_delta']:.3f} "
            f"({feat['emb_delta']:+.3f})"]
    if feat["name_exact"]:
        bits.append("leaf=")
    if feat["name_number"]:
        bits.append("no.")
    if feat["name_overlap"]:
        bits.append(f"tokens {feat['name_overlap']:.2f}")
    if feat["date_share"]:
        bits.append(f"dates {feat['date_share']:.2f}")
    if feat["size_share"]:
        bits.append(f"size {feat['size_share']:.2f}")
    if feat["camera_eq"]:
        bits.append("camera=")
    return ", ".join(bits)


def resolve_parts(cfg, emb, catalog, tiers, groups, clustering, meta, fz, leaves,
                  model, cutoff, margin_min=0.05) -> list[dict]:
    valid = _valid_rows(emb)
    parts = _dc_parts(clustering, tiers, set(valid))
    # cluster -> U folders (for what the clustering said)
    cluster_u: dict[int, Counter] = defaultdict(Counter)
    for rel, c in clustering.assign.items():
        if c < 0 or rel not in valid:
            continue
        folder = P.parent(rel)
        if tiers.of(folder) == "U":
            cluster_u[int(c)][folder] += 1
    rows = []
    for cluster, folder, rels in parts:
        m = meta.get(folder)
        cluster_target = ""
        if cluster_u.get(cluster):
            cluster_target = max(cluster_u[cluster].items(), key=lambda kv: (kv[1], kv[0]))[0]
        row = {"source_folder": folder, "cluster": cluster, "n": len(rels),
               "cluster_target": cluster_target, "final_target": "", "verdict": "stay",
               "prob": 0.0, "second_target": "", "second_prob": 0.0, "evidence": ""}
        if m is None:
            rows.append(row)
            continue
        pool = [f for f in leaves if meta[f].coser == m.coser and f != folder]
        if not pool:
            row["verdict"] = "new" if not cluster_target else "stay"
            row["final_target"] = "" if not cluster_target else cluster_target
            row["evidence"] = "no same-coser candidate"
            rows.append(row)
            continue
        scores = part_scores(fz, rels, pool)
        chosen = choose_candidates(meta, folder, m.coser, scores, pool)
        feats = fz.features(rels, folder, m.coser, chosen)
        probs = {c: predict_one(model, feats[c]) for c in chosen}
        identity = fz.identity_folders(rels) & set(chosen)
        passing = [c for c in chosen if feats[c]["emb_delta"] >= 0]
        n = len(rels)
        ranked_all = sorted(probs.items(), key=lambda kv: (-kv[1], kv[0]))
        if identity:                                   # identity beats everything
            target = sorted(identity, key=lambda f: (-probs.get(f, 0.0), f))[0]
            verdict, feat = "identity", feats[target]
            p1 = probs.get(target, 0.0)
            second = next((c for c, _ in ranked_all if c != target), "")
            p2 = probs.get(second, 0.0) if second else 0.0
        elif passing:
            ranked = sorted((c for c in passing if c in probs),
                            key=lambda c: (-probs[c], c))
            best = ranked[0]
            p1 = probs[best]
            rest = [c for c in ranked[1:]] or [c for c, _ in ranked_all if c != best]
            second = rest[0] if rest else ""
            p2 = probs.get(second, 0.0) if second else 0.0
            clear = len(ranked) == 1 or (p1 - p2) >= margin_min
            feat = feats[best]
            # The embedding is necessary; for the owner's measured error profile a
            # name anchor is also required before moving without review (a high score
            # on costume-alike sets of one coser is not enough).
            name_any = bool(feat["name_exact"] or feat["name_number"]
                            or feat["name_overlap"] >= 0.5)
            if p1 >= cutoff and clear and name_any:
                verdict, target = "auto", best
            elif p1 >= 0.80:
                verdict, target = "confirm", best
            elif not cluster_target:
                verdict, target, feat = "new", "", feat
            else:
                verdict, target, feat = "stay", cluster_target, feat
        else:                                          # no candidate passes the embedding
            best, p1 = ranked_all[0]
            second = ranked_all[1][0] if len(ranked_all) > 1 else ""
            p2 = ranked_all[1][1] if len(ranked_all) > 1 else 0.0
            feat = feats[best]
            name_any = bool(feat["name_exact"] or feat["name_number"]
                            or feat["name_overlap"] >= 0.5)
            if name_any and p1 >= 0.80:
                verdict, target = "confirm", best
            elif not cluster_target:
                verdict, target = "new", ""
            else:
                verdict, target = "stay", cluster_target
        row.update({"final_target": target, "verdict": verdict,
                    "prob": round(float(p1), 4),
                    "second_target": second, "second_prob": round(float(p2), 4),
                    "evidence": _evidence(feat)})
        rows.append(row)
    return rows


# ----------------------------------------------------------------------- build
def build_resolve(cfg, emb, catalog, photo_groups=None, clustering_name="final3",
                  precision=0.97, margin=0.05, pair_fpr=0.01, seed=0,
                  clustering=None, spotcheck_exclude=None) -> dict:
    from .constraints import load_photo_groups, owner_leaf_folders
    from .base import Clustering
    tiers = Tiers(cfg, TierContext.load(cfg, catalog))
    groups = dict(photo_groups if photo_groups is not None
                  else load_photo_groups(cfg, catalog))
    coser = coser_fn(cfg, catalog, tiers)
    meta = build_meta(cfg, emb, catalog, coser)
    leaf_folders = owner_leaf_folders(cfg, catalog)
    leaves = [f for f in meta if f in leaf_folders and len(meta[f].rels) >= MIN_LEAF_IMAGES]
    pair_cal = calibrate_pairs(cfg, emb, catalog, tiers, coser, groups,
                               fpr=pair_fpr, seed=seed, min_images=8)
    fz = Featurizer(cfg, emb, catalog, tiers, groups, pair_cal, meta)
    if clustering is None:
        clustering = Clustering.load(Clustering.dir_for(cfg, clustering_name))
    train, stats = build_training(cfg, emb, catalog, tiers, groups, meta, fz, leaves,
                                  clustering, seed=seed)
    model, cv, coef, cutoff = fit_model(train, precision)
    rows = resolve_parts(cfg, emb, catalog, tiers, groups, clustering, meta, fz,
                         leaves, model, cutoff, margin_min=margin)
    counts = {v: {"rows": 0, "images": 0} for v in VERDICTS}
    for r in rows:
        counts[r["verdict"]]["rows"] += 1
        counts[r["verdict"]]["images"] += r["n"]
    changed = sum(1 for r in rows if r["final_target"] != r["cluster_target"])
    result = {"rows": rows, "training": stats, "cv": cv, "coefficients": coef,
              "precision": precision, "cutoff": cv["cutoff"], "margin": margin,
              "counts": counts, "changed": changed,
              "embeddings": emb.meta.get("name", ""),
              "clustering": clustering_name, "feature_names": FEATURE_NAMES}
    result["spotcheck"] = spotcheck_rows(rows, seed=seed,
                                         exclude_parts=spotcheck_exclude)
    return result


def spotcheck_rows(rows: list[dict], seed: int = 0, n: int = 30,
                   exclude_parts=None) -> list[dict]:
    rng = np.random.default_rng(seed)
    exclude = set(exclude_parts or ())
    auto = [r for r in rows if r["verdict"] == "auto"
            and (r["source_folder"], r["cluster"]) not in exclude]
    different = [r for r in auto if r["final_target"] != r["cluster_target"]]
    out = []
    for tag, pool in (("auto_different", different), ("auto_random", auto)):
        if not pool:
            continue
        pick = pool if len(pool) <= n else [pool[int(i)] for i in
                                            np.sort(rng.choice(len(pool), size=n, replace=False))]
        out.extend({**r, "sample": tag} for r in pick)
    return out


# ----------------------------------------------------------------------- outputs
def write_resolve(result: dict, folder: str) -> list[str]:
    os.makedirs(folder, exist_ok=True)
    files = []
    rp = os.path.join(folder, "resolve.csv")
    with open(rp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=RESOLVE_COLUMNS, extrasaction="ignore")
        w.writeheader()
        w.writerows(result["rows"])
    files.append(rp)
    sp = os.path.join(folder, "spotcheck.csv")
    with open(sp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=RESOLVE_COLUMNS + ["sample"], extrasaction="ignore")
        w.writeheader()
        w.writerows(result["spotcheck"])
    files.append(sp)
    cp = os.path.join(folder, "calibration.json")
    with open(cp, "w", encoding="utf-8") as f:
        json.dump({k: result[k] for k in ("precision", "cutoff", "margin", "cv",
                                          "coefficients", "training", "counts",
                                          "changed", "embeddings", "clustering",
                                          "feature_names")},
                  f, ensure_ascii=False, indent=1)
    files.append(cp)
    return files


def summary_text(result: dict, examples=()) -> str:
    counts, cv = result["counts"], result["cv"]
    lines = [
        f"resolve {result['clustering']} ({result['embeddings']}): "
        f"{len(result['rows'])} D/C parts; {result['changed']} get a final_target "
        f"different from cluster_target",
        f"model: cutoff {result['cutoff']:.4f} for precision target "
        f"{result['precision']:.0%}; cv precision {cv['precision']:.3f}, recall "
        f"{cv['recall']:.3f}, estimated auto error {cv['error']:.3f} "
        f"({cv['rows']} rows, folds {cv['folds']})",
        "cv by kind: identity "
        f"{cv.get('identity', {}).get('rows', 0)} rows, precision "
        f"{cv.get('identity', {}).get('precision', 0):.3f}, recall "
        f"{cv.get('identity', {}).get('recall', 0):.3f}; holdout "
        f"{cv.get('holdout', {}).get('rows', 0)} rows, precision "
        f"{cv.get('holdout', {}).get('precision', 0):.3f}, recall "
        f"{cv.get('holdout', {}).get('recall', 0):.3f}",
        "verdicts: " + "  ".join(
            f"{v} {counts[v]['rows']} rows/{counts[v]['images']} images"
            for v in VERDICTS),
    ]
    for cluster, label in examples:
        sel = [r for r in result["rows"] if r["cluster"] == cluster]
        lines.append(f"cluster {cluster} ({label}): " + "; ".join(
            f"n={r['n']} verdict={r['verdict']} target={r['final_target'] or '(new)'} "
            f"p={r['prob']:.3f} [{r['evidence']}]" for r in sel))
    return "\n".join(lines)
