"""Rule-based resolver v4 for the D/C folder parts the clustering cannot place.

A *part* is the images of one D/C folder inside one cluster (including clusters with no
U folder). Candidates are the U leaf folders of the same coser. Rules (measurement in
brackets):

R1a exact cleaned leaf   leaf equal after stripping NO.xxx, leading number, size tags and
                         brackets, with >= 1 distinctive token; emb_delta >= -0.02.
R1b explicit set number  identical explicit set number (NO.xxx, leading 3-digit or
                         -\\d{3}-); emb_delta >= -0.02.
R2 name tokens           rarity-weighted token overlap >= 0.5, emb_delta >= 0, and the
                         target is the best embedding candidate among the matching ones
                         with margin >= 0.02 over the next matching one.
R3 shoot time            emb_delta >= 0, top embedding candidate with margin >= 0.02, and
                         >= 50% of the real capture times within +-30 min of the target.
R4 embedding only        strict embedding delta (same-coser FPR 0.1% threshold) >= 0 and
                         margin >= 0.03.
Else stay; identity and new are handled as before.

(1) calibration measures every rule on sampled leave-out identity parts: for each D/C
part with a verified partner, seeded samples of k in {1,2,3,5,8} images (2 repeats each)
remove only those sampled images' own partners from the targets; the rest of the set
stays as other photographs, so nothing leaks. (b) the seeded 20% U holdout is a secondary
check for R3/R4. Bands: >= 95% precision with >= 20 decisions -> auto; 80-95% -> confirm;
below -> stay. (2) external labels are never used for tuning.
"""
from __future__ import annotations

import csv
import datetime as _dt
import json
import math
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
MISFIRE_COLUMNS = ["rule", "trial", "source_folder", "cluster", "n", "chosen", "true",
                   "evidence"]
RULES = ("R1a", "R1b", "R2", "R3", "R4")
VERDICTS = ("identity", "auto", "confirm", "stay", "new")
GENERIC = {"cosplay", "photobook", "写真", "set", "video", "cos", "coser"}
SPLIT_RE = re.compile(r"[_\-\[\]\(\)【】+&\s/]+")
SIZE_TAG_RE = re.compile(r"\[[^\]]*\d+\s*[pPvV][^\]]*\]|\([^)]*\d+\s*[pPvV][^)]*\)")
BRACKET_RE = re.compile(r"\[[^\]]*\]|\([^)]*\)|【[^】]*】")
NO_RE = re.compile(r"\bno\.\s*(\d{2,4})", re.I)
NUM_RE = re.compile(r"\d{2,4}")
MIN_LEAF_IMAGES = 5
AUTO_MIN_DECISIONS = 20
AUTO_MIN_PRECISION = 0.95
CONFIRM_MIN_PRECISION = 0.80
WINDOW_SECONDS = 1800
MAX_MISFIRES = 5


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
    text = re.sub(r"\bno\.\s*\d{2,4}", " ", text)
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


def _strip_decorations(leaf: str) -> str:
    text = normalise_text(leaf)
    text = SIZE_TAG_RE.sub(" ", text)
    text = BRACKET_RE.sub(" ", text)
    text = re.sub(r"\bno\.\s*\d{2,4}", " ", text)
    text = re.sub(r"^\s*\d{2,4}[\s\-_]+", " ", text)
    return text


def leaf_clean(path: str) -> str:
    parts = P.parts(path)
    leaf = parts[-1] if parts else ""
    return " ".join(name_tokens(_strip_decorations(leaf)))


def running_numbers(path: str) -> set[str]:
    """Explicit set numbers only: NO.xxx, leading 3 digits, or -xxx- in the leaf."""
    parts = P.parts(path)
    raw = normalise_text(parts[-1] if parts else "")
    clean = SIZE_TAG_RE.sub(" ", raw)
    clean = BRACKET_RE.sub(" ", clean)
    nums: set[str] = set()
    for m in re.finditer(r"\bno\.\s*(\d{2,4})", raw, re.I):
        nums.add(m.group(1))
    m = re.match(r"^\s*(\d{3})[\s\-_]", clean)
    if m:
        nums.add(m.group(1))
    for m in re.finditer(r"-(\d{3})-", clean):
        nums.add(m.group(1))
    return {n for n in nums if not re.fullmatch(r"(?:19|20)\d{2}", n)}


def overlap_score(a: list[str], b: list[str]) -> float:
    """Plain overlap coefficient (kept for callers that do not have coser weights)."""
    if not a or not b:
        return 0.0
    sa, sb = set(a), set(b)
    return len(sa & sb) / min(len(sa), len(sb))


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
    if f is None:
        return ""
    return normalise_text(f.camera or ((f.extra or {}).get("make") or "") or "")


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


def _real_timestamps(files) -> list[_dt.datetime]:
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
        out[folder] = FolderMeta(
            rels=rels, coser=c, tokens=name_tokens(path_below_coser(folder, c)),
            leaf=leaf_clean(folder), numbers=running_numbers(folder),
            days={t.date().isoformat() for t in ts}, timestamps=ts,
            sizes=[(f.width, f.height) for f in files if f.width and f.height],
            cameras={_camera(f) for f in files if _camera(f)})
    return out


# ----------------------------------------------------------------------- featurizer
class Featurizer:
    def __init__(self, cfg, emb, catalog, tiers, group_of, pair_cal, strict_cal, meta,
                 leaves: list[str]):
        self.cfg, self.emb, self.catalog, self.tiers = cfg, emb, catalog, tiers
        self.group_of = group_of
        self.meta = meta
        self.leaves = leaves
        self.group_code: dict[str, int] = {}
        self.thresholds = {b["bucket"]: b["threshold"] for b in pair_cal["buckets"]}
        self.strict_thresholds = {b["bucket"]: b["threshold"]
                                  for b in (strict_cal or {}).get("buckets", [])}
        self.fallback_threshold = min(self.thresholds.values()) if self.thresholds else 0.9
        self.fallback_strict = (max(self.strict_thresholds.values())
                                if self.strict_thresholds else 1.0)
        self.group_members: dict[str, list[str]] = defaultdict(list)
        for r, g in group_of.items():
            self.group_members[g].append(r)
        self.rel_ts: dict[str, _dt.datetime] = {}
        for folder, m in meta.items():
            for rel, ts in zip(m.rels, m.timestamps):
                self.rel_ts[rel] = ts
        # coser name aliases and rarity of tokens inside the coser's U leaf folders
        self.coser_tokens: dict[str, set[str]] = {}
        self.df: dict[str, Counter] = defaultdict(Counter)
        self.N: Counter = Counter()
        for folder in leaves:
            coser = meta[folder].coser
            self.N[coser] += 1
            for tok in set(self._tokens(folder, coser)):
                self.df[coser][tok] += 1
        for coser in self.N:
            self.coser_tokens[coser] = set(name_tokens(coser))
        self.rarity: dict[str, Counter] = defaultdict(Counter)
        for folder, m in meta.items():
            if self.tiers.of(folder) == "U":
                for day in m.days:
                    self.rarity[m.coser][day] += 1
        self.bulk_source: set[str] = set()
        for folder, m in meta.items():
            if self.tiers.of(folder) not in (D, C) or len(m.timestamps) < 5:
                continue
            days = Counter(t.date().isoformat() for t in m.timestamps)
            if max(days.values()) >= 0.8 * len(m.timestamps):
                self.bulk_source.add(folder)
        self._facts_cache: dict = {}

    # ------------------------------------------------------------- tokens
    def _tokens(self, folder: str, coser: str) -> list[str]:
        drop = self.coser_tokens.get(coser, set())
        return [t for t in name_tokens(path_below_coser(folder, coser)) if t not in drop]

    def _leaf_tokens(self, folder: str, coser: str) -> list[str]:
        parts = P.parts(folder)
        leaf = " ".join(name_tokens(_strip_decorations(parts[-1] if parts else "")))
        drop = self.coser_tokens.get(coser, set())
        return [t for t in leaf.split() if t not in drop]

    def token_weight(self, coser: str, tok: str) -> float:
        df = self.df[coser].get(tok, 0)
        n = self.N.get(coser, 0)
        if not df or df > 3 or n <= df:
            return 0.0
        return math.log(n / df)

    def weighted_overlap(self, source_folder: str, candidate: str, coser: str) -> float:
        src = self._tokens(source_folder, coser)
        cand = self._tokens(candidate, coser)
        if not src or not cand:
            return 0.0
        shared = set(src) & set(cand)
        numerator = sum(self.token_weight(coser, tok) for tok in shared)
        denominator = sum(self.token_weight(coser, tok) for tok in src)
        if denominator <= 0:
            return 0.0
        return numerator / denominator

    def exact_leaf(self, source_folder: str, candidate: str, coser: str) -> bool:
        a = tuple(self._leaf_tokens(source_folder, coser))
        b = tuple(self._leaf_tokens(candidate, coser))
        if not a or a != b:
            return False
        return any(self.token_weight(coser, tok) > 0 for tok in a)

    # ------------------------------------------------------------- vectors / facts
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
        return self.thresholds.get(_bucket_of(n) or PAIR_BUCKETS[0], self.fallback_threshold)

    def strict_threshold(self, n: int) -> float:
        return self.strict_thresholds.get(_bucket_of(n) or PAIR_BUCKETS[0],
                                          self.fallback_strict)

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

    def date_shares(self, rels, source_folder: str, coser: str, candidates,
                    exclude_map=None) -> dict[str, tuple[float, float]]:
        exclude_map = exclude_map or {}
        if source_folder in self.bulk_source:
            return {c: (0.0, 0.0) for c in candidates}
        part_ts = [self.rel_ts.get(r) for r in rels]
        known = [t for t in part_ts if t is not None]
        if not known:
            return {c: (0.0, 0.0) for c in candidates}
        rarity = self.rarity.get(coser, Counter())
        out = {}
        for cand in candidates:
            facts = self._facts(cand, exclude_map.get(cand))
            cand_ts = facts["timestamps"]
            window = 0
            if cand_ts:
                for t in known:
                    if any(abs((t - ct).total_seconds()) <= WINDOW_SECONDS for ct in cand_ts):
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
            total = len(part_ts)
            out[cand] = (min(1.0, (window + 0.25 * day_weight) / total), window / total)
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
        src_numbers = running_numbers(source_folder) if include_name else set()
        files = [self.catalog.get(r) for r in rels]
        sizes = [(f.width, f.height) for f in files if f.width and f.height]
        cams = {_camera(f) for f in files if _camera(f)}
        shares = self.date_shares(rels, source_folder, coser, candidates, exclude_map)
        out = {}
        for cand in candidates:
            facts = self._facts(cand, exclude_map.get(cand))
            share, window = shares[cand]
            others = [shares[c][0] for c in candidates if c != cand]
            best_other = max(others) if others else 0.0
            score = self.emb_score(rels, cand, exclude_map.get(cand))
            thr = self.threshold(len(rels))
            out[cand] = {
                "emb_delta": float(score - thr),
                "emb_delta_strict": float(score - self.strict_threshold(len(rels))),
                "name_exact": 1.0 if (include_name and self.exact_leaf(
                    source_folder, cand, coser)) else 0.0,
                "name_number": 1.0 if (include_name and (src_numbers & self.meta[cand].numbers)) else 0.0,
                "name_overlap": float(self.weighted_overlap(source_folder, cand, coser))
                if include_name else 0.0,
                "date_relative": float(share - best_other),
                "date_share": float(share),
                "window_share": float(window),
                "size_share": float(_size_share(sizes, facts["sizes"])),
                "camera_eq": 1.0 if (cams and facts["cameras"] and cams & facts["cameras"]) else 0.0,
                "score": float(score),
                "threshold": float(thr),
            }
        return out


# ----------------------------------------------------------------------- candidates
def choose_candidates(meta, source_folder: str, coser: str, scores: dict[str, float],
                      pool: list[str], true_target: str | None = None,
                      use_name_evidence: bool = True, top: int = 10) -> list[str]:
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


def _chosen_with_features(fz, folder, coser, rels, exclude_map=None):
    pool = [f for f in fz.leaves if fz.meta[f].coser == coser and f != folder]
    if not pool:
        return [], {}
    scores = part_scores(fz, rels, pool, exclude_map)
    chosen = choose_candidates(fz.meta, folder, coser, scores, pool)
    feats = fz.features(rels, folder, coser, chosen, exclude_map=exclude_map)
    return chosen, feats


# ----------------------------------------------------------------------- rules
def rule_fire(feats: dict[str, dict], n: int) -> list[dict]:
    if not feats:
        return []
    ranked = sorted(feats.items(), key=lambda kv: (-kv[1]["score"], kv[0]))
    top_c, top = ranked[0]
    second_score = ranked[1][1]["score"] if len(ranked) > 1 else -2.0
    margin = top["score"] - second_score
    fired = []
    exact = [(c, f) for c, f in feats.items() if f["name_exact"] and f["emb_delta"] >= -0.02]
    if exact:
        best = max(exact, key=lambda cf: (cf[1]["score"], cf[0]))
        fired.append({"rule": "R1a", "target": best[0], "feat": best[1]})
    numbers = [(c, f) for c, f in feats.items()
               if f["name_number"] and f["emb_delta"] >= -0.02]
    if numbers:
        best = max(numbers, key=lambda cf: (cf[1]["score"], cf[0]))
        fired.append({"rule": "R1b", "target": best[0], "feat": best[1]})
    tokens = sorted([(c, f) for c, f in feats.items()
                     if f["name_overlap"] >= 0.5 and f["emb_delta"] >= 0],
                    key=lambda cf: (-cf[1]["score"], cf[0]))
    if tokens:
        token_margin = (tokens[0][1]["score"] - tokens[1][1]["score"]
                        if len(tokens) > 1 else 2.0)
        if token_margin >= 0.02:
            fired.append({"rule": "R2", "target": tokens[0][0], "feat": tokens[0][1]})
    if top["emb_delta"] >= 0 and margin >= 0.02 and top["window_share"] >= 0.5:
        fired.append({"rule": "R3", "target": top_c, "feat": top})
    if top["emb_delta_strict"] >= 0 and margin >= 0.03:
        fired.append({"rule": "R4", "target": top_c, "feat": top})
    return fired


def _name_anchor(feat: dict) -> bool:
    return bool(feat.get("name_exact") or feat.get("name_number")
                or feat.get("name_overlap", 0.0) >= 0.5)


def _empty_stats() -> dict:
    return {r: {"closed": {"n": 0, "correct": 0},
                "open": {"n": 0},
                "by_k": {k: {"n": 0, "correct": 0} for k in (1, 2, 3, 5, 8)},
                "b_closed": {"n": 0, "correct": 0},
                "b_open": {"n": 0}} for r in RULES}


def _run_rules(fz, source_folder, coser, rels, pool, exclude, true_target=None,
               include_name=True):
    scores = part_scores(fz, rels, pool, exclude)
    chosen = choose_candidates(fz.meta, source_folder, coser, scores, pool, true_target)
    feats = fz.features(rels, source_folder, coser, chosen, exclude_map=exclude,
                        include_name=include_name)
    return rule_fire(feats, len(rels)), feats


def _record_misfire(misfires, rule, trial, folder, cluster, n, chosen, true, feat):
    if len([x for x in misfires if x["rule"] == rule]) >= MAX_MISFIRES:
        return
    misfires.append({"rule": rule, "trial": trial, "source_folder": folder,
                     "cluster": cluster, "n": n, "chosen": chosen, "true": true,
                     "evidence": _rule_detail(rule, feat, chosen)})


def measure_rules(fz, tiers, groups, meta, leaves: list[str], clustering,
                  seed: int = 0) -> tuple[dict, list[dict], dict]:
    """(a') sampled leave-out identity parts + open-set trial, (b) U holdout."""
    stats = _empty_stats()
    misfires: list[dict] = []
    valid = _valid_rows(fz.emb)
    leaf_set = set(leaves)
    parts = _dc_parts(clustering, tiers, set(valid))
    identity_parts = 0
    for cluster, folder, rels in parts:
        m = meta.get(folder)
        if m is None:
            continue
        partners = [r for r in rels if groups.get(r)]
        if not partners:
            continue
        targets = Counter()
        for r in partners:
            for other in fz.group_members.get(groups[r], ()):
                if other != r and P.parent(other) in leaf_set:
                    targets[P.parent(other)] += 1
        if not targets:
            continue
        true_target = max(targets.items(), key=lambda kv: (kv[1], kv[0]))[0]
        identity_parts += 1
        base_pool = [f for f in leaves if meta[f].coser == m.coser and f != folder]
        if not base_pool:
            continue
        for k in (1, 2, 3, 5, 8):
            if k >= len(rels):
                continue
            for rep in range(2):
                rng = np.random.default_rng(
                    folder_rng_seed(seed, f"a|{folder}|{cluster}|{k}|{rep}"))
                idx = np.sort(rng.choice(len(rels), size=k, replace=False))
                sample = [rels[int(i)] for i in idx]
                exclude: dict[str, set[str]] = defaultdict(set)
                for r in sample:
                    g = groups.get(r)
                    if not g:
                        continue
                    for other in fz.group_members.get(g, ()):
                        if other != r and P.parent(other) in leaf_set:
                            exclude[P.parent(other)].add(other)
                closed, feats = _run_rules(fz, folder, m.coser, sample, base_pool,
                                           exclude, true_target)
                if true_target in feats:
                    for fire in closed:
                        rule = fire["rule"]
                        bucket = stats[rule]["closed"]
                        bucket["n"] += 1
                        ok = fire["target"] == true_target
                        bucket["correct"] += 1 if ok else 0
                        kb = stats[rule]["by_k"][k]
                        kb["n"] += 1
                        kb["correct"] += 1 if ok else 0
                        if not ok:
                            _record_misfire(misfires, rule, "closed", folder, cluster,
                                            len(sample), fire["target"], true_target,
                                            fire["feat"])
                open_pool = [f for f in base_pool if f != true_target]
                if open_pool:
                    opened, _ = _run_rules(fz, folder, m.coser, sample, open_pool,
                                           exclude, None)
                    for fire in opened:
                        stats[fire["rule"]]["open"]["n"] += 1
                        _record_misfire(misfires, fire["rule"], "open", folder, cluster,
                                        len(sample), fire["target"], true_target,
                                        fire["feat"])
    holdout_parts = 0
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
        closed, feats = _run_rules(fz, folder, m.coser, held, [folder] + others,
                                   {}, folder, include_name=False)
        if folder in feats:
            for fire in closed:
                bucket = stats[fire["rule"]]["b_closed"]
                bucket["n"] += 1
                bucket["correct"] += 1 if fire["target"] == folder else 0
        opened, _ = _run_rules(fz, folder, m.coser, held, others, {}, None,
                               include_name=False)
        for fire in opened:
            stats[fire["rule"]]["b_open"]["n"] += 1
        holdout_parts += 1
    stats["_parts"] = {"identity": identity_parts, "holdout": holdout_parts}
    return stats, misfires, {}


def rule_bands(stats: dict) -> dict[str, dict]:
    bands = {}
    for rule in RULES:
        closed, opn = stats[rule]["closed"], stats[rule]["open"]
        tp = closed["correct"]
        fp_closed = closed["n"] - closed["correct"]
        fp_open = opn["n"]
        total = tp + fp_closed + fp_open
        precision = round(tp / total, 4) if total else 0.0
        if closed["n"] >= AUTO_MIN_DECISIONS and precision >= AUTO_MIN_PRECISION:
            band = "auto"
        elif total >= 5 and precision >= CONFIRM_MIN_PRECISION:
            band = "confirm"
        else:
            band = "stay"
        bands[rule] = {"band": band, "n": closed["n"], "correct": tp,
                       "open": fp_open, "total": total, "precision": precision,
                       "closed_precision": round(tp / closed["n"], 4) if closed["n"] else 0.0,
                       "open_rate": round(fp_open / (closed["n"] + fp_open), 4)
                       if closed["n"] + fp_open else 0.0}
    return bands


# ----------------------------------------------------------------------- decision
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


def _rule_detail(rule: str, feat: dict, target: str) -> str:
    bits = [rule]
    if feat.get("name_exact"):
        bits.append("leaf=")
    if feat.get("name_number"):
        bits.append("no.")
    if feat.get("name_overlap"):
        bits.append(f"tokens {feat['name_overlap']:.2f}")
    if feat.get("window_share"):
        bits.append(f"win30 {feat['window_share']:.2f}")
    if feat.get("date_share"):
        bits.append(f"dates {feat['date_share']:.2f}")
    if feat.get("size_share"):
        bits.append(f"size {feat['size_share']:.2f}")
    bits.append(f"emb {feat['score']:.3f} thr {feat.get('threshold', 0):.3f} "
                f"({feat['emb_delta']:+.3f})")
    return " ".join(bits)


def _strong_anchor(feat: dict) -> bool:
    """Auto for the time/embedding rules needs an exact leaf or an explicit set number
    (token overlap alone lets same-character/different-outfit folders through)."""
    return bool(feat.get("name_exact") or feat.get("name_number"))


def _decide(fired: list[dict], bands: dict[str, dict], guard: bool) -> tuple:
    qualifying = [f for f in fired if bands[f["rule"]]["band"] in ("auto", "confirm")]
    if not qualifying:
        return None
    order = {r: i for i, r in enumerate(RULES)}
    best = sorted(qualifying, key=lambda f: (0 if bands[f["rule"]]["band"] == "auto" else 1,
                                             order[f["rule"]]))[0]
    verdict = bands[best["rule"]]["band"]
    if guard and verdict == "auto" and not _strong_anchor(best["feat"]):
        verdict = "confirm"
    evidence = _rule_detail(best["rule"], best["feat"], best["target"])
    others = [f for f in qualifying if f["target"] != best["target"]]
    if others:
        verdict = "confirm"
        evidence += " vs " + " vs ".join(f"{f['rule']}->{f['target']}" for f in others)
    second = others[0] if others else None
    p1 = float(bands[best["rule"]]["precision"])
    p2 = float(bands[second["rule"]]["precision"]) if second else 0.0
    return (verdict, best["target"], p1, p2,
            second["target"] if second else "", evidence, best["rule"])


def resolve_parts(cfg, emb, catalog, tiers, groups, clustering, meta, fz, leaves,
                  bands, guard: bool) -> list[dict]:
    valid = _valid_rows(emb)
    parts = _dc_parts(clustering, tiers, set(valid))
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
               "prob": 0.0, "second_target": "", "second_prob": 0.0, "evidence": "",
               "rule": ""}
        if m is None:
            rows.append(row)
            continue
        linked_rels: list[str] = []
        linked_targets: Counter = Counter()
        for r in rels:
            g = groups.get(r)
            if not g:
                continue
            hit = False
            for other in fz.group_members.get(g, ()):
                if other != r and P.parent(other) in set(leaves):
                    hit = True
                    linked_targets[P.parent(other)] += 1
            if hit:
                linked_rels.append(r)
        if linked_rels:
            target = max(linked_targets.items(), key=lambda kv: (kv[1], kv[0]))[0]
            share = len(linked_rels) / len(rels)
            linked_tag = f"linked {len(linked_rels)}/{len(rels)}"
            if share >= 0.5:
                row.update({"final_target": target, "verdict": "auto",
                            "rule": "linked", "evidence": linked_tag})
                rows.append(row)
                continue
            if share >= 0.2:
                pool = [f for f in leaves if meta[f].coser == m.coser and f != folder]
                exclude: dict[str, set[str]] = defaultdict(set)
                for r in linked_rels:
                    for other in fz.group_members.get(groups[r], ()):
                        if other != r and P.parent(other) == target:
                            exclude[target].add(other)
                unlinked = [r for r in rels if r not in set(linked_rels)]
                accepted = False
                if unlinked:
                    fired, unlinked_feats = _run_rules(
                        fz, folder, m.coser, unlinked, pool, exclude, target)
                    same = [f for f in fired if f["target"] == target
                            and bands[f["rule"]]["band"] == "auto"]
                    accepted = bool(same)
                if accepted:
                    row.update({"final_target": target, "verdict": "auto",
                                "rule": same[0]["rule"],
                                "evidence": f"{linked_tag}; " + _rule_detail(
                                    same[0]["rule"], same[0]["feat"], target)})
                else:
                    row.update({"final_target": target, "verdict": "confirm",
                                "rule": "", "evidence": linked_tag})
                rows.append(row)
                continue
            # below 20%: the unlinked rest goes through the rules, T as a candidate
            pool = [f for f in leaves if meta[f].coser == m.coser and f != folder]
            scores = part_scores(fz, rels, pool)
            chosen = choose_candidates(meta, folder, m.coser, scores, pool, target)
            feats = fz.features(rels, folder, m.coser, chosen)
            decision = _decide(rule_fire(feats, len(rels)), bands, guard)
            if decision is None:
                row.update({"final_target": cluster_target,
                            "verdict": "stay" if cluster_target else "new",
                            "evidence": f"{linked_tag}; no rule fires"})
            else:
                verdict, tgt, p1, p2, second, evidence, rule = decision
                row.update({"final_target": tgt, "verdict": verdict, "prob": p1,
                            "second_target": second, "second_prob": p2,
                            "rule": rule, "evidence": f"{linked_tag}; {evidence}"})
            rows.append(row)
            continue
        chosen, feats = _chosen_with_features(fz, folder, m.coser, rels)
        decision = _decide(rule_fire(feats, len(rels)), bands, guard)
        if decision is None:
            row["final_target"] = cluster_target
            row["verdict"] = "stay" if cluster_target else "new"
            row["evidence"] = "no rule fires"
            row["rule"] = ""
        else:
            verdict, target, p1, p2, second, evidence, rule = decision
            row.update({"final_target": target, "verdict": verdict, "prob": p1,
                        "second_target": second, "second_prob": p2,
                        "evidence": evidence, "rule": rule})
        rows.append(row)
    return rows


# ----------------------------------------------------------------------- build
def build_resolve(cfg, emb, catalog, photo_groups=None, clustering_name="final3",
                  pair_fpr=0.01, seed=0, clustering=None, spotcheck_exclude=None,
                  spotcheck_exclude_sources=None, guard=False,
                  also_guard=False) -> dict:
    from .constraints import load_photo_groups, owner_leaf_folders
    from .base import Clustering
    tiers = Tiers(cfg, TierContext.load(cfg, catalog))
    groups = dict(photo_groups if photo_groups is not None
                  else load_photo_groups(cfg, catalog))
    coser = coser_fn(cfg, catalog, tiers)
    meta = build_meta(cfg, emb, catalog, coser)
    leaf_folders = owner_leaf_folders(cfg, catalog)
    leaves = [f for f in meta if f in leaf_folders]
    pair_cal = calibrate_pairs(cfg, emb, catalog, tiers, coser, groups,
                               fpr=pair_fpr, seed=seed, min_images=8)
    strict_cal = calibrate_pairs(cfg, emb, catalog, tiers, coser, groups,
                                 fpr=0.001, seed=seed, min_images=8)
    fz = Featurizer(cfg, emb, catalog, tiers, groups, pair_cal, strict_cal, meta, leaves)
    if clustering is None:
        clustering = Clustering.load(Clustering.dir_for(cfg, clustering_name))
    stats, misfires, _ = measure_rules(fz, tiers, groups, meta, leaves, clustering, seed=seed)
    bands = rule_bands(stats)
    rows = resolve_parts(cfg, emb, catalog, tiers, groups, clustering, meta, fz, leaves,
                         bands, guard)
    counts = {v: {"rows": 0, "images": 0} for v in VERDICTS}
    rule_counts = {r: {"rows": 0, "images": 0} for r in RULES}
    for r in rows:
        counts[r["verdict"]]["rows"] += 1
        counts[r["verdict"]]["images"] += r["n"]
        if r["rule"] in rule_counts:
            rule_counts[r["rule"]]["rows"] += 1
            rule_counts[r["rule"]]["images"] += r["n"]
    changed = sum(1 for r in rows if r["final_target"] != r["cluster_target"])
    result = {"rows": rows, "rule_stats": stats, "bands": bands, "guard": guard,
              "rows_guard": (resolve_parts(cfg, emb, catalog, tiers, groups, clustering,
                                           meta, fz, leaves, bands, not guard)
                             if also_guard else []),
              "counts": counts, "rule_counts": rule_counts, "changed": changed,
              "misfires": misfires, "embeddings": emb.meta.get("name", ""),
              "clustering": clustering_name,
              "spotcheck": spotcheck_rows(rows, seed=seed,
                                          exclude_parts=spotcheck_exclude,
                                          exclude_sources=spotcheck_exclude_sources)}
    return result


def spotcheck_rows(rows, seed=0, n_auto=30, n_confirm=10, exclude_parts=None,
                   exclude_sources=None) -> list[dict]:
    rng = np.random.default_rng(seed)
    exclude = set(exclude_parts or ())
    sources = set(exclude_sources or ())
    ok = lambda r: ((r["source_folder"], r["cluster"]) not in exclude  # noqa: E731
                    and r["source_folder"] not in sources)
    autos = [r for r in rows if r["verdict"] == "auto" and ok(r)]
    confirms = [r for r in rows if r["verdict"] == "confirm" and ok(r)]
    by_rule: dict[str, list[dict]] = defaultdict(list)
    for r in autos:
        by_rule[r["rule"]].append(r)
    groups = sorted(by_rule)
    picks = []
    if groups:
        total = sum(len(v) for v in by_rule.values())
        quota = {g: max(1, round(n_auto * len(by_rule[g]) / total)) for g in groups}
        while sum(quota.values()) > n_auto:
            g = max(quota, key=lambda k: quota[k])
            quota[g] -= 1
        while sum(quota.values()) < n_auto:
            g = max(groups, key=lambda k: len(by_rule[k]) - quota[k])
            quota[g] += 1
        for g in groups:
            pool = by_rule[g]
            take = min(quota[g], len(pool))
            idx = (np.sort(rng.choice(len(pool), size=take, replace=False))
                   if take < len(pool) else range(len(pool)))
            picks.extend({**pool[int(i)], "sample": "auto:" + g} for i in idx)
    picks = picks[:n_auto]
    if confirms:
        take = min(n_confirm, len(confirms))
        idx = (np.sort(rng.choice(len(confirms), size=take, replace=False))
               if take < len(confirms) else range(len(confirms)))
        picks = picks + [{**confirms[int(i)], "sample": "confirm"} for i in idx]
    return picks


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
    mp = os.path.join(folder, "misfires.csv")
    with open(mp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=MISFIRE_COLUMNS, extrasaction="ignore")
        w.writeheader()
        w.writerows(result["misfires"])
    files.append(mp)
    cp = os.path.join(folder, "calibration.json")
    with open(cp, "w", encoding="utf-8") as f:
        json.dump({k: result[k] for k in ("bands", "guard", "rule_stats", "counts",
                                          "rule_counts", "changed", "embeddings",
                                          "clustering")}, f, ensure_ascii=False, indent=1)
    files.append(cp)
    return files


def summary_text(result: dict, examples=()) -> str:
    counts, bands = result["counts"], result["bands"]
    lines = [f"resolve {result['clustering']} ({result['embeddings']}): "
             f"{len(result['rows'])} D/C parts; {result['changed']} change target; "
             f"R3/R4 name guard {'on' if result['guard'] else 'off'}",
             "rule   closed       open   combined  band     b-closed    final3 rows/images"]
    for rule in RULES:
        st, b = result["rule_stats"][rule], bands[rule]
        rc = result["rule_counts"][rule]
        bc = st["b_closed"]
        lines.append(
            f"{rule:4s} {st['closed']['correct']:3d}/{st['closed']['n']:4d}  "
            f"{st['open']['n']:5d}  {b['precision']:.3f}    {b['band']:7s} "
            f"{bc['correct']:3d}/{bc['n']:4d}  {rc['rows']:4d}/{rc['images']:5d}")
    lines.append("verdicts: " + "  ".join(
        f"{v} {counts[v]['rows']} rows/{counts[v]['images']} images" for v in VERDICTS))
    for cluster, label in examples:
        sel = [r for r in result["rows"] if r["cluster"] == cluster]
        lines.append(f"cluster {cluster} ({label}): " + "; ".join(
            f"n={r['n']} {r['verdict']} target={r['final_target'] or '(new)'} "
            f"[{r['evidence']}]" for r in sel))
    return "\n".join(lines)
