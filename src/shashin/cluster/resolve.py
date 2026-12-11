"""Rule-based resolver for the D/C folder parts the clustering cannot place.

The owner decided that residual links are decided by explicit script evidence, with a
small accepted error. A *part* is the images of one D/C folder inside one cluster
(including clusters with no U folder). For every part, U leaf folders of the same coser
are candidates, and four measured rules decide:

R1 name anchor   exact cleaned leaf match or a shared running number, emb_delta >= -0.02,
                 target is the best embedding candidate among those name matches.
R2 name tokens   character/work token overlap >= 0.5, emb_delta >= 0, target is the top
                 embedding candidate (or within 0.01 of it).
R3 shoot time    emb_delta >= 0, top embedding candidate with margin >= 0.02, and >= 50%
                 of the part's real capture times within +-30 min of a target timestamp.
R4 embedding     strict embedding delta (same-coser FPR 0.1% threshold) >= 0 and
                 margin >= 0.03.
Else stay; identity and new are handled as before.

Each rule's precision is measured on calibration data that cannot leak: (a) the D/C
parts with a verified identity partner (partner photographs removed from the target
side, negatives are the other same-coser candidates) and (b) a seeded 20% holdout of
every U leaf folder, used for R3/R4 only. A rule with >= 95% precision over >= 20
measured decisions gives ``auto``, 80-95% gives ``confirm``, below that ``stay``. When
several rules fire the best one wins; disagreeing rules make the verdict ``confirm``
with both targets in the evidence.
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
RULES = ("R1", "R2", "R3", "R4")
VERDICTS = ("identity", "auto", "confirm", "stay", "new")
GENERIC = {"cosplay", "photobook", "写真", "set", "video", "cos", "coser"}
SPLIT_RE = re.compile(r"[_\-\[\]\(\)【】+&\s/]+")
SIZE_TAG_RE = re.compile(r"\[[^\]]*\d+\s*[pPvV][^\]]*\]|\([^)]*\d+\s*[pPvV][^)]*\)")
NO_RE = re.compile(r"\bno\.\s*", re.I)
NUM_RE = re.compile(r"\d{2,4}")
MIN_LEAF_IMAGES = 5
AUTO_MIN_DECISIONS = 20
AUTO_MIN_PRECISION = 0.95
CONFIRM_MIN_PRECISION = 0.80
WINDOW_SECONDS = 1800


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
    return " ".join(name_tokens(parts[-1] if parts else ""))


def running_numbers(path: str) -> set[str]:
    parts = P.parts(path)
    return set(NUM_RE.findall(normalise_text(parts[-1] if parts else "")))


def overlap_score(a: list[str], b: list[str]) -> float:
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
    def __init__(self, cfg, emb, catalog, tiers, group_of, pair_cal, meta,
                 strict_cal=None):
        self.cfg, self.emb, self.catalog, self.tiers = cfg, emb, catalog, tiers
        self.group_of = group_of
        self.meta = meta
        self.group_code: dict[str, int] = {}
        self.thresholds = {b["bucket"]: b["threshold"] for b in pair_cal["buckets"]}
        self.strict_thresholds = ({b["bucket"]: b["threshold"]
                                   for b in (strict_cal or {}).get("buckets", [])}
                                  if strict_cal else {})
        self.fallback_threshold = min(self.thresholds.values()) if self.thresholds else 0.9
        self.fallback_strict = (max(self.strict_thresholds.values())
                                if self.strict_thresholds else 1.0)
        self.group_members: dict[str, list[str]] = defaultdict(list)
        for r, g in group_of.items():
            self.group_members[g].append(r)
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
                self.bulk_source.add(folder)
        self._facts_cache: dict = {}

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
        """(combined date share, +-30 min window share) per candidate."""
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
            out[cand] = (min(1.0, (window + 0.25 * day_weight) / total),
                         window / total)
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
            share, window = shares[cand]
            others = [shares[c][0] for c in candidates if c != cand]
            best_other = max(others) if others else 0.0
            score = self.emb_score(rels, cand, exclude_map.get(cand))
            thr = self.threshold(len(rels))
            out[cand] = {
                "emb_delta": float(score - thr),
                "emb_delta_strict": float(score - self.strict_threshold(len(rels))),
                "name_exact": 1.0 if (include_name and src_leaf and src_leaf == m.leaf) else 0.0,
                "name_number": 1.0 if (include_name and (src_numbers & m.numbers)) else 0.0,
                "name_overlap": float(overlap_score(src_tokens, m.tokens)) if include_name else 0.0,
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
def candidates_for(fz: Featurizer, source_folder: str, coser: str,
                   exclude_map=None) -> tuple[list[str], dict[str, dict]]:
    pool = [f for f in fz.meta if fz.meta[f].coser == coser and f != source_folder
            and len(fz.meta[f].rels) >= MIN_LEAF_IMAGES]
    return pool, {}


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
        src_tokens = name_tokens(path_below_coser(source_folder, coser))
        for f in pool:
            if f in keep:
                continue
            m = meta[f]
            if (src_leaf and src_leaf == m.leaf) or (src_numbers & m.numbers) or \
                    overlap_score(src_tokens, m.tokens) >= 0.5:
                keep.add(f)
    return sorted(keep)


def part_scores(fz: Featurizer, rels, candidates, exclude_map=None) -> dict[str, float]:
    exclude_map = exclude_map or {}
    return {c: fz.emb_score(rels, c, exclude_map.get(c)) for c in candidates}


def _chosen_with_features(fz, folder, coser, rels, exclude_map=None):
    pool = [f for f in fz.meta if fz.meta[f].coser == coser and f != folder
            and len(fz.meta[f].rels) >= MIN_LEAF_IMAGES]
    if not pool:
        return [], {}
    scores = part_scores(fz, rels, pool, exclude_map)
    chosen = choose_candidates(fz.meta, folder, coser, scores, pool)
    feats = fz.features(rels, folder, coser, chosen, exclude_map=exclude_map)
    return chosen, feats


# ----------------------------------------------------------------------- rules
def rule_fire(feats: dict[str, dict], n: int) -> list[dict]:
    """The rules that fire for this part, each with its proposed target."""
    if not feats:
        return []
    ranked = sorted(feats.items(), key=lambda kv: (-kv[1]["score"], kv[0]))
    top_c, top = ranked[0]
    second_score = ranked[1][1]["score"] if len(ranked) > 1 else -2.0
    margin = top["score"] - second_score
    fired = []
    name_matches = [(c, f) for c, f in feats.items()
                    if (f["name_exact"] or f["name_number"]) and f["emb_delta"] >= -0.02]
    if name_matches:
        best = max(name_matches, key=lambda cf: (cf[1]["score"], cf[0]))
        fired.append({"rule": "R1", "target": best[0], "feat": best[1]})
    token_matches = [(c, f) for c, f in feats.items()
                     if f["name_overlap"] >= 0.5 and f["emb_delta"] >= 0
                     and f["score"] >= top["score"] - 0.01]
    if token_matches:
        best = max(token_matches, key=lambda cf: (cf[1]["score"], cf[0]))
        fired.append({"rule": "R2", "target": best[0], "feat": best[1]})
    if top["emb_delta"] >= 0 and margin >= 0.02 and top["window_share"] >= 0.5:
        fired.append({"rule": "R3", "target": top_c, "feat": top})
    if top["emb_delta_strict"] >= 0 and margin >= 0.03:
        fired.append({"rule": "R4", "target": top_c, "feat": top})
    return fired


def measure_rules(fz, tiers, groups, meta, leaves: list[str], clustering,
                  seed: int = 0) -> dict:
    """Measure each rule on (a) identity parts and (b) the U holdout."""
    stats = {r: {"a": {"n": 0, "correct": 0}, "b": {"n": 0, "correct": 0}} for r in RULES}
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
        exclude: dict[str, set[str]] = defaultdict(set)
        for r in partners:
            for other in fz.group_members.get(groups[r], ()):
                if other == r:
                    continue
                tf = P.parent(other)
                if tf in leaf_set:
                    targets[tf] += 1
                    exclude[tf].add(other)
        if not targets:
            continue
        target = max(targets.items(), key=lambda kv: (kv[1], kv[0]))[0]
        chosen, feats = _chosen_with_features(fz, folder, m.coser, rels, exclude)
        if target not in feats:
            continue
        for fire in rule_fire(feats, len(rels)):
            bucket = stats[fire["rule"]]["a"]
            bucket["n"] += 1
            bucket["correct"] += 1 if fire["target"] == target else 0
        identity_parts += 1
    holdout_parts = 0
    for folder in leaves:
        m = meta[folder]
        if len(m.rels) < 5:
            continue
        rng = np.random.default_rng(folder_rng_seed(seed, "holdout|" + folder))
        perm = rng.permutation(len(m.rels))
        h = max(1, int(round(0.2 * len(m.rels))))
        held = sorted(m.rels[int(i)] for i in perm[:h])
        pool = [f for f in leaves if f != folder and meta[f].coser == m.coser]
        if not pool or folder not in ([folder] + pool):
            continue
        scores = part_scores(fz, held, [folder] + pool)
        chosen = choose_candidates(meta, folder, m.coser, scores, [folder] + pool,
                                   folder, use_name_evidence=False)
        feats = fz.features(held, folder, m.coser, chosen, include_name=False)
        if folder not in feats:
            continue
        for fire in rule_fire(feats, len(held)):
            if fire["rule"] not in ("R3", "R4"):
                continue
            bucket = stats[fire["rule"]]["b"]
            bucket["n"] += 1
            bucket["correct"] += 1 if fire["target"] == folder else 0
        holdout_parts += 1
    stats["_parts"] = {"identity": identity_parts, "holdout": holdout_parts}
    return stats


def rule_bands(stats: dict) -> dict[str, dict]:
    bands = {}
    for rule in RULES:
        if rule in ("R1", "R2"):
            n = stats[rule]["a"]["n"]
            correct = stats[rule]["a"]["correct"]
        else:
            n = stats[rule]["a"]["n"] + stats[rule]["b"]["n"]
            correct = stats[rule]["a"]["correct"] + stats[rule]["b"]["correct"]
        precision = round(correct / n, 4) if n else 0.0
        if n >= AUTO_MIN_DECISIONS and precision >= AUTO_MIN_PRECISION:
            band = "auto"
        elif n >= 5 and precision >= CONFIRM_MIN_PRECISION:
            band = "confirm"
        else:
            band = "stay"
        bands[rule] = {"band": band, "n": n, "correct": correct, "precision": precision}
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


def _decide(fired: list[dict], bands: dict[str, dict], rels: list[str],
            cluster_target: str) -> tuple[str, str, float, float, str, str, str]:
    """(verdict, target, prob, second_prob, second_target, evidence, rule)."""
    qualifying = [f for f in fired if bands[f["rule"]]["band"] in ("auto", "confirm")]
    if not qualifying:
        if not cluster_target:
            return "new", "", 0.0, 0.0, "", "no rule fires", ""
        return "stay", cluster_target, 0.0, 0.0, "", "no rule fires", ""
    order = {r: i for i, r in enumerate(RULES)}
    best = sorted(qualifying, key=lambda f: (0 if bands[f["rule"]]["band"] == "auto" else 1,
                                             order[f["rule"]]))[0]
    targets = {f["target"] for f in qualifying}
    verdict = bands[best["rule"]]["band"]
    # time/embedding rules alone are not enough to move without review (measured: a
    # high embedding+time score on a costume-alike set of the same coser can be wrong);
    # keep an auto only when the chosen target also has a name anchor
    best_feat = best["feat"]
    name_anchor = bool(best_feat.get("name_exact") or best_feat.get("name_number")
                       or best_feat.get("name_overlap", 0) >= 0.5)
    if verdict == "auto" and not name_anchor:
        verdict = "confirm"
    evidence = _rule_detail(best["rule"], best["feat"], best["target"])
    others = [f for f in qualifying if f["target"] != best["target"]]
    if others:
        verdict = "confirm"          # rules disagree: both targets go to review
        evidence += " vs " + " vs ".join(
            f"{f['rule']}->{f['target']}" for f in others)
    second = others[0] if others else None
    p1 = float(bands[best["rule"]]["precision"])
    p2 = float(bands[second["rule"]]["precision"]) if second else 0.0
    return (verdict, best["target"], p1, p2,
            second["target"] if second else "", evidence, best["rule"])


def resolve_parts(cfg, emb, catalog, tiers, groups, clustering, meta, fz, leaves,
                  bands) -> list[dict]:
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
        identity = fz.identity_folders(rels) & set(leaves)
        if identity:
            target = sorted(identity)[0]
            row.update({"final_target": target, "verdict": "identity", "rule": "identity",
                        "second_target": "", "evidence": "identity"})
            rows.append(row)
            continue
        chosen, feats = _chosen_with_features(fz, folder, m.coser, rels)
        fired = rule_fire(feats, len(rels))
        verdict, target, p1, p2, second, evidence, rule = _decide(
            fired, bands, rels, cluster_target)
        row.update({"final_target": target, "verdict": verdict, "prob": p1,
                    "second_target": second, "second_prob": p2,
                    "evidence": evidence, "rule": rule})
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
    # every U leaf folder of the coser is a candidate (the pair calibration has its
    # own >=8 image rule; candidate folders may be small)
    leaves = [f for f in meta if f in leaf_folders]
    pair_cal = calibrate_pairs(cfg, emb, catalog, tiers, coser, groups,
                               fpr=pair_fpr, seed=seed, min_images=8)
    strict_cal = calibrate_pairs(cfg, emb, catalog, tiers, coser, groups,
                                 fpr=0.001, seed=seed, min_images=8)
    fz = Featurizer(cfg, emb, catalog, tiers, groups, pair_cal, meta, strict_cal)
    if clustering is None:
        clustering = Clustering.load(Clustering.dir_for(cfg, clustering_name))
    stats = measure_rules(fz, tiers, groups, meta, leaves, clustering, seed=seed)
    bands = rule_bands(stats)
    rows = resolve_parts(cfg, emb, catalog, tiers, groups, clustering, meta, fz, leaves, bands)
    counts = {v: {"rows": 0, "images": 0} for v in VERDICTS}
    rule_counts = {r: {"rows": 0, "images": 0} for r in RULES}
    for r in rows:
        counts[r["verdict"]]["rows"] += 1
        counts[r["verdict"]]["images"] += r["n"]
        if r["verdict"] == "auto" and r["rule"] in rule_counts:
            rule_counts[r["rule"]]["rows"] += 1
            rule_counts[r["rule"]]["images"] += r["n"]
    changed = sum(1 for r in rows if r["final_target"] != r["cluster_target"])
    result = {"rows": rows, "rule_stats": stats, "bands": bands, "counts": counts,
              "rule_counts": rule_counts, "changed": changed,
              "embeddings": emb.meta.get("name", ""), "clustering": clustering_name,
              "precision": precision, "margin": margin,
              "spotcheck": spotcheck_rows(rows, seed=seed,
                                          exclude_parts=spotcheck_exclude)}
    return result


def spotcheck_rows(rows: list[dict], seed: int = 0, n_auto: int = 30, n_confirm: int = 10,
                   exclude_parts=None) -> list[dict]:
    rng = np.random.default_rng(seed)
    exclude = set(exclude_parts or ())
    autos = [r for r in rows if r["verdict"] == "auto"
             and (r["source_folder"], r["cluster"]) not in exclude]
    confirms = [r for r in rows if r["verdict"] == "confirm"
                and (r["source_folder"], r["cluster"]) not in exclude]
    by_rule: dict[str, list[dict]] = defaultdict(list)
    for r in autos:
        by_rule[r["rule"]].append(r)
    groups = sorted(by_rule)
    picks: list[dict] = []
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
            idx = np.sort(rng.choice(len(pool), size=take, replace=False)) if take < len(pool) else range(len(pool))
            picks.extend({**pool[int(i)], "sample": "auto:" + g} for i in idx)
    if len(autos) > n_auto:
        picks = picks[:n_auto]
    out = picks
    if confirms:
        take = min(n_confirm, len(confirms))
        idx = (np.sort(rng.choice(len(confirms), size=take, replace=False))
               if take < len(confirms) else range(len(confirms)))
        out = out + [{**confirms[int(i)], "sample": "confirm"} for i in idx]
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
        json.dump({k: result[k] for k in ("bands", "rule_stats", "counts",
                                          "rule_counts", "changed", "embeddings",
                                          "clustering", "precision", "margin")},
                  f, ensure_ascii=False, indent=1)
    files.append(cp)
    return files


def summary_text(result: dict, examples=()) -> str:
    counts, bands = result["counts"], result["bands"]
    lines = [f"resolve {result['clustering']} ({result['embeddings']}): "
             f"{len(result['rows'])} D/C parts; {result['changed']} change target",
             "rule            prec(a)   n(a)  prec(b)   n(b)   band    final3 rows/images"]
    for rule in RULES:
        s, b = result["rule_stats"][rule], bands[rule]
        rc = result["rule_counts"][rule]
        lines.append(
            f"{rule:2s}  {s['a']['correct']}/{s['a']['n']:5d}  {s['a']['n']:5d}  "
            f"{s['b']['correct']}/{s['b']['n']:5d}  {s['b']['n']:5d}  {b['band']:7s} "
            f"{rc['rows']:4d}/{rc['images']:5d}")
    lines.append("verdicts: " + "  ".join(
        f"{v} {counts[v]['rows']} rows/{counts[v]['images']} images" for v in VERDICTS))
    for cluster, label in examples:
        sel = [r for r in result["rows"] if r["cluster"] == cluster]
        lines.append(f"cluster {cluster} ({label}): " + "; ".join(
            f"n={r['n']} verdict={r['verdict']} target={r['final_target'] or '(new)'} "
            f"[{r['evidence']}]" for r in sel))
    return "\n".join(lines)
