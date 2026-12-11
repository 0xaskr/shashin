"""Image-level affinity of download/collection images to the owner's user folders.

The set clustering works on photograph units and community structure; the builder
needs something simpler to gate on: *for this one image, which user folder does it
look like, and how sure are we?*

``affinity`` answers that with a cosine match against a user-only index and a
calibrated threshold:

1. **calibration** on verified user folders. Positives are "best cosine to another
   photograph in my own folder"; negatives are "best cosine to a photograph in a
   different user folder". Copies of one photograph (``photos/groups.csv``) are
   skipped so the numbers measure *set* similarity, not copy similarity. ``tau`` is
   the strictest threshold whose negative rate is at most ``fpr``.
2. **image_match.csv** for every download/collection image: its best and second-best
   *different* user folders among a large kNN, whether a verified copy of it sits in
   the best folder, and its coser.
3. **folder_affinity.csv** aggregates that per D/C folder: how many images match, the
   winning user folder and its share, the runner-up, and whether the winner belongs to
   the folder's own coser.

The coser of a folder is its top-level folder when that top-level is a user top;
a top-level download/collection folder whose name contains a user top-level name as
a whole token (longest match) belongs to that coser; otherwise it is its own coser.

Everything is read-only with respect to the library; outputs go to
``<workdir>/affinity/<embeddings>/`` (real folder names only in the work dir).
"""
from __future__ import annotations

import csv
import json
import os
from collections import Counter, defaultdict

import numpy as np

from .. import paths as P
from ..embed.base import EmbeddingSet
from ..tiers import C, D, Tiers, TierContext
from .base import Clustering
from .constraints import folder_rng_seed

IMAGE_COLUMNS = ["rel", "folder", "coser", "best_u_folder", "best_cos",
                 "second_u_folder", "second_cos", "identity_partner"]
FOLDER_COLUMNS = ["folder", "tier", "coser", "n_images", "matched", "top1_folder",
                  "top1_n", "top1_share", "top2_folder", "top2_n", "identity_links_top1",
                  "same_coser_top1"]
POSITIVE_QUANTILES = (1, 5, 10, 25, 50, 75)
NEGATIVE_QUANTILES = (50, 75, 90, 95, 98, 99, 99.5)
ROUND = 5
PAIR_MIN_IMAGES = 8          # calibration: only U folders with at least this many images
PAIR_BUCKETS = (2, 3, 5, 8, 13, 20)   # source-part sizes; the last bucket is 20+
PAIR_TOP = 3
PAIR_COLUMNS = ["source_folder", "cluster", "n", "target_folder", "score", "threshold",
                "bucket", "verdict", "second_target", "second_score", "margin"]
VERDICTS = ("identity", "strong", "weak")


# ----------------------------------------------------------------------- coser
def user_tops(cfg, catalog, tiers: Tiers) -> list[str]:
    """Top-level user folders, longest first (so the coser rule takes the longest match)."""
    tops = {P.parts(d)[0] for d in catalog.folders() if P.parts(d)}
    names = [t for t in tops if t and tiers.of(t) == "U"]
    return sorted(names, key=lambda t: (-len(t), t))


def find_whole_token(text: str, needle: str) -> int:
    """Index of ``needle`` in ``text`` where both ends are non-alphanumeric, or -1."""
    if not needle or len(needle) > len(text):
        return -1
    start = 0
    while True:
        i = text.find(needle, start)
        if i < 0:
            return -1
        before = i == 0 or not text[i - 1].isalnum()
        after = i + len(needle) == len(text) or not text[i + len(needle)].isalnum()
        if before and after:
            return i
        start = i + 1


def coser_of(folder: str, tiers: Tiers, tops: list[str]) -> str:
    """Coser of a folder (see the module docstring for the exact rule)."""
    parts = P.parts(folder)
    top = parts[0] if parts else ""
    if not top:
        return ""
    if tiers.of(top) == "U":
        return top
    low = top.casefold()
    for name in tops:                    # longest first
        if find_whole_token(low, name.casefold()) >= 0:
            return name
    return top


def coser_fn(cfg, catalog, tiers: Tiers):
    """Cached ``folder -> coser``; one catalog-level context for the whole run."""
    tops = user_tops(cfg, catalog, tiers)
    cache: dict[str, str] = {}

    def coser(folder: str) -> str:
        if folder not in cache:
            cache[folder] = coser_of(folder, tiers, tops)
        return cache[folder]
    return coser


# ------------------------------------------------------------------- calibration
def _quantiles(values: np.ndarray, ps) -> dict:
    return {f"p{p:g}": round(float(np.percentile(values, p)), ROUND) for p in ps}


def calibrate(positives: np.ndarray, negatives: np.ndarray, fpr: float) -> dict:
    """Choose ``tau``: the strictest value with ``mean(negatives > tau) <= fpr``.

    Equivalently the ``(floor(fpr*N)+1)``-th largest negative. Both inputs are
    per-image best cosines.
    """
    pos = np.asarray(positives, np.float64)
    neg = np.asarray(negatives, np.float64)
    pos, neg = pos[np.isfinite(pos)], neg[np.isfinite(neg)]
    if len(neg):
        allow = int(np.floor(fpr * len(neg) + 1e-9))
        allow = min(allow, len(neg) - 1)
        tau = float(np.sort(neg)[len(neg) - allow - 1])
    else:
        tau = 1.0
    neg_rate = float(np.mean(neg > tau)) if len(neg) else 0.0
    recall = float(np.mean(pos >= tau)) if len(pos) else 0.0
    report = {
        "tau": round(tau, ROUND),
        "positive_recall_at_tau": round(recall, 4),
        "negative_rate_above_tau": round(neg_rate, 4),
        "positives": {"n": int(len(pos)),
                      "quantiles": _quantiles(pos, POSITIVE_QUANTILES) if len(pos) else {}},
        "negatives": {"n": int(len(neg)),
                      "quantiles": _quantiles(neg, NEGATIVE_QUANTILES) if len(neg) else {}},
    }
    return {"tau": tau, "recall": recall, "negative_rate": neg_rate, "report": report}


def _codes(values) -> tuple[np.ndarray, list[str]]:
    """Stable integer code per value (folder or photograph group)."""
    code: dict[str, int] = {}
    out = np.empty(len(values), np.int64)
    for i, v in enumerate(values):
        out[i] = code.setdefault(v, len(code))
    return out, list(code)


def _positive_best(vectors: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Per row: best cosine to a *different photograph* in the same folder."""
    n = len(vectors)
    if n < 2:
        return np.zeros(0, np.float64)
    v = vectors.astype(np.float32)
    sims = v @ v.T
    np.fill_diagonal(sims, -np.inf)
    if len(set(groups.tolist())) < n:      # some rows are versions of one photograph
        for g in np.unique(groups):
            idx = np.nonzero(groups == g)[0]
            if len(idx) > 1:
                sims[np.ix_(idx, idx)] = -np.inf
    best = sims.max(axis=1).astype(np.float64)
    return np.clip(best[np.isfinite(best)], -1.0, 1.0)


def _device(device: str) -> str:
    if device != "auto":
        return device
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "numpy"
    except ImportError:
        return "numpy"


def _best_outside(queries, q_folder, q_group, base, b_folder, b_group,
                  device: str = "auto", chunk: int = 1024) -> np.ndarray:
    """Per query: best cosine to a base row in a different folder and a different group."""
    n = len(queries)
    out = np.full(n, -np.inf, np.float64)
    if n == 0 or len(base) == 0:
        return out
    if _device(device) == "cuda":
        import torch
        b = torch.from_numpy(np.ascontiguousarray(base, np.float32)).to("cuda")
        bt = b.T.contiguous()
        for s in range(0, n, chunk):
            e = min(n, s + chunk)
            q = torch.from_numpy(np.ascontiguousarray(queries[s:e], np.float32)).to("cuda")
            sims = q @ bt
            same = (b_folder[None, :] == q_folder[s:e, None]) | \
                   (b_group[None, :] == q_group[s:e, None])
            sims[same] = float("-inf")
            out[s:e] = sims.max(dim=1).values.cpu().numpy()
        del b, bt
    else:
        b = np.ascontiguousarray(base, np.float32)
        for s in range(0, n, chunk):
            e = min(n, s + chunk)
            sims = np.ascontiguousarray(queries[s:e], np.float32) @ b.T
            same = (b_folder[None, :] == q_folder[s:e, None]) | \
                   (b_group[None, :] == q_group[s:e, None])
            sims[same] = -np.inf
            out[s:e] = sims.max(axis=1)
    return out


# ------------------------------------------------------------------- preparation
def _valid_rows(emb: EmbeddingSet) -> dict[str, int]:
    return {p: i for i, p in enumerate(emb.paths) if emb.ok[i]}


def _u_images(catalog, valid: dict[str, int], tiers: Tiers):
    return [f for f in catalog.images()
            if f.rel in valid and tiers.of(f.folder) == "U"]


def _dc_images(catalog, emb_paths: set[str], tiers: Tiers):
    return [f for f in catalog.images()
            if f.rel in emb_paths and tiers.of(f.folder) in (D, C)]


def _calibration(cfg, emb, catalog, truth, tiers, group_of, parents=frozenset(),
                 device="auto") -> dict:
    """Best same-folder (different photograph) and different-folder cosines.

    Only *leaf* user folders are used (a folder holding media-holding subfolders is a
    multi-set container, not one set), which is exactly the truth notion here.
    """
    valid = _valid_rows(emb)
    rows: dict[str, int] = {}
    folders: dict[str, list[str]] = defaultdict(list)
    for r, label in truth.label_of.items():
        i = valid.get(r)
        if i is None or label in parents:
            continue
        rows[r] = i
        folders[label].append(r)
    cal_rels = sorted(rows)
    positives = []
    for label in sorted(folders):
        rels = sorted(folders[label])
        if len(rels) < 2:
            continue
        idx = np.asarray([rows[r] for r in rels])
        groups, _ = _codes([group_of.get(r, "\0" + r) for r in rels])
        positives.append(_positive_best(np.asarray(emb.vectors[idx], np.float32), groups))

    u_images = _u_images(catalog, valid, tiers)
    # one shared code map per concept, so query and base rows compare correctly
    folder_code: dict[str, int] = {}
    group_code: dict[str, int] = {}
    q_folder = np.asarray([folder_code.setdefault(truth.label_of[r], len(folder_code))
                           for r in cal_rels], np.int64)
    q_group = np.asarray([group_code.setdefault(group_of.get(r, "\0" + r), len(group_code))
                          for r in cal_rels], np.int64)
    b_folder = np.asarray([folder_code.setdefault(f.folder, len(folder_code))
                           for f in u_images], np.int64)
    b_group = np.asarray([group_code.setdefault(group_of.get(f.rel, "\0" + f.rel),
                                                len(group_code)) for f in u_images], np.int64)
    negatives = _best_outside(
        np.asarray(emb.vectors[[rows[r] for r in cal_rels]], np.float32), q_folder, q_group,
        np.asarray(emb.vectors[[valid[f.rel] for f in u_images]], np.float32),
        b_folder, b_group, device)
    pos = np.concatenate(positives) if positives else np.zeros(0, np.float64)
    neg = negatives[np.isfinite(negatives)]
    return {"positives": pos[np.isfinite(pos)], "negatives": neg,
            "calibration_folders": len(folders), "calibration_images": len(cal_rels),
            "dropped_negatives": int((~np.isfinite(negatives)).sum()),
            "device": _device(device)}


# ------------------------------------------------------------------- matching
def _image_rows(cfg, emb, catalog, tiers, coser, group_of, k: int, device="auto"):
    """One row per D/C image: best/second user folder, coser, verified-copy partner."""
    valid = _valid_rows(emb)
    u_images = _u_images(catalog, valid, tiers)
    dc_images = _dc_images(catalog, set(emb.paths), tiers)
    u_rels = [f.rel for f in u_images]
    u_folders = np.asarray([f.folder for f in u_images], dtype=object)
    valid_dc = [f for f in dc_images if f.rel in valid]

    # verified copies of one photograph: group -> folders holding them
    group_folders: dict[str, set[str]] = defaultdict(set)
    for r, g in group_of.items():
        if r in emb.paths:
            group_folders[g].add(P.parent(r))

    q_index: dict[str, int] = {}
    if u_images and valid_dc:
        from ..index import knn
        u_vec = np.asarray(emb.vectors[[valid[r] for r in u_rels]], np.float32)
        q_vec = np.asarray(emb.vectors[[valid[f.rel] for f in valid_dc]], np.float32)
        kk = max(2, min(int(k), len(u_rels)))
        idx, sim = knn(u_vec, kk, device=device, queries=q_vec)
        q_index = {f.rel: j for j, f in enumerate(valid_dc)}
    else:
        idx = np.full((0, 0), -1, np.int64)
        sim = np.full((0, 0), -np.inf, np.float32)

    out: list[dict] = []
    for f in dc_images:
        row = {"rel": f.rel, "folder": f.folder, "coser": coser(f.folder),
               "tier": tiers.of(f.folder), "best_u_folder": "", "best_cos": "",
               "second_u_folder": "", "second_cos": "", "identity_partner": 0,
               "_cross_coser": 0}
        j = q_index.get(f.rel)
        if j is not None:
            best = second = None
            for nb, s in zip(idx[j], sim[j]):
                if nb < 0 or not np.isfinite(s):
                    continue
                uf = u_folders[int(nb)]
                if uf == f.folder:          # never the image's own folder
                    continue
                if best is None:
                    best = (uf, float(s))
                elif uf != best[0]:
                    second = (uf, float(s))
                    break                   # nearest neighbour of another folder
            if best is not None:
                row["best_u_folder"] = best[0]
                row["best_cos"] = round(best[1], ROUND)
                g = group_of.get(f.rel)
                row["identity_partner"] = int(bool(g) and best[0] in group_folders.get(g, set()))
                row["_cross_coser"] = int(coser(best[0]) != row["coser"])
            if second is not None:
                row["second_u_folder"] = second[0]
                row["second_cos"] = round(second[1], ROUND)
        out.append(row)
    info = {"u_images": len(u_images), "dc_images": len(dc_images),
            "invalid_dc": len(dc_images) - len(valid_dc)}
    return out, info


# ------------------------------------------------------------------- folders
def _folder_rows(image_rows: list[dict], tau: float, coser) -> list[dict]:
    by_folder: dict[str, list[dict]] = defaultdict(list)
    for row in image_rows:
        by_folder[row["folder"]].append(row)
    out = []
    for folder in sorted(by_folder):
        rows = by_folder[folder]
        n = len(rows)
        matched = sum(1 for r in rows if r["best_cos"] != "" and float(r["best_cos"]) >= tau)
        counts = Counter(r["best_u_folder"] for r in rows if r["best_u_folder"])
        ordered = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
        top1_folder, top1_n = ordered[0] if ordered else ("", 0)
        top2_folder, top2_n = next(((f, c) for f, c in ordered[1:]), ("", 0))
        identity_top1 = sum(1 for r in rows if r["identity_partner"] == 1
                            and r["best_u_folder"] == top1_folder)
        out.append({
            "folder": folder,
            "tier": rows[0]["tier"],
            "coser": coser(folder),
            "n_images": n,
            "matched": int(matched),
            "top1_folder": top1_folder,
            "top1_n": int(top1_n),
            "top1_share": round(top1_n / n, 4) if n else 0.0,
            "top2_folder": top2_folder,
            "top2_n": int(top2_n),
            "identity_links_top1": int(identity_top1),
            "same_coser_top1": int(bool(top1_folder) and
                                   coser(top1_folder) == coser(folder)),
        })
    return out


# ------------------------------------------------------------------- summary
def _cluster_majority(clustering, truth) -> dict[int, str]:
    per_cluster: dict[int, Counter] = defaultdict(Counter)
    covered = set(clustering.assign)
    for r, label in truth.label_of.items():
        if r not in covered:
            continue
        c = int(clustering.of(r))
        if c >= 0:
            per_cluster[c][label] += 1
    return {c: min(cnt.items(), key=lambda kv: (-kv[1], kv[0]))[0]
            for c, cnt in per_cluster.items()}


def _agreement(clustering, folder_rows, image_rows, truth) -> dict:
    """For every D/C folder: does its top1 equal the majority U folder of its clusters?"""
    majority = _cluster_majority(clustering, truth)
    by_folder: dict[str, list[dict]] = defaultdict(list)
    for r in image_rows:
        by_folder[r["folder"]].append(r)
    out = {"available": True, "folders_compared": 0, "folders_agree": 0,
           "images_compared": 0, "images_agree": 0}
    for row in folder_rows:
        votes = []
        for r in by_folder[row["folder"]]:
            m = majority.get(int(clustering.of(r["rel"])))
            if not m:
                continue
            votes.append(m)
            out["images_compared"] += 1
            if m == row["top1_folder"]:
                out["images_agree"] += 1
        if votes:
            out["folders_compared"] += 1
            maj = min(Counter(votes).items(), key=lambda kv: (-kv[1], kv[0]))[0]
            if maj == row["top1_folder"]:
                out["folders_agree"] += 1
    return out


def _summary(calibration: dict, image_rows, folder_rows, agreement: dict, info: dict) -> dict:
    strong = [r for r in folder_rows if r["top1_share"] >= 0.5 and r["matched"] >= 3]
    cross_f = [r for r in folder_rows if r["top1_folder"] and r["same_coser_top1"] == 0]
    cross_i = sum(1 for r in image_rows if r["best_u_folder"] and r["_cross_coser"])
    rep = calibration["report"]
    tau = rep["tau"]
    matched = [r for r in image_rows if r["best_cos"] != "" and float(r["best_cos"]) >= tau]
    matched_cross = sum(1 for r in matched if r["_cross_coser"])
    matched_identity = sum(1 for r in matched if r["identity_partner"] == 1)
    return {
        "tau": tau,
        "positive_recall_at_tau": rep["positive_recall_at_tau"],
        "negative_rate_above_tau": rep["negative_rate_above_tau"],
        "dc_folders": len(folder_rows),
        "dc_images": len(image_rows),
        "matched_images": len(matched),
        "matched_images_share": round(len(matched) / len(image_rows), 4) if image_rows else 0.0,
        "matched_cross_coser": int(matched_cross),
        "matched_cross_coser_share": round(matched_cross / len(matched), 4) if matched else 0.0,
        "matched_identity": int(matched_identity),
        "folders_strong": len(strong),
        "folders_strong_share": round(len(strong) / len(folder_rows), 4) if folder_rows else 0.0,
        "folders_cross_coser": len(cross_f),
        "folders_cross_coser_share": round(len(cross_f) / len(folder_rows), 4) if folder_rows else 0.0,
        "images_cross_coser": int(cross_i),
        "images_cross_coser_share": round(cross_i / len(image_rows), 4) if image_rows else 0.0,
        "final": agreement,
        "u_images": info.get("u_images", 0),
        "invalid_dc_images": info.get("invalid_dc", 0),
    }


# ------------------------------------------------------------------- build
def build_affinity(cfg, emb: EmbeddingSet, catalog, photo_groups: dict[str, str] | None = None,
                   fpr: float = 0.02, k: int = 50, clustering_name: str = "final",
                   device: str = "auto", clustering=None,
                   pair_fpr: float = 0.01, pair_seed: int = 0,
                   pair_min_images: int = PAIR_MIN_IMAGES) -> dict:
    """Calibrate, match every D/C image, aggregate per D/C folder and score folder pairs.

    ``clustering`` may be passed directly (tests); otherwise the pair rows and the
    summary load ``<workdir>/clusterings/<clustering_name>/`` when it exists.
    """
    from .truth import load_truth
    if not 0.0 < fpr < 1.0:
        raise ValueError(f"fpr must be in (0, 1), got {fpr}")
    if not 0.0 < pair_fpr < 1.0:
        raise ValueError(f"pair fpr must be in (0, 1), got {pair_fpr}")
    ctx = TierContext.load(cfg, catalog)
    tiers = Tiers(cfg, ctx)
    truth = load_truth(cfg, catalog)
    group_of = dict(photo_groups or {})
    coser = coser_fn(cfg, catalog, tiers)

    calibration = _calibration(cfg, emb, catalog, truth, tiers, group_of,
                               parents=ctx.parents, device=device)
    stats = calibrate(calibration["positives"], calibration["negatives"], fpr)
    tau = stats["tau"]

    image_rows, info = _image_rows(cfg, emb, catalog, tiers, coser, group_of, k, device)
    folder_rows = _folder_rows(image_rows, tau, coser)

    loaded = clustering
    if loaded is None:
        path = Clustering.dir_for(cfg, clustering_name)
        if os.path.isdir(path):
            loaded = Clustering.load(path)
    if loaded is not None:
        agreement = _agreement(loaded, folder_rows, image_rows, truth)
    else:
        agreement = {"available": False, "folders_compared": 0, "folders_agree": 0,
                     "images_compared": 0, "images_agree": 0}
    agreement["clustering"] = clustering_name

    pair_cal = calibrate_pairs(cfg, emb, catalog, tiers, coser, group_of,
                               fpr=pair_fpr, seed=pair_seed, min_images=pair_min_images)
    prows = (pair_rows(cfg, emb, catalog, tiers, group_of, loaded, pair_cal)
             if loaded is not None else [])

    report = dict(stats["report"])
    report.update({
        "embeddings": emb.meta.get("name", ""),
        "fpr": fpr,
        "k": int(k),
        "device": calibration.get("device", _device(device)),
        "calibration_folders": calibration["calibration_folders"],
        "calibration_images": calibration["calibration_images"],
        "calibration_positive_images": int(stats["report"]["positives"]["n"]),
        "dropped_negatives": calibration.get("dropped_negatives", 0),
        "pairs": {**pair_cal, "rows": len(prows), "summary": pair_summary(prows)},
    })
    return {"calibration": report, "image_rows": image_rows, "folder_rows": folder_rows,
            "pair_rows": prows, "pair_calibration": pair_cal,
            "summary": _summary(stats, image_rows, folder_rows, agreement, info),
            "agreement": agreement}


# ------------------------------------------------------------------- pair score
def pair_row_scores(source: np.ndarray, source_groups: np.ndarray,
                    target: np.ndarray, target_groups: np.ndarray,
                    top: int = PAIR_TOP) -> np.ndarray:
    """Per source image: mean of its top-``top`` cosines to the target images.

    Neighbours that are verified copies of the same photograph (same group id, and a
    real group: -1 never matches) are skipped, so the score measures *set* similarity.
    """
    n = len(source)
    if n == 0 or len(target) == 0:
        return np.full(n, -1.0, np.float64)
    sims = np.asarray(source, np.float32) @ np.asarray(target, np.float32).T
    same = (source_groups[:, None] == target_groups[None, :]) & \
           (source_groups[:, None] >= 0) & (target_groups[None, :] >= 0)
    sims[same] = -np.inf
    finite = np.isfinite(sims)
    k = max(1, min(int(top), sims.shape[1]))
    idx = np.argsort(-np.where(finite, sims, 0.0), axis=1)[:, :k]
    take = np.take_along_axis(np.where(finite, sims, np.nan), idx, axis=1)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)   # rows with no usable neighbour
        out = np.nanmean(take, axis=1)
    return np.where(np.isfinite(out), out, -1.0).astype(np.float64)


def _part_score(row_scores: np.ndarray, rows=None) -> float:
    """Score of one source part: median of its per-image means (rows = subsample)."""
    if len(row_scores) == 0:
        return -1.0
    vals = row_scores if rows is None else row_scores[np.asarray(rows)]
    return float(np.median(vals)) if len(vals) else -1.0


def _bucket_of(n: int) -> str | None:
    if n < PAIR_BUCKETS[0]:
        return None
    hit = None
    for b in PAIR_BUCKETS:
        if n >= b:
            hit = b
    return "20+" if hit == PAIR_BUCKETS[-1] else str(hit)


def _subsample(n: int, size: int, seed: int, name: str) -> np.ndarray:
    rng = np.random.default_rng(folder_rng_seed(seed, name))
    return np.sort(rng.choice(n, size=min(size, n), replace=False))


def _u_folder_map(catalog, valid: dict[str, int], tiers: Tiers,
                  min_images: int = 0) -> dict[str, list[str]]:
    folders: dict[str, list[str]] = defaultdict(list)
    for f in catalog.images():
        if f.rel in valid and tiers.of(f.folder) == "U":
            folders[f.folder].append(f.rel)
    return {k: sorted(v) for k, v in sorted(folders.items()) if len(v) >= min_images}


def _group_vectors(emb, rels, group_of, group_code: dict[str, int]):
    vec = np.asarray(emb.vectors[[emb.row(r) for r in rels]], np.float32)
    groups = np.asarray([group_code.setdefault(group_of.get(r, "\0" + r), len(group_code))
                         for r in rels], np.int64)
    return vec, groups


def calibrate_pairs(cfg, emb, catalog, tiers: Tiers, coser, group_of,
                    fpr: float = 0.01, seed: int = 0,
                    min_images: int = PAIR_MIN_IMAGES) -> dict:
    """Threshold per source-size bucket, calibrated on random halves of U folders.

    ``score(A -> B)`` for the two halves of the same folder is the positive class; other
    U folders of the same coser are hard negatives, folders of other cosers are reported
    separately. Only owner *leaf* folders are calibrated on: a parent U folder and its U
    subfolder hold near-identical content and would pollute the hard negatives. For
    every bucket in ``PAIR_BUCKETS`` a subsample of A of that size is scored, so the
    threshold matches the number of images a D/C part contributes.
    """
    from .constraints import owner_leaf_folders
    valid = _valid_rows(emb)
    leaf = owner_leaf_folders(cfg, catalog)
    folders = {}
    for folder, rels in leaf.items():
        rels = sorted(r for r in rels if r in valid)
        if len(rels) >= max(int(min_images), PAIR_BUCKETS[0]):
            folders[folder] = rels
    group_code: dict[str, int] = {}
    folder_coser = {f: coser(f) for f in folders}
    positives: dict[str, list[float]] = defaultdict(list)
    same_neg: dict[str, list[float]] = defaultdict(list)
    cross_neg: dict[str, list[float]] = defaultdict(list)
    half_rng_seed = 0
    for folder, rels in folders.items():
        rng = np.random.default_rng(folder_rng_seed(seed + half_rng_seed, "half|" + folder))
        perm = rng.permutation(len(rels))
        h = len(rels) // 2
        a_rels = [rels[int(i)] for i in perm[:h]]
        b_rels = [rels[int(i)] for i in perm[h:]]
        if len(a_rels) < PAIR_BUCKETS[0] or not b_rels:
            continue
        a_vec, a_groups = _group_vectors(emb, a_rels, group_of, group_code)
        cache: dict[str, np.ndarray] = {}

        def rows_to(target_rel_list) -> np.ndarray:
            key = target_rel_list[0]
            if key not in cache:
                t_vec, t_groups = _group_vectors(emb, target_rel_list, group_of, group_code)
                cache[key] = pair_row_scores(a_vec, a_groups, t_vec, t_groups)
            return cache[key]

        positive_rows = rows_to(b_rels)
        same_targets = [t for t in folders
                        if t != folder and folder_coser[t] == folder_coser[folder]]
        cross_pool = [t for t in folders
                      if t != folder and folder_coser[t] != folder_coser[folder]]
        if cross_pool:
            crng = np.random.default_rng(folder_rng_seed(seed + half_rng_seed, "cross|" + folder))
            take = crng.choice(len(cross_pool), size=min(3, len(cross_pool)), replace=False)
            cross_targets = [cross_pool[int(i)] for i in sorted(take)]
        else:
            cross_targets = []
        for bucket in PAIR_BUCKETS:
            label = "20+" if bucket == PAIR_BUCKETS[-1] else str(bucket)
            if len(a_rels) < bucket:
                continue
            rows = _subsample(len(a_rels), bucket, seed, f"bucket:{bucket}|{folder}")
            positives[label].append(_part_score(positive_rows, rows))
            for target in same_targets:
                same_neg[label].append(_part_score(rows_to(folders[target]), rows))
            for target in cross_targets:
                cross_neg[label].append(_part_score(rows_to(folders[target]), rows))

    def thr_from(neg: list[float], fpr_: float) -> float:
        if not neg:
            return 1.0
        allow = int(np.floor(fpr_ * len(neg) + 1e-9))
        allow = min(allow, len(neg) - 1)
        return float(np.sort(neg)[len(neg) - allow - 1])

    buckets = []
    for bucket in PAIR_BUCKETS:
        label = "20+" if bucket == PAIR_BUCKETS[-1] else str(bucket)
        neg = same_neg.get(label, [])
        pos = positives.get(label, [])
        cneg = cross_neg.get(label, [])
        thr = thr_from(neg, fpr)
        buckets.append({
            "bucket": label, "min_images": bucket,
            "threshold": round(thr, 4),
            "positive_recall": round(float(np.mean(np.asarray(pos) >= thr)), 4) if pos else 0.0,
            "same_coser_fpr": round(float(np.mean(np.asarray(neg) > thr)), 4) if neg else 0.0,
            "cross_coser_fpr": round(float(np.mean(np.asarray(cneg) > thr)), 4) if cneg else 0.0,
            "positives": len(pos), "same_negatives": len(neg), "cross_negatives": len(cneg),
        })
    return {"fpr": fpr, "seed": seed, "min_images": min_images,
            "folders": len(folders), "buckets": buckets}


def _pair_thresholds(pair_cal: dict) -> dict[str, float]:
    return {b["bucket"]: b["threshold"] for b in pair_cal["buckets"]}


def pair_rows(cfg, emb, catalog, tiers: Tiers, group_of, clustering,
              pair_cal: dict, min_images: int = PAIR_MIN_IMAGES) -> list[dict]:
    """Every (D/C folder part, U folder) pair a clustering holds, scored and judged."""
    valid = _valid_rows(emb)
    folder_rels = _u_folder_map(catalog, valid, tiers, 0)
    group_code: dict[str, int] = {}
    thresholds = _pair_thresholds(pair_cal)
    cluster_folders: dict[int, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    for rel, c in clustering.assign.items():
        if c < 0 or rel not in valid:
            continue
        folder = rel.rsplit("/", 1)[0] if "/" in rel else ""
        cluster_folders[int(c)][folder].append(rel)
    rows: list[dict] = []
    for cluster in sorted(cluster_folders):
        parts = cluster_folders[cluster]
        u_folders = [f for f in parts if tiers.of(f) == "U" and folder_rels.get(f)]
        dc_folders = [f for f in parts if tiers.of(f) in (D, C)]
        if not u_folders or not dc_folders:
            continue
        for source in sorted(dc_folders):
            src_rels = sorted(parts[source])
            n = len(src_rels)
            s_vec, s_groups = _group_vectors(emb, src_rels, group_of, group_code)
            src_groups = {group_of[r] for r in src_rels if r in group_of}
            scores: dict[str, float] = {}
            for target in u_folders:
                t_vec, t_groups = _group_vectors(emb, folder_rels[target], group_of, group_code)
                scores[target] = _part_score(pair_row_scores(s_vec, s_groups, t_vec, t_groups))
            ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
            bucket = _bucket_of(n)
            threshold = thresholds.get(bucket) if bucket else None
            for target, score in ranked:
                others = [(s2, t2) for t2, s2 in ranked if t2 != target]
                second_score, second_target = (others[0] if others else (None, None))
                identity = bool(src_groups & {group_of[r] for r in folder_rels[target]
                                              if r in group_of})
                if identity:
                    verdict = "identity"
                elif threshold is not None and score >= threshold:
                    verdict = "strong"
                else:
                    verdict = "weak"
                rows.append({
                    "source_folder": source, "cluster": cluster, "n": n,
                    "target_folder": target, "score": round(score, 4),
                    "threshold": "" if threshold is None else round(threshold, 4),
                    "bucket": bucket or "",
                    "verdict": verdict,
                    "second_target": second_target or "",
                    "second_score": "" if second_score is None else round(second_score, 4),
                    "margin": "" if second_score is None else round(score - second_score, 4),
                })
    rows.sort(key=lambda r: (r["cluster"], r["source_folder"], -r["score"]))
    return rows


def pair_summary(rows: list[dict]) -> dict:
    """Verdict counts, counted per pair and weighted by the source-part images."""
    counts = {v: {"rows": 0, "images": 0} for v in VERDICTS}
    for row in rows:
        counts[row["verdict"]]["rows"] += 1
        counts[row["verdict"]]["images"] += int(row["n"])
    return {"pairs": len(rows), "verdicts": counts}


# ------------------------------------------------------------------- reports
def write_affinity(result: dict, folder: str) -> list[str]:
    """Write calibration.json, image_match.csv and folder_affinity.csv."""
    os.makedirs(folder, exist_ok=True)
    files = []
    cp = os.path.join(folder, "calibration.json")
    with open(cp, "w", encoding="utf-8") as f:
        json.dump(result["calibration"], f, ensure_ascii=False, indent=1)
    files.append(cp)

    ip = os.path.join(folder, "image_match.csv")
    with open(ip, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=IMAGE_COLUMNS, extrasaction="ignore")
        w.writeheader()
        w.writerows(result["image_rows"])
    files.append(ip)

    fp = os.path.join(folder, "folder_affinity.csv")
    with open(fp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FOLDER_COLUMNS, extrasaction="ignore")
        w.writeheader()
        w.writerows(result["folder_rows"])
    files.append(fp)

    pp = os.path.join(folder, "pair_affinity.csv")
    with open(pp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=PAIR_COLUMNS, extrasaction="ignore")
        w.writeheader()
        w.writerows(result.get("pair_rows", []))
    files.append(pp)
    return files


def summary_text(result: dict) -> str:
    """Human-readable summary printed by the command (counts only, no folder names)."""
    c, s = result["calibration"], result["summary"]
    final = s["final"]
    lines = [
        f"tau {c['tau']:.5f}  (fpr {c['fpr']}, k {c['k']}); "
        f"positive recall {c['positive_recall_at_tau']:.1%}, "
        f"negative rate above tau {c['negative_rate_above_tau']:.2%}",
        f"calibrated on {c['calibration_folders']} user folders / {c['calibration_images']} images "
        f"({c['positives']['n']} positives, {c['negatives']['n']} negatives)",
        f"D/C: {s['dc_folders']} folders / {s['dc_images']} images; "
        f"strong folders (top1_share>=0.5 and matched>=3): {s['folders_strong']} "
        f"({s['folders_strong_share']:.1%})",
        f"calibrated image matches (best_cos>=tau): {s['matched_images']} "
        f"({s['matched_images_share']:.1%}); cross-coser among them "
        f"{s['matched_cross_coser']} ({s['matched_cross_coser_share']:.1%}); "
        f"identity-backed {s['matched_identity']}",
        f"cross-coser top1 (all images): {s['folders_cross_coser']} folders "
        f"({s['folders_cross_coser_share']:.1%}), "
        f"{s['images_cross_coser']} images ({s['images_cross_coser_share']:.1%})",
    ]
    if final.get("available"):
        lines.append(f"top1 vs final clustering ({final['clustering']}): "
                     f"{final['folders_agree']}/{final['folders_compared']} folders agree "
                     f"({final['folders_agree'] / final['folders_compared']:.1%}), "
                     f"{final['images_agree']}/{final['images_compared']} images "
                     f"({final['images_agree'] / final['images_compared']:.1%})")
    else:
        lines.append(f"top1 vs final clustering ({final.get('clustering')}): not available")
    pairs = c.get("pairs") or {}
    if pairs:
        lines.append(f"pair score (clustering {final.get('clustering')}): "
                     f"{pairs.get('rows', 0)} (D/C part, U folder) pairs, fpr {pairs.get('fpr')}")
        for b in pairs.get("buckets", []):
            lines.append(
                f"  size {b['bucket']:>3}: threshold {b['threshold']:.4f}  "
                f"recall {b['positive_recall']:.1%}  same-coser FPR {b['same_coser_fpr']:.2%}  "
                f"cross-coser FPR {b['cross_coser_fpr']:.2%}  "
                f"(pos {b['positives']}, same-neg {b['same_negatives']}, "
                f"cross-neg {b['cross_negatives']})")
        verdicts = (pairs.get("summary") or {}).get("verdicts", {})
        if verdicts:
            lines.append("  verdicts: " + "  ".join(
                f"{v} {verdicts[v]['rows']} rows/{verdicts[v]['images']} images"
                for v in VERDICTS))
    return "\n".join(lines)
