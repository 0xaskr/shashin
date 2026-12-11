"""Evaluation of a clustering against the owner's folders.

The owner's user folders give the labels (``shashin.cluster.truth``); this module
scores a ``Clustering`` on *labelled* images only. Downloads and collections are
unlabelled, so they never count as mistakes; instead a separate view asks what a
clustering managed to pull into labelled sets from the unlabelled mass.

Metrics, all on the evaluated items (one item = one photograph group when
``photo_groups`` is given, else one image):

* B-cubed precision/recall/F1 (each item scores its own cluster and true set);
* pairwise precision/recall over pairs of items;
* ARI, NMI, homogeneity, completeness, V-measure (scikit-learn);
* split budget: for every true set, how many clusters it takes to cover 90% of it;
* purity of every predicted cluster;
* the worst over-merges (one cluster holding several true sets) and splits (one true
  set spread over several clusters);
* the cross-folder view: of the clusters that hold both labelled (U) and unlabelled
  (download/collection) images, how many unlabelled images were attached.

Noise is treated as singleton clusters everywhere, so leaving images unclustered
costs recall but never merges them into one giant "noise set".

``evaluate`` is pure and returns a JSON-serialisable dict; ``write_reports`` writes it
(plus CSV tables) under a directory, normally ``<workdir>/eval/<clustering name>/``,
which is where the real folder names belong.
"""
from __future__ import annotations

import csv
import json
import os
from collections import Counter, defaultdict

import numpy as np

from .truth import Truth

NOISE = -1
TOP = 20            # rows kept in the worst-case tables
SETS_IN_ROW = 8     # true sets spelled out per over-merge row


# --------------------------------------------------------------- items
def _items(clustering, truth: Truth, photo_groups: dict[str, str] | None = None):
    """(representative rel, predicted cluster, true label) per evaluated item.

    Only labelled images that the clustering was actually run on (present in
    ``clustering.assign``) are scored: a clustering of a subset must not be punished
    for the images of the library that were never its input. The rest is reported as
    ``labelled_outside_input``.
    """
    covered = set(clustering.assign)
    label_of = {r: lab for r, lab in truth.label_of.items() if r in covered}
    if not photo_groups:
        return [(r, int(clustering.of(r)), label_of[r]) for r in sorted(label_of)]
    groups: dict[str, list[str]] = defaultdict(list)
    for r in sorted(label_of):
        groups[photo_groups.get(r, "\0" + r)].append(r)
    out = []
    for rels in groups.values():
        preds = [int(clustering.of(r)) for r in rels]
        pred = next((p for p in preds if p >= 0), NOISE)
        trues = Counter(label_of[r] for r in rels)
        true = min(trues, key=lambda t: (-trues[t], t))
        out.append((rels[0], pred, true))
    out.sort(key=lambda it: it[0])
    return out


def _singleton(labels) -> np.ndarray:
    """Label array where every noise item gets its own cluster id."""
    labels = np.asarray(labels, np.int64).copy()
    nxt = int(labels.max(initial=-1)) + 1
    idx = np.nonzero(labels < 0)[0]
    labels[idx] = np.arange(nxt, nxt + len(idx), dtype=np.int64)
    return labels


def _contingency(pred, true):
    pc: Counter = Counter()
    tc: Counter = Counter()
    pair: Counter = Counter()
    for p, t in zip(pred, true):
        pc[p] += 1
        tc[t] += 1
        pair[(p, t)] += 1
    return pc, tc, pair


# --------------------------------------------------------------- metrics
def b_cubed(pred, true) -> dict:
    """B-cubed precision/recall/F1 over items (noise counted as singleton clusters)."""
    pred = _singleton(pred)
    n = len(pred)
    if n == 0:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}
    pc, tc, pair = _contingency(pred, true)
    p = sum(v * v / pc[a] for (a, _), v in pair.items()) / n
    r = sum(v * v / tc[b] for (_, b), v in pair.items()) / n
    return {"precision": float(p), "recall": float(r),
            "f1": float(0.0 if p + r == 0 else 2 * p * r / (p + r))}


def pairwise(pred, true) -> dict:
    """Pairwise precision/recall/F1 (noise counted as singleton clusters)."""
    pred = _singleton(pred)
    pc, tc, pair = _contingency(pred, true)
    pred_pairs = sum(c * (c - 1) // 2 for c in pc.values())
    true_pairs = sum(c * (c - 1) // 2 for c in tc.values())
    both = sum(c * (c - 1) // 2 for c in pair.values())
    p = 1.0 if pred_pairs == 0 else both / pred_pairs
    r = 1.0 if true_pairs == 0 else both / true_pairs
    return {"precision": float(p), "recall": float(r),
            "f1": float(0.0 if p + r == 0 else 2 * p * r / (p + r))}


def sklearn_metrics(pred, true) -> dict:
    """ARI, NMI, homogeneity, completeness, V-measure (scikit-learn, lazy import)."""
    from sklearn.metrics import (adjusted_rand_score, homogeneity_completeness_v_measure,
                                 normalized_mutual_info_score)
    codes = {t: i for i, t in enumerate(sorted(set(true)))}
    t = np.array([codes[x] for x in true], np.int64)
    p = _singleton(pred)
    h, c, v = homogeneity_completeness_v_measure(t, p)
    return {"ari": float(adjusted_rand_score(t, p)),
            "nmi": float(normalized_mutual_info_score(t, p)),
            "homogeneity": float(h), "completeness": float(c), "v_measure": float(v)}


def _set_split_rows(pred, true, min_coverage: float = 0.90):
    """Per true set: how many clusters cover 90% of it, and where its items went."""
    rows = []
    by_true: dict[str, list[int]] = defaultdict(list)
    for p, t in zip(pred, true):
        by_true[t].append(int(p))
    for t, ps in by_true.items():
        cnt = Counter(ps)
        noise = int(cnt.pop(NOISE, 0))
        sizes = sorted(cnt.values(), reverse=True)
        total = len(ps)
        cum, k = 0, 0
        for n in sizes:
            cum += n
            k += 1
            if cum >= min_coverage * total:
                break
        reached = cum >= min_coverage * total
        clusters = sorted(cnt.items(), key=lambda kv: (-kv[1], kv[0]))
        rows.append({
            "label": t, "items": total, "noise": noise,
            "predicted_clusters": len(clusters),
            "clusters_90": int(k) if reached else len(clusters),
            "reaches_90": bool(reached),
            "largest_share": round(sizes[0] / total, 4) if sizes else 0.0,
            "top_clusters": [[int(c), int(n)] for c, n in clusters[:5]],
        })
    rows.sort(key=lambda r: (-r["clusters_90"], -r["noise"], r["label"]))
    return rows


def _purity_rows(pred, true):
    rows = []
    by_pred: dict[int, list[str]] = defaultdict(list)
    for p, t in zip(pred, true):
        if p >= 0:
            by_pred[p].append(t)
    for p, ts in by_pred.items():
        cnt = Counter(ts)
        top, n_top = min(cnt.items(), key=lambda kv: (-kv[1], kv[0]))
        rows.append({"cluster": int(p), "items": len(ts), "purity": round(n_top / len(ts), 4),
                     "dominant": top, "n_sets": len(cnt),
                     "sets": dict(sorted(cnt.items(), key=lambda kv: (-kv[1], kv[0])))})
    rows.sort(key=lambda r: (r["purity"], -r["items"], r["cluster"]))
    return rows


def _cross_folder(clustering, truth: Truth) -> dict:
    """What labelled clusters pulled in from download and collection folders."""
    covered = set(clustering.assign)
    labelled: Counter = Counter()       # cluster -> labelled images
    per_cluster_set: dict[int, Counter] = defaultdict(Counter)  # cluster -> true set counts
    for r, lab in truth.label_of.items():
        if r not in covered:
            continue
        p = int(clustering.of(r))
        if p >= 0:
            labelled[p] += 1
            per_cluster_set[p][lab] += 1
    unl: dict[str, Counter] = {"download": Counter(), "collection": Counter()}
    totals: Counter = Counter()
    for r, why in truth.unlabeled.items():
        if r not in covered or why not in unl:
            continue
        totals[why] += 1
        p = int(clustering.of(r))
        if p >= 0:
            unl[why][p] += 1
    attached = {tier: sum(c.values()) for tier, c in unl.items()}
    clusters = set(labelled) & (set(unl["download"]) | set(unl["collection"]))
    dominant: dict[int, str] = {
        c: (min(per_cluster_set[c].items(), key=lambda kv: (-kv[1], kv[0]))[0]
            if per_cluster_set.get(c) else "")
        for c in clusters}
    rows = []
    for c in clusters:
        n_unl = unl["download"][c] + unl["collection"][c]
        lab = labelled[c]
        rows.append({"cluster": int(c), "labelled_images": int(lab),
                     "download_attached": int(unl["download"][c]),
                     "collection_attached": int(unl["collection"][c]),
                     "unlabeled_attached": int(n_unl),
                     "unlabeled_per_labelled": round(n_unl / lab, 3) if lab else 0.0,
                     "dominant_set": dominant[c]})
    rows.sort(key=lambda r: (-r["unlabeled_attached"], -r["labelled_images"], r["cluster"]))
    return {
        "unlabeled_totals": {k: int(v) for k, v in sorted(totals.items())},
        "unlabeled_clustered": {k: int(v) for k, v in sorted(attached.items())},
        "unlabeled_clustered_share": {k: round(attached[k] / totals[k], 4) if totals[k] else 0.0
                                      for k in totals},
        "clusters_mixing": len(clusters),
        "unlabeled_attached_to_labelled": int(sum(r["unlabeled_attached"] for r in rows)),
        "rows": rows,
    }


# --------------------------------------------------------------- identity links
def _majority_folder(clustering, truth: Truth, covered: set[str]) -> dict[int, str]:
    """cluster -> the true folder most of its labelled images come from."""
    per_cluster: dict[int, Counter] = defaultdict(Counter)
    for r, lab in truth.label_of.items():
        if r not in covered:
            continue
        p = int(clustering.of(r))
        if p >= 0:
            per_cluster[p][lab] += 1
    return {c: min(cnt.items(), key=lambda kv: (-kv[1], kv[0]))[0]
            for c, cnt in per_cluster.items()}


def photo_identity_links(clustering, truth: Truth,
                         photo_groups: dict[str, str] | None) -> dict:
    """Independent check from verified photograph identity, not from similarity.

    ``photos/groups.csv`` joins copies of one photograph. A group that holds a
    user-folder (labelled) image *and* a download/collection copy tells us where that
    scattered copy belongs. For every such unlabelled image we report whether it
    landed

    * in the same cluster as its user-folder partner, and
    * in a cluster whose majority user folder (by labelled images) is the partner's
      folder.

    The first share is strict (the cluster must be the partner's own); the second
    allows the cluster to be dominated by the right set even when the partner itself
    is noise or a different cluster of the same set. Both denominators are the number
    of scattered copies that have a verified user-folder partner.
    """
    if not photo_groups:
        return {"available": False, "reason": "no photo groups (photos/groups.csv)"}
    covered = set(clustering.assign)
    groups: dict[str, list[str]] = defaultdict(list)
    for r, g in photo_groups.items():
        if r in covered:
            groups[g].append(r)
    majority = _majority_folder(clustering, truth, covered)
    links = same = majority_hit = noise = 0
    per_tier: dict[str, Counter] = {"download": Counter(), "collection": Counter()}
    missed: list[dict] = []
    for g, rels in groups.items():
        partners = [r for r in rels if r in truth.label_of]
        scattered = [r for r in rels if truth.unlabeled.get(r) in ("download", "collection")]
        if not partners or not scattered:
            continue
        labels = Counter(truth.label_of[r] for r in partners)
        partner_label = min(labels.items(), key=lambda kv: (-kv[1], kv[0]))[0]
        partner_clusters = {int(clustering.of(r)) for r in partners} - {NOISE}
        for r in scattered:
            links += 1
            tier = truth.unlabeled[r]
            c = int(clustering.of(r))
            hit = c != NOISE and c in partner_clusters
            hit_major = c != NOISE and majority.get(c) == partner_label
            per_tier[tier]["links"] += 1
            if hit:
                same += 1
                per_tier[tier]["same_cluster"] += 1
            if hit_major:
                majority_hit += 1
                per_tier[tier]["majority_folder"] += 1
            if c == NOISE:
                noise += 1
                per_tier[tier]["noise"] += 1
            if not (hit and hit_major):
                missed.append({"group": g, "scattered": r, "tier": tier,
                               "partner": sorted(partners)[0], "partner_label": partner_label,
                               "cluster": c, "same_cluster": bool(hit),
                               "majority_folder": bool(hit_major)})
    missed.sort(key=lambda r: (r["same_cluster"], r["majority_folder"], r["scattered"]))
    tiers = {}
    for tier, cnt in per_tier.items():
        n_t = int(cnt["links"])
        tiers[tier] = {
            "links": n_t,
            "same_cluster": int(cnt["same_cluster"]),
            "same_cluster_share": round(cnt["same_cluster"] / n_t, 4) if n_t else 0.0,
            "majority_folder": int(cnt["majority_folder"]),
            "majority_folder_share": round(cnt["majority_folder"] / n_t, 4) if n_t else 0.0,
            "noise": int(cnt["noise"]),
        }
    return {
        "available": True,
        "groups": int(sum(1 for rels in groups.values()
                          if any(r in truth.label_of for r in rels)
                          and any(truth.unlabeled.get(r) in per_tier for r in rels))),
        "links": links,
        "same_cluster": same,
        "same_cluster_share": round(same / links, 4) if links else 0.0,
        "majority_folder": majority_hit,
        "majority_folder_share": round(majority_hit / links, 4) if links else 0.0,
        "scattered_noise": noise,
        "scattered_noise_share": round(noise / links, 4) if links else 0.0,
        "per_tier": tiers,
        "missed": missed[:TOP * 4],
        "missed_total": len(missed),
    }


# --------------------------------------------------------------- truth exclusions
def truth_exclusions(truth: Truth) -> dict:
    """Folders withdrawn from the truth, by reason; multi-set folders are listed (C3).

    ``multi_set_dirs`` folders hold several sets by name: that is a different case
    from the owner's one-folder-one-set rule, so they stay unlabelled and are listed
    explicitly instead of being scored.
    """
    per_reason: dict[str, Counter] = defaultdict(Counter)
    for r, why in truth.unlabeled.items():
        per_reason[why][r.rsplit("/", 1)[0] if "/" in r else ""] += 1
    multi = [{"folder": d, "images": n}
             for d, n in sorted(per_reason.get("multi-set", {}).items())]
    by_reason = {why: {"folders": len(c), "images": sum(c.values())}
                 for why, c in sorted(per_reason.items())}
    return {"multi_set": multi, "multi_set_folders": len(multi),
            "multi_set_images": sum(m["images"] for m in multi), "by_reason": by_reason}


# --------------------------------------------------------------- holdout check
def _holdout_metrics(clustering, truth: Truth, holdout: dict[str, set[str]]) -> dict:
    """Where did the images hidden from the owner-folder must-link land? (C1 check)

    The owner folder's own cluster is the cluster that holds most of its *kept* images,
    and a cluster's majority folder is read from its *kept* labelled images, so the
    held-out images never define their own answer.
    """
    covered = set(clustering.assign)
    held_all = set().union(*holdout.values()) if holdout else set()
    kept_label = {r: lab for r, lab in truth.label_of.items() if r in covered and r not in held_all}
    per_cluster: dict[int, Counter] = defaultdict(Counter)
    for r, label in kept_label.items():
        c = int(clustering.of(r))
        if c != NOISE:
            per_cluster[c][label] += 1
    majority = {c: min(cnt.items(), key=lambda kv: (-kv[1], kv[0]))[0]
                for c, cnt in per_cluster.items()}
    own: dict[str, int | None] = {}
    for folder, rels in truth.sets.items():
        counts = Counter(int(clustering.of(r)) for r in rels
                         if r in covered and r not in held_all and int(clustering.of(r)) != NOISE)
        own[folder] = min(counts.items(), key=lambda kv: (-kv[1], kv[0]))[0] if counts else None
    rows = []
    images = own_hits = maj_hits = 0
    folders = folders_recovered = 0
    for folder in sorted(holdout):
        held = sorted(r for r in holdout[folder] if r in covered and r in truth.label_of)
        if not held:
            continue
        n = len(held)
        f_own = f_maj = 0
        for r in held:
            images += 1
            p = int(clustering.of(r))
            if own.get(folder) is not None and p != NOISE and p == own[folder]:
                own_hits += 1
                f_own += 1
            if p != NOISE and majority.get(p) == folder:
                maj_hits += 1
                f_maj += 1
        folders += 1
        if f_own * 2 >= n:
            folders_recovered += 1
        rows.append({"label": folder, "heldout": n, "own_cluster": f_own,
                     "majority_folder": f_maj,
                     "own_share": round(f_own / n, 4) if n else 0.0})
    rows.sort(key=lambda r: (r["own_share"], -r["heldout"], r["label"]))
    return {
        "images": images,
        "folders": folders,
        "folders_recovered": folders_recovered,
        "own_cluster": own_hits,
        "own_cluster_share": round(own_hits / images, 4) if images else 0.0,
        "majority_folder": maj_hits,
        "majority_folder_share": round(maj_hits / images, 4) if images else 0.0,
        "per_folder": rows,
    }


# --------------------------------------------------------------- evaluate
def evaluate(clustering, truth: Truth, catalog=None,
             photo_groups: dict[str, str] | None = None,
             holdout: dict[str, set[str]] | None = None,
             holdout_meta: dict | None = None) -> dict:
    """Score ``clustering`` against ``truth`` on labelled images/items only."""
    items = _items(clustering, truth, photo_groups)
    pd = np.array([p for _, p, _ in items], np.int64)
    td = [t for _, _, t in items]
    n = len(items)

    covered = set(clustering.assign)
    inside = [r for r in truth.label_of if r in covered]
    pred_clustered = int((pd >= 0).sum())
    noise_items = n - pred_clustered
    noise_img = sum(1 for r in inside if int(clustering.of(r)) < 0)
    n_labelled_img = len(inside)

    result: dict = {
        "items": n,
        "labelled_images": n_labelled_img,
        "truth_labelled_images": len(truth.label_of),
        "labelled_outside_input": len(truth.label_of) - n_labelled_img,
        "photo_groups_counted_once": bool(photo_groups),
        "metrics": {},
        "noise": {
            "labelled_images_noise": int(noise_img),
            "labelled_image_noise_rate": round(noise_img / n_labelled_img, 4) if n_labelled_img else 0.0,
            "item_noise": int(noise_items),
            "item_noise_rate": round(noise_items / n, 4) if n else 0.0,
        },
        "coverage": {
            "items_clustered": pred_clustered,
            "items_clustered_share": round(pred_clustered / n, 4) if n else 0.0,
            "truth_sets": len(truth.sets),
            "truth_sets_represented": 0,
            "images_input": len(clustering.assign),
        },
        "clusters": {},
        "purity": {},
        "over_merges": [],
        "splits": [],
        "split_budget": {},
        "truth_sets": [],
        "cross_folder": {},
        "identity_links": {},
        "holdout": {},
        "truth_exclusions": truth_exclusions(truth),
        "truth_meta": dict(truth.meta),
        "clustering_meta": dict(clustering.meta),
    }
    if n == 0:
        result["warning"] = "no labelled images"
        return result

    result["metrics"].update(b_cubed(pd, td))
    result["metrics"].update({"pairwise_" + k: v for k, v in pairwise(pd, td).items()})
    result["metrics"].update(sklearn_metrics(pd, td))

    # clusters (all images, labelled or not)
    sizes = np.array([len(c.members) for c in clustering.clusters], np.int64)
    result["clusters"] = {
        "total": int(len(sizes)),
        "with_labelled_items": int(len(set(pd[pd >= 0].tolist()))),
        "size_mean": round(float(sizes.mean()), 2) if len(sizes) else 0.0,
        "size_median": float(np.median(sizes)) if len(sizes) else 0.0,
        "size_max": int(sizes.max()) if len(sizes) else 0,
        "size_p90": float(np.percentile(sizes, 90)) if len(sizes) else 0.0,
    }

    # split budget per true set
    split_rows = _set_split_rows(pd, td)
    result["truth_sets"] = split_rows
    result["coverage"]["truth_sets_represented"] = sum(
        1 for r in split_rows if r["predicted_clusters"] > 0 and r["items"] > r["noise"])
    reach = [r["clusters_90"] for r in split_rows]
    result["split_budget"] = {
        "mean_clusters_90": round(float(np.mean(reach)), 3) if reach else 0.0,
        "median_clusters_90": float(np.median(reach)) if reach else 0.0,
        "sets_covered_by_one": int(sum(1 for r in reach if r == 1)),
        "sets_with_noise": int(sum(1 for r in split_rows if r["noise"] > 0)),
        "sets_reaching_90": int(sum(1 for r in split_rows if r["reaches_90"])),
    }
    result["splits"] = split_rows[:TOP]

    # purity of predicted clusters
    purity_rows = _purity_rows(pd, td)
    if purity_rows:
        tot = sum(r["items"] for r in purity_rows)
        good = sum(r["purity"] * r["items"] for r in purity_rows)
        vals = sorted(r["purity"] for r in purity_rows)
        result["purity"] = {
            "mean": round(float(good / tot), 4),
            "median": float(np.median(vals)),
            "clusters": len(purity_rows),
            "clusters_pure": int(sum(1 for r in purity_rows if r["purity"] >= 0.99)),
            "clusters_mixed": int(sum(1 for r in purity_rows if r["n_sets"] > 1)),
            "rows": purity_rows,
        }

    # over-merges: predicted clusters that mix several true sets
    over = []
    for row in purity_rows:
        if row["n_sets"] < 2:
            continue
        sets = list(row["sets"].items())[:SETS_IN_ROW]
        over.append({"cluster": row["cluster"], "items": row["items"],
                     "labelled_items": row["items"], "purity": row["purity"],
                     "n_truth_sets": row["n_sets"],
                     "dominant_set": row["dominant"],
                     "sets": {k: int(v) for k, v in sets}})
    over.sort(key=lambda r: (-(r["items"] - int(next(iter(r["sets"].values())))), -r["items"], r["cluster"]))
    result["over_merges"] = over[:TOP]

    result["cross_folder"] = _cross_folder(clustering, truth)
    result["identity_links"] = photo_identity_links(clustering, truth, photo_groups)
    if holdout:
        ho = _holdout_metrics(clustering, truth, holdout)
        ho.update(holdout_meta or {})
        result["holdout"] = ho
    return result


# --------------------------------------------------------------- reports
def _write_csv(path: str, rows: list[dict], columns: list[str]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def _json_cell(v) -> str:
    return json.dumps(v, ensure_ascii=False)


def write_reports(result: dict, folder: str) -> list[str]:
    """Write ``result`` as JSON plus CSV tables; returns the files written."""
    os.makedirs(folder, exist_ok=True)
    files = []
    mp = os.path.join(folder, "metrics.json")
    with open(mp, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=1)
    files.append(mp)

    sp = os.path.join(folder, "truth_sets.csv")
    _write_csv(sp, [{**r, "top_clusters": _json_cell(r["top_clusters"])}
                    for r in result.get("truth_sets", [])],
               ["label", "items", "noise", "predicted_clusters", "clusters_90",
                "reaches_90", "largest_share", "top_clusters"])
    files.append(sp)

    op = os.path.join(folder, "over_merge.csv")
    _write_csv(op, [{**r, "sets": _json_cell(r["sets"])} for r in result.get("over_merges", [])],
               ["cluster", "items", "purity", "n_truth_sets", "dominant_set", "sets"])
    files.append(op)

    pp = os.path.join(folder, "cluster_purity.csv")
    _write_csv(pp, [{**r, "sets": _json_cell(r["sets"])} for r in result.get("purity", {}).get("rows", [])],
               ["cluster", "items", "purity", "dominant", "n_sets", "sets"])
    files.append(pp)

    cp = os.path.join(folder, "cross_folder.csv")
    _write_csv(cp, result.get("cross_folder", {}).get("rows", []),
               ["cluster", "labelled_images", "download_attached", "collection_attached",
                "unlabeled_attached", "unlabeled_per_labelled", "dominant_set"])
    files.append(cp)

    il = result.get("identity_links", {})
    if il.get("available"):
        ip = os.path.join(folder, "identity_links_missed.csv")
        _write_csv(ip, il.get("missed", []),
                   ["group", "scattered", "tier", "partner", "partner_label",
                    "cluster", "same_cluster", "majority_folder"])
        files.append(ip)

    ho = result.get("holdout", {})
    if ho:
        hp = os.path.join(folder, "holdout.csv")
        _write_csv(hp, ho.get("per_folder", []),
                   ["label", "heldout", "own_cluster", "majority_folder", "own_share"])
        files.append(hp)

    ex = result.get("truth_exclusions", {}).get("multi_set", [])
    if ex:
        ep = os.path.join(folder, "truth_excluded.csv")
        _write_csv(ep, [{"folder": m["folder"], "reason": "multi-set", "images": m["images"]}
                        for m in ex], ["folder", "reason", "images"])
        files.append(ep)

    tpath = os.path.join(folder, "summary.txt")
    with open(tpath, "w", encoding="utf-8") as f:
        f.write(summary_text(result))
    files.append(tpath)
    return files


def summary_text(result: dict) -> str:
    """A short human-readable report (real folder names appear in the work dir only)."""
    m = result.get("metrics", {})
    lines = [
        f"items {result.get('items', 0)}  labelled images {result.get('labelled_images', 0)}  "
        f"(truth total {result.get('truth_labelled_images', 0)})",
        f"B-cubed P {m.get('precision', 0):.4f}  R {m.get('recall', 0):.4f}  F1 {m.get('f1', 0):.4f}",
        f"pairwise P {m.get('pairwise_precision', 0):.4f}  R {m.get('pairwise_recall', 0):.4f}  "
        f"F1 {m.get('pairwise_f1', 0):.4f}",
        f"ARI {m.get('ari', 0):.4f}  NMI {m.get('nmi', 0):.4f}  "
        f"hom {m.get('homogeneity', 0):.4f}  comp {m.get('completeness', 0):.4f}",
        f"noise rate {result.get('noise', {}).get('item_noise_rate', 0):.4f}  "
        f"clusters {result.get('clusters', {}).get('total', 0)}  "
        f"max size {result.get('clusters', {}).get('size_max', 0)}",
        f"purity mean {result.get('purity', {}).get('mean', 0):.4f}  "
        f"split budget mean {result.get('split_budget', {}).get('mean_clusters_90', 0):.2f}",
        f"cross-folder: {result.get('cross_folder', {}).get('clusters_mixing', 0)} clusters mix "
        f"labelled and unlabelled; "
        f"{result.get('cross_folder', {}).get('unlabeled_attached_to_labelled', 0)} unlabelled attached",
    ]
    il = result.get("identity_links", {})
    if il.get("available"):
        lines.append(
            f"identity links: {il.get('links', 0)} scattered copies with a user-folder partner; "
            f"same cluster {il.get('same_cluster_share', 0):.1%} "
            f"({il.get('same_cluster', 0)}), majority folder "
            f"{il.get('majority_folder_share', 0):.1%} ({il.get('majority_folder', 0)}), "
            f"noise {il.get('scattered_noise_share', 0):.1%}")
    outside = result.get("labelled_outside_input", 0)
    if outside:
        lines.append(f"labelled images outside the clustering input: {outside}")
    ho = result.get("holdout", {})
    if ho:
        frac = f"{ho.get('fraction', 0):.0%}" if ho.get("fraction") else "?"
        lines.append(
            f"holdout {frac} (seed {ho.get('seed', 0)}): {ho.get('images', 0)} held-out images "
            f"of {ho.get('folders', 0)} owner folders; own cluster "
            f"{ho.get('own_cluster_share', 0):.1%} ({ho.get('own_cluster', 0)}), "
            f"majority U folder {ho.get('majority_folder_share', 0):.1%} "
            f"({ho.get('majority_folder', 0)}); "
            f"{ho.get('folders_recovered', 0)} folders mostly recovered")
    ex = result.get("truth_exclusions", {})
    if ex:
        lines.append(f"truth: {ex.get('multi_set_folders', 0)} multi-set folders "
                     f"({ex.get('multi_set_images', 0)} images) withdrawn from the truth (C3)")
    return "\n".join(lines) + "\n"
