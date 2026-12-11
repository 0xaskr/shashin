"""Synthetic tests for clustering evaluation: metrics, reports, sweep parsing."""
import csv
import json

import numpy as np
import pytest

from shashin.catalog import Catalog, MediaFile
from shashin.cluster.base import Clustering
from shashin.cluster.evaluate import (b_cubed, evaluate, pairwise, sklearn_metrics,
                                      summary_text, write_reports)
from shashin.cluster.truth import truth_sets
from shashin.commands.cluster import (apply_overrides, combo_name, known_options,
                                      parse_overrides, sweep_combos, typed)
from shashin.config import Config

CORE = "CoserA/Char_Work"


# --------------------------------------------------------------- hand-computed
def test_b_cubed_hand_computed():
    true = ["A", "A", "B", "B"]
    pred = [0, 0, 0, 1]          # B's 3rd item pulled into A's cluster
    m = b_cubed(pred, true)
    assert m["precision"] == pytest.approx(2.6667 / 4, abs=1e-4)
    assert m["recall"] == pytest.approx(0.75)
    assert m["f1"] == pytest.approx(2 * (2.6667 / 4) * 0.75 / ((2.6667 / 4) + 0.75), abs=1e-4)


def test_pairwise_hand_computed():
    m = pairwise([0, 0, 0, 1], ["A", "A", "B", "B"])
    assert m["precision"] == pytest.approx(1 / 3)      # 3 predicted pairs, 1 correct
    assert m["recall"] == pytest.approx(1 / 2)         # 2 true pairs, 1 found


def test_noise_is_a_singleton_not_one_big_cluster():
    true = ["A", "B", "A"]
    m = b_cubed([-1, -1, 0], true)
    assert m["precision"] == pytest.approx(1.0)
    assert m["recall"] == pytest.approx(2 / 3)           # A's second image was left alone
    p = pairwise([-1, -1, 0], true)
    assert p["precision"] == pytest.approx(1.0)        # no predicted pair can be wrong
    assert p["recall"] == pytest.approx(0.0)


def test_perfect_clustering_scores_one():
    m = sklearn_metrics([0, 0, 1, 1], ["A", "A", "B", "B"])
    assert m["ari"] == pytest.approx(1.0)
    assert m["nmi"] == pytest.approx(1.0)
    assert m["homogeneity"] == pytest.approx(1.0)
    assert m["completeness"] == pytest.approx(1.0)


def test_empty_input():
    assert b_cubed([], []) == {"precision": 0.0, "recall": 0.0, "f1": 0.0}


# --------------------------------------------------------------- fixtures
def _truth_case():
    """Two labelled user sets (6 each) plus an unlabelled download of set A (3)."""
    rows = [(f"{CORE}/OutfitA/{i}.jpg", "2024-01-01 10:00:00") for i in range(6)]
    rows += [(f"{CORE}/OutfitB/{i}.jpg", "2024-02-02 10:00:00") for i in range(6)]
    rows += [(f"{CORE}/Download [30P]/{i}.jpg", "2024-01-01 10:00:00") for i in range(3)]
    cfg = Config()
    cfg.workdir = "/nonexistent-shashin-work"
    cat = Catalog(MediaFile(rel=r, kind="image", taken=t) for r, t in rows)
    return cfg, cat, truth_sets(cfg, cat)


def _cl(assign: dict):
    return Clustering.from_assign(assign)


def _all(prefix, n):
    return [f"{prefix}/{i}.jpg" for i in range(n)]


def _noise(rels: list[str]) -> dict:
    return {r: -1 for r in rels}


def test_evaluate_perfect_clustering_and_cross_folder():
    _, _, truth = _truth_case()
    a = f"{CORE}/OutfitA"
    b = f"{CORE}/OutfitB"
    dl = f"{CORE}/Download [30P]"
    assign = {r: 0 for r in _all(a, 6)}
    assign.update({r: 0 for r in _all(dl, 3)})
    assign.update({r: 1 for r in _all(b, 6)})
    res = evaluate(_cl(assign), truth)
    m = res["metrics"]
    assert m["precision"] == pytest.approx(1.0) and m["recall"] == pytest.approx(1.0)
    assert m["f1"] == pytest.approx(1.0) and m["ari"] == pytest.approx(1.0)
    assert res["noise"]["labelled_image_noise_rate"] == pytest.approx(0.0)
    assert res["items"] == 12 and res["labelled_images"] == 12
    assert res["split_budget"]["mean_clusters_90"] == pytest.approx(1.0)
    cross = res["cross_folder"]
    assert cross["clusters_mixing"] == 1
    assert cross["unlabeled_attached_to_labelled"] == 3
    assert cross["unlabeled_totals"] == {"download": 3}
    assert cross["rows"][0]["dominant_set"] == a


def test_over_merge_and_split_are_reported():
    _, _, truth = _truth_case()
    a = f"{CORE}/OutfitA"
    b = f"{CORE}/OutfitB"
    assign = {r: 0 for r in _all(a, 6)[:3]}          # half of A with B: an over-merge
    assign.update({r: 0 for r in _all(b, 6)[:3]})
    assign.update({r: 1 for r in _all(a, 6)[3:]})    # the other half of A elsewhere: a split
    assign.update(_noise(_all(b, 6)[3:]))
    res = evaluate(_cl(assign), truth)
    over = res["over_merges"]
    assert len(over) == 1
    assert over[0]["cluster"] == 0
    assert over[0]["n_truth_sets"] == 2
    assert over[0]["sets"] == {a: 3, b: 3}
    assert any(r["label"] == a and r["clusters_90"] == 2 for r in res["splits"])
    assert res["metrics"]["precision"] < 1.0 and res["metrics"]["recall"] < 1.0
    # cluster 1 holds half of A: it is pure but incomplete
    assert res["purity"]["clusters_mixed"] == 1


def test_noise_rounds_are_reported():
    _, _, truth = _truth_case()
    a = f"{CORE}/OutfitA"
    b = f"{CORE}/OutfitB"
    assign = {r: 0 for r in _all(a, 6)}
    assign.update(_noise(_all(b, 6)))               # set B was left as noise
    res = evaluate(_cl(assign), truth)
    assert res["noise"]["labelled_images_noise"] == 6
    assert res["coverage"]["items_clustered"] == 6
    assert res["coverage"]["truth_sets_represented"] == 1


def test_images_outside_the_clustering_input_are_reported_not_scored():
    _, _, truth = _truth_case()
    a = f"{CORE}/OutfitA"
    res = evaluate(_cl({r: 0 for r in _all(a, 6)}), truth)
    assert res["items"] == 6 and res["labelled_images"] == 6
    assert res["labelled_outside_input"] == 6 and res["truth_labelled_images"] == 12
    assert res["noise"]["labelled_images_noise"] == 0


def test_photo_groups_are_counted_once():
    _, _, truth = _truth_case()
    a = f"{CORE}/OutfitA"
    b = f"{CORE}/OutfitB"
    assign = {r: 0 for r in _all(a, 6)}
    assign.update({r: 1 for r in _all(b, 6)})
    groups = {f"{a}/0.jpg": "g1", f"{a}/1.jpg": "g1"}       # two versions of one photograph
    raw = evaluate(_cl(assign), truth)
    dedup = evaluate(_cl(assign), truth, photo_groups=groups)
    assert raw["items"] == 12 and dedup["items"] == 11
    assert dedup["photo_groups_counted_once"] is True
    assert dedup["metrics"]["precision"] == pytest.approx(1.0)


def test_reports_are_written(tmp_path):
    _, _, truth = _truth_case()
    a = f"{CORE}/OutfitA"
    b = f"{CORE}/OutfitB"
    assign = {r: 0 for r in _all(a, 6)}
    assign.update(_noise(_all(b, 6)))
    res = evaluate(_cl(assign), truth)
    files = write_reports(res, str(tmp_path / "eval"))
    names = {f.rsplit("/", 1)[-1] for f in files}
    assert {"metrics.json", "truth_sets.csv", "over_merge.csv", "cluster_purity.csv",
            "cross_folder.csv", "summary.txt"} <= names
    loaded = json.loads((tmp_path / "eval" / "metrics.json").read_text(encoding="utf-8"))
    assert loaded["items"] == 12
    rows = list(csv.DictReader((tmp_path / "eval" / "truth_sets.csv").open(encoding="utf-8")))
    assert {r["label"] for r in rows} == {a, f"{CORE}/OutfitB"}
    assert "B-cubed" in (tmp_path / "eval" / "summary.txt").read_text(encoding="utf-8")
    assert "B-cubed" in summary_text(res)


def test_photo_identity_links_check(tmp_path):
    cfg, cat, truth = _truth_case()
    a = f"{CORE}/OutfitA"
    b = f"{CORE}/OutfitB"
    dl = f"{CORE}/Download [30P]"
    # two verified photographs existing both in a user folder and as a download copy
    groups = {f"{a}/0.jpg": "g1", f"{dl}/0.jpg": "g1",
              f"{a}/1.jpg": "g2", f"{dl}/1.jpg": "g2"}
    assign = {r: 0 for r in _all(a, 6)}
    assign.update({r: 1 for r in _all(b, 6)})
    assign.update({r: 2 for r in _all(dl, 3)[2:]})
    assign[f"{dl}/0.jpg"] = 0          # copy joined its user-folder partner's cluster
    assign[f"{dl}/1.jpg"] = -1         # copy left as noise
    res = evaluate(_cl(assign), truth, photo_groups=groups)
    il = res["identity_links"]
    assert il["available"] is True and il["groups"] == 2 and il["links"] == 2
    assert il["same_cluster_share"] == pytest.approx(0.5)
    assert il["majority_folder_share"] == pytest.approx(0.5)
    assert il["scattered_noise_share"] == pytest.approx(0.5)
    assert il["per_tier"]["download"]["links"] == 2
    assert len(il["missed"]) == 1
    # without photo groups the check is reported as unavailable, not as a failure
    assert evaluate(_cl(assign), truth)["identity_links"]["available"] is False
    files = write_reports(res, str(tmp_path / "eval"))
    assert any(f.endswith("identity_links_missed.csv") for f in files)
    assert "identity links" in summary_text(res)


def test_holdout_check_scores_heldout_images_honestly():
    _, _, truth = _truth_case()
    a = f"{CORE}/OutfitA"
    b = f"{CORE}/OutfitB"
    assign = {r: 0 for r in _all(a, 6)}
    assign.update({r: 1 for r in _all(b, 6)})
    assign[f"{b}/0.jpg"] = 2                     # held-out B image lands in its own cluster
    holdout = {a: {f"{a}/0.jpg", f"{a}/1.jpg"}, b: {f"{b}/0.jpg"}}
    res = evaluate(_cl(assign), truth, holdout=holdout,
                   holdout_meta={"fraction": 0.2, "seed": 0})
    ho = res["holdout"]
    assert ho["images"] == 3 and ho["folders"] == 2
    assert ho["own_cluster"] == 2
    assert ho["own_cluster_share"] == pytest.approx(2 / 3, abs=1e-4)
    # B's held-out image sits in a cluster with no *kept* labelled image: no majority
    assert ho["majority_folder"] == 2
    assert ho["majority_folder_share"] == pytest.approx(2 / 3, abs=1e-4)
    assert ho["folders_recovered"] == 1
    assert ho["fraction"] == 0.2 and ho["seed"] == 0


def test_holdout_report_and_summary(tmp_path):
    _, _, truth = _truth_case()
    a = f"{CORE}/OutfitA"
    b = f"{CORE}/OutfitB"
    assign = {r: 0 for r in _all(a, 6)}
    assign.update({r: 1 for r in _all(b, 6)})
    holdout = {a: {f"{a}/0.jpg"}, b: {f"{b}/0.jpg"}}
    res = evaluate(_cl(assign), truth, holdout=holdout,
                   holdout_meta={"fraction": 0.2, "seed": 0})
    files = write_reports(res, str(tmp_path / "eval"))
    assert any(f.endswith("holdout.csv") for f in files)
    rows = list(csv.DictReader((tmp_path / "eval" / "holdout.csv").open(encoding="utf-8")))
    assert {r["label"] for r in rows} == {a, b}
    assert "holdout 20%" in summary_text(res)


def test_multi_set_folders_are_listed_not_labelled(tmp_path):
    from shashin.tiers import TierContext
    rows = [(f"{CORE}/OutfitA/{i}.jpg", "2024-01-01 10:00:00") for i in range(6)]
    rows += [(f"CoserC/Multi/{i}.jpg", "2024-01-01 10:00:00") for i in range(6)]
    cfg = Config()
    cfg.workdir = "/nonexistent-shashin-work"
    cat = Catalog(MediaFile(rel=r, kind="image", taken=t) for r, t in rows)
    ctx = TierContext.from_catalog(cat, {"CoserC/Multi"})
    truth = truth_sets(cfg, cat, ctx=ctx)
    assert "CoserC/Multi" not in truth.sets
    assign = {f.rel: 0 for f in cat.images()}
    res = evaluate(_cl(assign), truth)
    ex = res["truth_exclusions"]
    assert ex["multi_set_folders"] == 1 and ex["multi_set_images"] == 6
    assert ex["multi_set"][0]["folder"] == "CoserC/Multi"
    files = write_reports(res, str(tmp_path / "eval"))
    assert any(f.endswith("truth_excluded.csv") for f in files)
    assert "multi-set folders" in summary_text(res)


# --------------------------------------------------------------- option parsing
def test_option_parsing_and_sweeps():
    known = known_options("graph")
    over = parse_overrides(["knn=40", "mutual=true", "min_similarity=0.55"], known)
    assert over == {"knn": 40, "mutual": True, "min_similarity": 0.55}
    with pytest.raises(ValueError):
        parse_overrides(["nope=1"], known)
    with pytest.raises(ValueError):
        parse_overrides(["knn=abc"], known)
    combos = sweep_combos(["min_similarity=0.5,0.6", "mutual=false,true"], known)
    assert len(combos) == 4
    assert {"min_similarity": 0.6, "mutual": True} in combos
    assert combo_name({"knn": 5}) == "knn=5"
    assert combo_name({}) == "default"
    cfg = Config()
    apply_overrides(cfg, {"knn": 7})
    assert cfg.cluster.knn == 7
    assert typed("false", False) is False and typed("12", 3) == 12 and typed("0.5", 0.1) == 0.5


def test_evaluate_handles_no_overlap():
    _, _, truth = _truth_case()
    res = evaluate(_cl(_noise(list(truth.label_of))), truth)
    assert res["items"] == 12
    assert res["noise"]["item_noise_rate"] == pytest.approx(1.0)
    assert res["metrics"]["ari"] <= 0.0              # all-singleton prediction, no agreement


def test_truth_summary_has_no_folder_names_in_counts():
    _, _, truth = _truth_case()
    text = truth.summary()
    assert "truth sets" in text and "download" in text
