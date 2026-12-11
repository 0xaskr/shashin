"""Synthetic tests for affinity: calibration, per-image match, folder aggregation, cosers.

All folder names are invented; nothing touches a real library and no GPU is needed
(``device="numpy"``).
"""
import csv
import json

import numpy as np
import pytest

from shashin.catalog import Catalog, MediaFile
from shashin.cluster.affinity import (build_affinity, calibrate, coser_of,
                                      find_whole_token, summary_text, user_tops,
                                      write_affinity)
from shashin.cluster.base import Clustering
from shashin.config import Config
from shashin.embed.base import EmbeddingSet
from shashin.tiers import TierContext, Tiers

DIM = 8
BASES = np.eye(DIM, dtype=np.float32)

U_A = "CoserA/Character1/OutfitA"
U_B = "CoserA/Character1/OutfitB"
U_C = "CoserB/Character2/OutfitC"
DL = "CoserA/DL1 [30P]"            # download inside coser A
COL = "CoserB/Collection/x"        # collection inside coser B
STRAY = "CoserA - School Set"      # top-level download named after coser A


def _unit(v):
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def _case(workdir="/nonexistent-shashin-work"):
    rng = np.random.default_rng(3)
    files, vecs = [], []

    def add(rel, base, jitter=0.01):
        v = _unit((BASES[base] + jitter * rng.normal(size=DIM))[None, :])[0]
        files.append(MediaFile(rel=rel, kind="image"))
        vecs.append(v)

    for i in range(6):
        add(f"{U_A}/{i}.jpg", 0)
    for i in range(6):
        add(f"{U_B}/{i}.jpg", 1)
    for i in range(6):
        add(f"{U_C}/{i}.jpg", 2)
    for i in range(3):
        add(f"{DL}/{i}.jpg", 0)
    for i in range(2):
        add(f"{COL}/{i}.jpg", 1)
    for i in range(2):
        add(f"{STRAY}/{i}.jpg", 2)
    # DL/0 is a verified copy of U_A/0 (same photograph, different folder)
    groups = {f"{U_A}/0.jpg": "g1", f"{DL}/0.jpg": "g1"}
    cfg = Config()
    cfg.workdir = workdir
    cat = Catalog(files)
    emb = EmbeddingSet(np.asarray(vecs, np.float32), [f.rel for f in files],
                       np.ones(len(files), bool), {"name": "aff", "backend": "synthetic"})
    return cfg, cat, emb, groups


def _clustering(cat):
    assign = {}
    for i in range(6):
        assign[f"{U_A}/{i}.jpg"] = 0
        assign[f"{U_B}/{i}.jpg"] = 1
        assign[f"{U_C}/{i}.jpg"] = 2
    for i in range(3):
        assign[f"{DL}/{i}.jpg"] = 0
    for i in range(2):
        assign[f"{COL}/{i}.jpg"] = 1
        assign[f"{STRAY}/{i}.jpg"] = 2
    return Clustering.from_assign(assign)


# --------------------------------------------------------------- calibration
def test_calibrate_picks_tau_at_negative_quantile():
    pos = np.array([0.70, 0.80, 0.90, 0.95])
    neg = np.arange(50) / 100.0            # 0.00 .. 0.49
    out = calibrate(pos, neg, fpr=0.02)
    # allow = floor(0.02*50) = 1 -> tau is the 2nd largest negative
    assert out["tau"] == pytest.approx(0.48)
    assert out["report"]["negative_rate_above_tau"] == pytest.approx(0.02)
    assert out["report"]["positive_recall_at_tau"] == pytest.approx(1.0)
    assert out["report"]["positives"]["n"] == 4
    assert out["report"]["negatives"]["n"] == 50
    assert out["report"]["positives"]["quantiles"]["p50"] == pytest.approx(0.85)
    assert out["report"]["negatives"]["quantiles"]["p99"] > 0.4


def test_calibrate_fpr_zero_and_low_recall():
    out = calibrate(np.array([0.1, 0.2]), np.array([0.5, 0.6]), fpr=0.5)
    assert out["tau"] == pytest.approx(0.5)
    assert out["report"]["negative_rate_above_tau"] == pytest.approx(0.5)
    assert out["report"]["positive_recall_at_tau"] == pytest.approx(0.0)
    strict = calibrate(np.array([0.3]), np.array([0.1, 0.7]), fpr=0.0)
    assert strict["tau"] == pytest.approx(0.7)
    assert strict["report"]["negative_rate_above_tau"] == 0.0


def test_calibrate_ignores_non_finite():
    out = calibrate(np.array([np.nan, 0.9]), np.array([0.1, -np.inf, 0.2]), fpr=0.1)
    assert out["report"]["positives"]["n"] == 1 and out["report"]["negatives"]["n"] == 2


# --------------------------------------------------------------- coser rule
def test_find_whole_token():
    assert find_whole_token("cosera - school set", "cosera") == 0
    assert find_whole_token("x_cosera_1", "cosera") == 2
    assert find_whole_token("coseraextra - set", "cosera") == -1
    assert find_whole_token("acosera", "cosera") == -1


def test_coser_rule():
    cfg, cat, _, _ = _case()
    tiers = Tiers(cfg, TierContext.load(cfg, cat))
    tops = user_tops(cfg, cat, tiers)
    assert set(tops) == {"CoserA", "CoserB"}
    assert coser_of(U_A, tiers, tops) == "CoserA"          # top-level user folder
    assert coser_of(DL, tiers, tops) == "CoserA"            # under the user top
    assert coser_of(STRAY, tiers, tops) == "CoserA"         # token contains a user top
    assert coser_of("Other - Set", tiers, tops) == "Other - Set"   # no user top: itself


# --------------------------------------------------------------- full build
def test_build_affinity_image_and_folder_rows():
    cfg, cat, emb, groups = _case()
    res = build_affinity(cfg, emb, cat, groups, fpr=0.02, k=50, device="numpy",
                         clustering=_clustering(cat), clustering_name="final")
    cal = res["calibration"]
    assert cal["positive_recall_at_tau"] == pytest.approx(1.0)
    assert cal["tau"] < 0.5
    assert cal["calibration_folders"] == 3
    assert cal["positives"]["n"] == 18 and cal["negatives"]["n"] == 18

    rows = {r["rel"]: r for r in res["image_rows"]}
    assert set(rows) == {f"{DL}/{i}.jpg" for i in range(3)} | \
                        {f"{COL}/{i}.jpg" for i in range(2)} | \
                        {f"{STRAY}/{i}.jpg" for i in range(2)}
    copy = rows[f"{DL}/0.jpg"]
    assert copy["best_u_folder"] == U_A and copy["best_cos"] > 0.9
    assert copy["coser"] == "CoserA" and copy["identity_partner"] == 1
    assert rows[f"{DL}/1.jpg"]["identity_partner"] == 0
    assert rows[f"{DL}/1.jpg"]["best_u_folder"] == U_A
    assert rows[f"{DL}/1.jpg"]["second_u_folder"] in (U_B, U_C)
    assert rows[f"{DL}/1.jpg"]["second_u_folder"] != U_A
    assert rows[f"{COL}/0.jpg"]["best_u_folder"] == U_B
    assert rows[f"{COL}/0.jpg"]["coser"] == "CoserB"
    assert rows[f"{STRAY}/0.jpg"]["best_u_folder"] == U_C
    assert rows[f"{STRAY}/0.jpg"]["coser"] == "CoserA"

    folders = {r["folder"]: r for r in res["folder_rows"]}
    assert folders[DL]["n_images"] == 3 and folders[DL]["matched"] == 3
    assert folders[DL]["top1_folder"] == U_A and folders[DL]["top1_n"] == 3
    assert folders[DL]["top1_share"] == pytest.approx(1.0)
    assert folders[DL]["same_coser_top1"] == 1
    assert folders[DL]["identity_links_top1"] == 1
    assert folders[COL]["top1_folder"] == U_B and folders[COL]["same_coser_top1"] == 0
    assert folders[STRAY]["tier"] in ("C", "D") and folders[STRAY]["top1_folder"] == U_C
    assert folders[STRAY]["same_coser_top1"] == 0

    s = res["summary"]
    assert s["dc_folders"] == 3 and s["dc_images"] == 7
    # only DL has matched>=3 (COL and STRAY have 2 images each)
    assert s["folders_strong"] == 1
    assert s["folders_cross_coser"] == 2
    assert s["images_cross_coser"] == 4
    assert s["final"]["available"] is True
    assert s["final"]["folders_compared"] == 3 and s["final"]["folders_agree"] == 3
    assert "tau" in summary_text(res)


def test_build_affinity_without_clustering():
    cfg, cat, emb, groups = _case()
    res = build_affinity(cfg, emb, cat, groups, fpr=0.02, k=50, device="numpy",
                         clustering_name="does-not-exist")
    assert res["summary"]["final"]["available"] is False


def test_write_affinity_files(tmp_path):
    cfg, cat, emb, groups = _case(workdir=str(tmp_path / "work"))
    res = build_affinity(cfg, emb, cat, groups, fpr=0.02, k=50, device="numpy",
                         clustering=_clustering(cat))
    out = str(tmp_path / "aff")
    files = write_affinity(res, out)
    names = {f.rsplit("/", 1)[-1] for f in files}
    assert names == {"calibration.json", "image_match.csv", "folder_affinity.csv",
                     "pair_affinity.csv"}
    with open(tmp_path / "aff" / "calibration.json", encoding="utf-8") as f:
        cal = json.load(f)
    assert {"tau", "positive_recall_at_tau", "positives", "negatives"} <= set(cal)
    with open(tmp_path / "aff" / "image_match.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert rows[0].keys() == {"rel", "folder", "coser", "best_u_folder", "best_cos",
                              "second_u_folder", "second_cos", "identity_partner"}
    assert len(rows) == 7
    with open(tmp_path / "aff" / "folder_affinity.csv", encoding="utf-8") as f:
        frows = list(csv.DictReader(f))
    assert frows[0].keys() == {"folder", "tier", "coser", "n_images", "matched",
                               "top1_folder", "top1_n", "top1_share", "top2_folder",
                               "top2_n", "identity_links_top1", "same_coser_top1"}


# --------------------------------------------------------------- pair score
def test_pair_row_scores_skips_same_photograph_copies():
    from shashin.cluster.affinity import pair_row_scores
    source = _unit(np.array([[1.0, 0.0], [1.0, 0.1]], np.float32))
    target = np.array([[1.0, 0.0], [0.0, 1.0]], np.float32)
    # source row 0 and target row 0 are versions of one photograph -> skipped
    scores = pair_row_scores(source, np.array([5, -1]), target, np.array([5, -1]))
    assert scores[0] == pytest.approx(0.0)                     # only e1 is left
    row1 = (float(np.dot(source[1], target[0])) + float(np.dot(source[1], target[1]))) / 2
    assert scores[1] == pytest.approx(row1, abs=1e-5)
    # top-1 uses only the best neighbour
    top1 = pair_row_scores(source, np.array([5, -1]), target, np.array([5, -1]), top=1)
    assert top1[1] == pytest.approx(float(np.dot(source[1], target[0])), abs=1e-5)


def _pair_case():
    """Five U leaf folders of two cosers (10 images each) plus D/C parts."""
    rng = np.random.default_rng(11)
    files, vecs = [], []

    def add(rel, base, n, jitter=0.01):
        v = _unit(BASES[base] + jitter * rng.normal(size=(n, DIM)))
        for i in range(n):
            files.append(MediaFile(rel=f"{rel}/{i}.jpg", kind="image"))
            vecs.append(v[i])

    add("CoserA/Char1/OutfitA", 0, 10)
    add("CoserA/Char1/OutfitB", 1, 10)
    add("CoserA/Char1/OutfitC", 2, 10)
    add("CoserB/Char2/OutfitD", 3, 10)
    add("CoserB/Char2/OutfitE", 4, 10)
    add("CoserA/DL1 [30P]", 0, 3)              # D part that looks like OutfitA
    add("CoserA/Big collection/x", 1, 2)       # C part that looks like OutfitB
    groups = {f"CoserA/Char1/OutfitA/0.jpg": "g1", f"CoserA/DL1 [30P]/0.jpg": "g1"}
    cfg = Config()
    cfg.workdir = "/nonexistent-shashin-work"
    cat = Catalog(files)
    emb = EmbeddingSet(np.asarray(vecs, np.float32), [f.rel for f in files],
                       np.ones(len(files), bool), {"name": "pair"})
    return cfg, cat, emb, groups


def test_calibrate_pairs_buckets():
    from shashin.cluster.affinity import PAIR_BUCKETS, calibrate_pairs, coser_fn
    cfg, cat, emb, groups = _pair_case()
    tiers = Tiers(cfg, TierContext.load(cfg, cat))
    coser = coser_fn(cfg, cat, tiers)
    cal = calibrate_pairs(cfg, emb, cat, tiers, coser, groups, fpr=0.01, seed=0, min_images=8)
    assert [b["bucket"] for b in cal["buckets"]] == [
        "20+" if b == PAIR_BUCKETS[-1] else str(b) for b in PAIR_BUCKETS]
    assert cal["folders"] == 5
    for b in cal["buckets"]:
        assert 0.0 <= b["threshold"] <= 1.0
        assert b["same_coser_fpr"] <= 0.01
        if b["positives"]:
            assert b["positive_recall"] == pytest.approx(1.0)   # blobs are far apart
    # the 20+ bucket has no source that large in this fixture
    assert cal["buckets"][-1]["positives"] == 0


def test_pair_rows_verdicts_and_columns():
    from shashin.cluster.affinity import (PAIR_COLUMNS, calibrate_pairs, coser_fn,
                                          pair_rows, pair_summary)
    cfg, cat, emb, groups = _pair_case()
    tiers = Tiers(cfg, TierContext.load(cfg, cat))
    coser = coser_fn(cfg, cat, tiers)
    cal = calibrate_pairs(cfg, emb, cat, tiers, coser, groups, fpr=0.01, seed=0, min_images=8)
    # one cluster holds DL (D) + OutfitA + OutfitB (two U folders) -> two pair rows
    assign = {}
    cluster0 = ("CoserA/DL1 [30P]", "CoserA/Char1/OutfitA", "CoserA/Char1/OutfitB",
                "CoserA/Big collection/x")
    for c, folder in enumerate(("CoserA/Char1/OutfitC", "CoserB/Char2/OutfitD",
                                "CoserB/Char2/OutfitE")):
        for f in cat.images(folder):
            assign[f.rel] = c + 1
    for f in cat.images():
        if f.folder in cluster0:
            assign[f.rel] = 0
    cl = Clustering.from_assign(assign)
    rows = pair_rows(cfg, emb, cat, tiers, groups, cl, cal)
    assert set(rows[0]).issuperset(PAIR_COLUMNS)
    pair = {(r["source_folder"], r["target_folder"]): r for r in rows}
    dl = "CoserA/DL1 [30P]"
    a = "CoserA/Char1/OutfitA"
    b = "CoserA/Char1/OutfitB"
    assert pair[(dl, a)]["n"] == 3 and pair[(dl, a)]["verdict"] == "identity"
    assert pair[(dl, a)]["bucket"] == "3"
    assert pair[(dl, b)]["verdict"] == "weak"          # unrelated folder
    assert pair[(dl, b)]["score"] < pair[(dl, a)]["score"]
    assert pair[(dl, a)]["second_target"] == b and pair[(dl, a)]["margin"] != ""
    summary = pair_summary(rows)
    assert summary["verdicts"]["identity"]["images"] == 3
    assert summary["pairs"] == len(rows)


# --------------------------------------------------------------- CLI
def test_affinity_command(tmp_path, capsys):
    from shashin.cli import main
    cfg, cat, emb, groups = _case(workdir=str(tmp_path / "work"))
    cat.save(Catalog.default_path(cfg))
    emb.save(EmbeddingSet.dir_for(cfg, "aff"))
    # a saved clustering supplies the (D/C part, U folder) pairs
    cl = Clustering.from_assign({r: 0 for r in emb.paths})
    cl.save(Clustering.dir_for(cfg, "aff-final"))
    toml = tmp_path / "shashin.toml"
    toml.write_text(f'library = "{tmp_path}/lib"\nworkdir = "{tmp_path}/work"\n',
                    encoding="utf-8")
    assert main(["--config", str(toml), "affinity", "--embeddings", "aff",
                 "--fpr", "0.02", "--k", "50", "--pair-min-images", "2",
                 "--clustering", "aff-final"]) == 0
    out = capsys.readouterr().out
    assert "tau" in out and "cross-coser" in out and "strong folders" in out
    assert "pair score" in out and "verdicts:" in out
    folder = tmp_path / "work" / "affinity" / "aff"
    for name in ("calibration.json", "image_match.csv", "folder_affinity.csv",
                 "pair_affinity.csv"):
        assert (folder / name).is_file()
    cal = json.loads((folder / "calibration.json").read_text(encoding="utf-8"))
    assert "pairs" in cal and cal["pairs"]["buckets"]
    rows = list(csv.DictReader((folder / "pair_affinity.csv").open(encoding="utf-8")))
    assert list(rows[0].keys()) == ["source_folder", "cluster", "n", "target_folder",
                                    "score", "threshold", "bucket", "verdict",
                                    "second_target", "second_score", "margin"]
