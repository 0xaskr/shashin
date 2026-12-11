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
    assert names == {"calibration.json", "image_match.csv", "folder_affinity.csv"}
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


# --------------------------------------------------------------- CLI
def test_affinity_command(tmp_path, capsys):
    from shashin.cli import main
    cfg, cat, emb, groups = _case(workdir=str(tmp_path / "work"))
    cat.save(Catalog.default_path(cfg))
    emb.save(EmbeddingSet.dir_for(cfg, "aff"))
    toml = tmp_path / "shashin.toml"
    toml.write_text(f'library = "{tmp_path}/lib"\nworkdir = "{tmp_path}/work"\n',
                    encoding="utf-8")
    assert main(["--config", str(toml), "affinity", "--embeddings", "aff",
                 "--fpr", "0.02", "--k", "50"]) == 0
    out = capsys.readouterr().out
    assert "tau" in out and "cross-coser" in out and "strong folders" in out
    folder = tmp_path / "work" / "affinity" / "aff"
    for name in ("calibration.json", "image_match.csv", "folder_affinity.csv"):
        assert (folder / name).is_file()
