"""Synthetic tests for the evidence resolver (no real library, no GPU)."""
import csv
import json

import numpy as np
import pytest

from shashin.catalog import Catalog, MediaFile
from shashin.cluster.base import Clustering
from shashin.cluster.resolve import (FEATURE_NAMES, RESOLVE_COLUMNS, build_meta,
                                     build_resolve, choose_candidates, leaf_clean,
                                     name_tokens, normalise_text, overlap_score,
                                     running_numbers, summary_text, write_resolve)
from shashin.config import Config
from shashin.embed.base import EmbeddingSet

DIM = 8
BASES = np.eye(DIM, dtype=np.float32)

U_A = "CoserA/Char1/OutfitA"
U_B = "CoserA/Char1/OutfitB"
U_N = "CoserA/Char1/309 Red"
U_D = "CoserB/Char2/OutfitD"
DL = "CoserA/DL1 [30P]"
DL2 = "CoserA/DL2 [30P]"
C = "CoserA/Big collection/x/NO.309 Red"
NOISE = "CoserA/DL3 [30P]"


def _unit(v):
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def _case(workdir="/nonexistent-shashin-work"):
    rng = np.random.default_rng(5)
    files, vec = [], {}
    groups = {}

    def add(folder, n, base, taken="2024-01-01 10:00:00", real=True,
            camera="CamX", size=(2000, 3000), rels=None):
        v = _unit(BASES[base] + 0.01 * rng.normal(size=(n, DIM)))
        out = []
        for i in range(n):
            rel = rels[i] if rels else f"{folder}/{i}.jpg"
            files.append(MediaFile(rel=rel, kind="image", taken=taken,
                                   width=size[0], height=size[1], camera=camera,
                                   extra={"dt": taken} if real else {}))
            vec[rel] = v[i]
            out.append(rel)
        return out

    a = add(U_A, 8, 0)
    b = add(U_B, 8, 1, taken="2024-02-01 10:00:00", camera="CamY", size=(3000, 4000))
    add(U_N, 8, 2)
    add(U_D, 8, 3)
    dl = add(DL, 4, 0)
    add(C, 3, 2)
    add(DL2, 3, 1, taken="2024-02-01 10:00:00")
    add(NOISE, 3, 7, taken="2020-01-01 10:00:00", camera="Other")
    groups[dl[0]] = "g1"
    groups[a[0]] = "g1"
    groups[dl[1]] = "g2"
    groups[a[1]] = "g2"
    cfg = Config()
    cfg.workdir = workdir
    cat = Catalog(files)
    emb = EmbeddingSet(np.asarray([vec[f.rel] for f in files], np.float32),
                       [f.rel for f in files], np.ones(len(files), bool),
                       {"name": "resolve-test"})
    return cfg, cat, emb, groups


def _clustering(cat):
    assign = {}
    for f in cat.images():
        folder = f.folder
        if folder == U_A or folder == DL:
            assign[f.rel] = 0
        elif folder == C:
            assign[f.rel] = 1
        elif folder == U_B or folder == DL2:
            assign[f.rel] = 2
        elif folder == NOISE:
            assign[f.rel] = 3
        elif folder == U_N:
            assign[f.rel] = 4
    return Clustering.from_assign(assign)


# --------------------------------------------------------------- text helpers
def test_name_normalisation_and_tokens():
    assert normalise_text("\uff33\uff25\uff34") == "set"
    assert name_tokens("[42P-1.2GB] Cosplay Red_Set") == ["red"]
    assert name_tokens("NO.309 Red") == ["309", "red"]
    assert running_numbers(C) == {"309"}
    assert overlap_score(["red", "309"], ["309", "red", "x"]) == 1.0
    assert leaf_clean(C) == leaf_clean(U_N) == "309 red"


def test_traditional_to_simplified_if_zhconv_is_available():
    pytest.importorskip("zhconv")
    assert normalise_text("\u5beb\u771f") == "\u5199\u771f"


# --------------------------------------------------------------- candidates/features
def test_candidates_are_same_coser_and_include_name_evidence():
    cfg, cat, emb, groups = _case()
    from shashin.cluster.affinity import coser_fn
    from shashin.tiers import TierContext, Tiers
    tiers = Tiers(cfg, TierContext.load(cfg, cat))
    coser = coser_fn(cfg, cat, tiers)
    meta = build_meta(cfg, emb, cat, coser)
    assert meta[U_N].numbers == {"309"}
    assert meta[U_N].leaf == "309 red"
    pool = [U_A, U_B, U_N, U_D]           # same coser A leaves (U_D is coser B)
    pool = [f for f in pool if meta[f].coser == meta[C].coser]
    scores = {f: 0.2 for f in pool}
    scores[U_B] = 0.9
    chosen = choose_candidates(meta, C, meta[C].coser, scores, pool)
    assert U_B in chosen            # top by embedding
    assert U_N in chosen            # name evidence even without embedding lead
    assert U_D not in chosen        # another coser is never a candidate


# --------------------------------------------------------------- build + decisions
def test_build_resolve_decisions_and_outputs(tmp_path, capsys):
    cfg, cat, emb, groups = _case(workdir=str(tmp_path / "work"))
    cl = _clustering(cat)
    cat.save(Catalog.default_path(cfg))
    emb.save(EmbeddingSet.dir_for(cfg, "resolve-test"))
    cl.save(Clustering.dir_for(cfg, "syn"))
    res = build_resolve(cfg, emb, cat, groups, clustering_name="syn",
                        precision=0.9, clustering=cl)
    rows = {(r["source_folder"], r["verdict"]): r for r in res["rows"]}
    assert len(res["rows"]) == 4
    for r in res["rows"]:
        assert set(r) == set(RESOLVE_COLUMNS)
    # identity partner wins
    assert rows[(DL, "identity")]["final_target"] == U_A
    # 309 red set: name + date + embedding point at the 309 folder
    c_row = [r for r in res["rows"] if r["source_folder"] == C][0]
    assert c_row["verdict"] in ("auto", "confirm")
    assert c_row["final_target"] == U_N
    assert "leaf=" in c_row["evidence"] or "no." in c_row["evidence"]
    # looks like OutfitB and the cluster holds it
    dl2 = [r for r in res["rows"] if r["source_folder"] == DL2][0]
    assert dl2["verdict"] in ("auto", "confirm", "stay")
    assert dl2["final_target"] == U_B
    # unrelated part in a cluster without a U folder stays a new folder
    noise = [r for r in res["rows"] if r["source_folder"] == NOISE][0]
    assert noise["verdict"] == "new" and noise["final_target"] == ""
    assert res["cv"]["rows"] > 0 and res["coefficients"].keys() == set(FEATURE_NAMES)
    assert res["changed"] == sum(1 for r in res["rows"]
                                 if r["final_target"] != r["cluster_target"])
    assert res["counts"]["identity"]["images"] == 4
    # spotcheck takes auto rows (both samples if available)
    assert res["spotcheck"]
    assert all(r["sample"] in ("auto_different", "auto_random") for r in res["spotcheck"])

    out = str(tmp_path / "resolve")
    files = write_resolve(res, out)
    names = {f.rsplit("/", 1)[-1] for f in files}
    assert names == {"resolve.csv", "spotcheck.csv", "calibration.json"}
    with open(tmp_path / "resolve" / "resolve.csv", encoding="utf-8") as f:
        header = next(csv.reader(f))
    assert header == RESOLVE_COLUMNS
    cal = json.loads((tmp_path / "resolve" / "calibration.json").read_text(encoding="utf-8"))
    assert {"cv", "coefficients", "counts"} <= set(cal)
    assert "verdicts:" in summary_text(res)


def test_resolve_command(tmp_path, capsys):
    from shashin.cli import main
    cfg, cat, emb, groups = _case(workdir=str(tmp_path / "work"))
    cat.save(Catalog.default_path(cfg))
    emb.save(EmbeddingSet.dir_for(cfg, "resolve-test"))
    _clustering(cat).save(Clustering.dir_for(cfg, "syn"))
    toml = tmp_path / "shashin.toml"
    toml.write_text(f'library = "{tmp_path}/lib"\nworkdir = "{tmp_path}/work"\n',
                    encoding="utf-8")
    assert main(["--config", str(toml), "resolve", "--clustering", "syn",
                 "--embeddings", "resolve-test", "--precision", "0.9"]) == 0
    out = capsys.readouterr().out
    assert "verdicts:" in out and "cv precision" in out
    folder = tmp_path / "work" / "resolve" / "syn"
    for name in ("resolve.csv", "spotcheck.csv", "calibration.json"):
        assert (folder / name).is_file()
