"""Synthetic tests for the rule-based evidence resolver (no real library, no GPU)."""
import csv
import json

import numpy as np
import pytest

import shashin.cluster.resolve as resolve
from shashin.catalog import Catalog, MediaFile
from shashin.cluster.base import Clustering
from shashin.cluster.resolve import (RESOLVE_COLUMNS, build_meta, build_resolve,
                                     leaf_clean, name_tokens, normalise_text,
                                     overlap_score, rule_bands, rule_fire,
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

    def add(folder, n, base, taken="2024-01-01 10:00:00", camera="CamX",
            size=(2000, 3000)):
        v = _unit(BASES[base] + 0.01 * rng.normal(size=(n, DIM)))
        out = []
        for i in range(n):
            rel = f"{folder}/{i}.jpg"
            files.append(MediaFile(rel=rel, kind="image", taken=taken,
                                   width=size[0], height=size[1], camera=camera,
                                   extra={"dt": taken}))
            vec[rel] = v[i]
            out.append(rel)
        return out

    a = add(U_A, 8, 0)
    add(U_B, 8, 1, taken="2024-02-01 10:00:00", camera="CamY", size=(3000, 4000))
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
        if folder in (U_A, DL):
            assign[f.rel] = 0
        elif folder == C:
            assign[f.rel] = 1
        elif folder in (U_B, DL2):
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
    assert name_tokens("NO.309 Red Set") == ["red"]   # NO.xxx is decoration
    assert running_numbers(C) == {"309"}
    assert overlap_score(["red", "309"], ["309", "red", "x"]) == 1.0
    assert leaf_clean(C) == leaf_clean(U_N) == "red"   # number + decoration stripped


def test_traditional_to_simplified_if_zhconv_is_available():
    pytest.importorskip("zhconv")
    assert normalise_text("\u5beb\u771f") == "\u5199\u771f"


# --------------------------------------------------------------- rules
def _feat(score, emb_delta=0.0, strict=0.0, exact=0.0, number=0.0, tokens=0.0,
          window=0.0, date=0.0, size=0.0):
    return {"score": score, "emb_delta": emb_delta, "emb_delta_strict": strict,
            "name_exact": exact, "name_number": number, "name_overlap": tokens,
            "window_share": window, "date_share": date, "size_share": size,
            "camera_eq": 0.0, "threshold": 0.87, "date_relative": 0.0}


def test_running_numbers_are_explicit_only():
    assert running_numbers(C) == {"309"}
    assert running_numbers("CoserA/Random/[42P-29MB] 2020 Set") == set()
    assert running_numbers("CoserA/Random/254 Frozen2 ELSA") == {"254"}
    assert running_numbers("CoserA/Random/NO.158 Ina Onsen") == {"158"}
    assert running_numbers("CoserA/Random/x-158-y") == {"158"}
    assert running_numbers("CoserA/Random/frozen2") == set()


def test_rule_fire_name_and_time_rules():
    feats = {
        "T": _feat(0.95, 0.05, 0.02),                             # top, no name/window
        "N": _feat(0.80, -0.01, -0.05, exact=1.0),                # R1 name anchor
        "W": _feat(0.945, 0.01, -0.01, tokens=0.6),               # R2 tokens near top
        "X": _feat(0.60, -0.2, -0.3),
    }
    fired = {f["rule"]: f["target"] for f in rule_fire(feats, 6)}
    assert fired == {"R1a": "N", "R2": "W"}           # margin too small for R3/R4
    # time / embedding-only rules
    time_feats = {"T": _feat(0.95, 0.05, 0.02, window=0.8, date=1.0),
                  "X": _feat(0.50, -0.2, -0.3)}
    fired2 = {f["rule"]: f["target"] for f in rule_fire(time_feats, 6)}
    assert fired2 == {"R3": "T", "R4": "T"}
    # embedding floor: R1a needs emb_delta >= -0.02
    assert rule_fire({"N": _feat(0.80, -0.10, -0.10, exact=1.0)}, 6) == []
    # R1b fires on an explicit shared set number
    number_feats = {"N": _feat(0.90, 0.0, -0.05, number=1.0),
                    "X": _feat(0.50, -0.2, -0.3)}
    assert {f["rule"]: f["target"] for f in rule_fire(number_feats, 6)} == {"R1b": "N"}
    # R3 needs half of the real capture times inside the +-30 min window
    weak = {"T": _feat(0.95, 0.05, 0.02, window=0.4), "X": _feat(0.50, -0.2, -0.3)}
    assert [f["rule"] for f in rule_fire(weak, 6)] == ["R4"]
    # R2 needs a clear margin over the next matching candidate
    two = {"A": _feat(0.94, 0.01, -0.05, tokens=0.7),
           "B": _feat(0.93, 0.01, -0.05, tokens=0.6),
           "X": _feat(0.50, -0.2, -0.3)}
    assert rule_fire(two, 6) == []


def test_rule_bands_from_measured_precision():
    def st(closed_n, correct, open_n=0):
        return {"closed": {"n": closed_n, "correct": correct},
                "open": {"n": open_n}}
    stats = {r: st(0, 0) for r in resolve.RULES}
    stats["R1a"] = st(25, 25)                 # >=20 closed, 100% -> auto
    stats["R1b"] = st(10, 9)                  # 90% -> confirm
    stats["R2"] = st(20, 19, 4)               # 19/24 = 79% -> stay (open FPs)
    stats["R3"] = st(30, 30, 2)               # 30/32 = 94% -> confirm
    stats["R4"] = st(30, 30, 0)               # 100% with >=20 closed -> auto
    bands = rule_bands(stats)
    assert bands["R1a"]["band"] == "auto"
    assert bands["R1b"]["band"] == "confirm"
    assert bands["R2"]["band"] == "stay"
    assert bands["R3"]["band"] == "confirm"
    assert bands["R4"]["band"] == "auto"


def test_conflicting_rules_give_confirm_with_both_targets():
    # R1 anchors on N (the only name match); R4 moves the top embedding candidate T
    feats = {"T": _feat(0.95, 0.05, 0.02),
             "N": _feat(0.80, -0.01, -0.05, exact=1.0),
             "X": _feat(0.50, -0.2, -0.3)}
    bands = {r: {"band": "auto", "n": 50, "correct": 50, "precision": 1.0}
             for r in resolve.RULES}
    fired = rule_fire(feats, 6)
    assert {f["rule"] for f in fired} == {"R1a", "R4"}
    verdict, target, p1, p2, second, evidence, rule = resolve._decide(
        fired, bands, False)
    assert verdict == "confirm" and target == "N"
    assert "R1" in evidence and "R4" in evidence and "vs" in evidence


# --------------------------------------------------------------- build + outputs
def test_build_resolve_decisions_and_outputs(tmp_path, monkeypatch):
    cfg, cat, emb, groups = _case(workdir=str(tmp_path / "work"))
    cl = _clustering(cat)
    cat.save(Catalog.default_path(cfg))
    emb.save(EmbeddingSet.dir_for(cfg, "resolve-test"))
    cl.save(Clustering.dir_for(cfg, "syn"))
    # with enough calibration data the synthetic rules cannot reach 20 decisions, so
    # make every rule trusted here to exercise the decision plumbing
    monkeypatch.setattr(resolve, "rule_bands", lambda stats: {
        r: {"band": "auto", "n": 50, "correct": 50, "precision": 1.0}
        for r in resolve.RULES})
    res = build_resolve(cfg, emb, cat, groups, clustering_name="syn", clustering=cl)
    by_folder = {r["source_folder"]: r for r in res["rows"]}
    assert len(res["rows"]) == 4
    for r in res["rows"]:
        assert set(r).issuperset(RESOLVE_COLUMNS)
    assert by_folder[DL]["verdict"] == "auto" and by_folder[DL]["final_target"] == U_A
    assert "linked 2/4" in by_folder[DL]["evidence"]
    assert by_folder[C]["verdict"] == "auto" and by_folder[C]["final_target"] == U_N
    assert any(tag in by_folder[C]["evidence"] for tag in ("R1a", "R1b", "R2"))
    assert by_folder[DL2]["final_target"] == U_B
    assert by_folder[NOISE]["verdict"] == "new" and by_folder[NOISE]["final_target"] == ""
    assert res["counts"]["auto"]["images"] >= 4
    assert res["changed"] == sum(1 for r in res["rows"]
                                 if r["final_target"] != r["cluster_target"])
    assert res["spotcheck"]
    assert all(r["sample"].startswith(("auto:", "confirm")) for r in res["spotcheck"])

    out = str(tmp_path / "resolve")
    files = write_resolve(res, out)
    assert {f.rsplit("/", 1)[-1] for f in files} == {
        "resolve.csv", "spotcheck.csv", "misfires.csv", "calibration.json"}
    with open(tmp_path / "resolve" / "resolve.csv", encoding="utf-8") as f:
        header = next(csv.reader(f))
    assert header == RESOLVE_COLUMNS
    cal = json.loads((tmp_path / "resolve" / "calibration.json").read_text(encoding="utf-8"))
    assert {"bands", "rule_stats", "counts"} <= set(cal)
    text = summary_text(res)
    assert "R1" in text and "verdicts:" in text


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
                 "--embeddings", "resolve-test"]) == 0
    out = capsys.readouterr().out
    assert "verdicts:" in out and "R1" in out
    folder = tmp_path / "work" / "resolve" / "syn"
    for name in ("resolve.csv", "spotcheck.csv", "misfires.csv", "calibration.json"):
        assert (folder / name).is_file()
