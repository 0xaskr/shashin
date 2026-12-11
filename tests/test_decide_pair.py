"""Item 11: pair_affinity (identity | strong | weak) gating."""
import os

from test_builder_lib import (CO, DL, UF, UF2, make_cat, make_cfg, make_clusters,
                              make_groups, make_tiers)

from shashin.decide import Affinity, Decider
from shashin import paths as P


def _decide(cfg, cat, pg, clusters, affinity=None, label=None):
    from shashin.tiers import TierContext, Tiers
    tiers = Tiers(cfg, TierContext.from_catalog(cat))
    cl = make_clusters(clusters, cat)
    return Decider(cat, tiers, pg, cl,
                   label_fn=(lambda rels: label), affinity=affinity).decide()


def _pair(verdict, score=0.5, threshold=0.9, second=UF2, margin=-0.4, n=7):
    return {"source_folder": DL, "cluster": "0", "n": str(n),
            "target_folder": UF, "score": str(score), "threshold": str(threshold),
            "verdict": verdict, "second_target": second,
            "second_score": "0.4", "margin": str(margin)}


def _affinity(verdict="weak", **kw):
    aff = Affinity(tau=0.96)
    aff.pairs[(P.key(DL), "0", P.key(UF))] = _pair(verdict, **kw)
    return aff


def _scenario(tmp_path, weak_image_row=False):
    rows = {UF + "/1.jpg": {"hash": "u1"}, UF + "/2.jpg": {"hash": "u2"},
            UF + "/3.jpg": {"hash": "u3"},
            DL + "/a.jpg": {"hash": "a"}, DL + "/b.jpg": {"hash": "b"}}
    cfg = make_cfg(tmp_path)
    cat = make_cat(cfg, rows)
    pg = make_groups({})
    clusters = {0: [UF + "/1.jpg", UF + "/2.jpg", UF + "/3.jpg",
                    DL + "/a.jpg", DL + "/b.jpg"]}
    return cfg, cat, pg, clusters


def test_pair_weak_keeps_the_part_and_reviews_it(tmp_path):
    cfg, cat, pg, clusters = _scenario(tmp_path)
    dec = _decide(cfg, cat, pg, clusters, affinity=_affinity("weak"))
    d = dec.sets[0]
    assert DL + "/a.jpg" not in d.bring and DL + "/b.jpg" not in d.bring
    items = [r for r in dec.review if r["category"] == "weak-set-match"]
    assert items and items[0]["where"] == DL
    data = items[0]["data"]
    assert data["verdict"] == "weak" and data["threshold"] == 0.9
    assert data["second_target"] == UF2 and data["margin"] == -0.4
    assert data["cluster"] == 0
    assert dec.affinity_stats["pair"]["weak"] == 2
    assert dec.affinity_stats["files_left"] == 2


def test_pair_strong_moves_but_needs_confirmation(tmp_path):
    cfg, cat, pg, clusters = _scenario(tmp_path)
    dec = _decide(cfg, cat, pg, clusters, affinity=_affinity("strong"))
    d = dec.sets[0]
    assert DL + "/a.jpg" in d.bring and DL + "/b.jpg" in d.bring
    assert d.force_confirm is True and d.severity == "confirm"
    assert dec.affinity_stats["pair"]["strong"] == 2


def test_pair_identity_is_auto(tmp_path):
    cfg, cat, pg, clusters = _scenario(tmp_path)
    dec = _decide(cfg, cat, pg, clusters, affinity=_affinity("identity"))
    d = dec.sets[0]
    assert DL + "/a.jpg" in d.bring
    assert d.force_confirm is False
    assert dec.affinity_stats["pair"]["identity"] == 2


def test_pair_row_overrides_the_image_gate(tmp_path):
    rows = {UF + "/1.jpg": {"hash": "u1"}, UF + "/2.jpg": {"hash": "u2"},
            UF + "/3.jpg": {"hash": "u3"},
            CO + "/a.jpg": {"hash": "a"}}
    cfg = make_cfg(tmp_path)
    cat = make_cat(cfg, rows)
    pg = make_groups({})
    clusters = {0: [UF + "/1.jpg", UF + "/2.jpg", UF + "/3.jpg",
                    CO + "/a.jpg"]}
    aff = Affinity(tau=0.96)
    aff.images[CO + "/a.jpg"] = {"best_u_folder": UF2, "best_cos": "0.1"}
    aff.pairs[(P.key(CO), "0", P.key(UF))] = dict(
        _pair("identity"), source_folder=CO)
    dec = _decide(cfg, cat, pg, clusters, affinity=aff)
    # the image_match row would reject it; the identity pair row wins
    assert CO + "/a.jpg" in dec.sets[0].bring


def test_without_a_pair_row_the_folder_gate_still_applies(tmp_path):
    cfg, cat, pg, clusters = _scenario(tmp_path)
    aff = Affinity(tau=0.96)
    aff.folders[P.key(DL)] = {"top1_folder": UF2, "top1_share": "0.1",
                              "top1_n": "1", "top2_n": "9",
                              "same_coser_top1": "1"}
    dec = _decide(cfg, cat, pg, clusters, affinity=aff)
    assert DL + "/a.jpg" not in dec.sets[0].bring
    assert "weak-folder-match" in [r["category"] for r in dec.review]


def test_pair_affinity_csv_is_read_with_its_schema(tmp_path):
    folder = tmp_path / "aff"
    folder.mkdir()
    (folder / "pair_affinity.csv").write_text(
        "source_folder,cluster,n,target_folder,score,threshold,verdict,"
        "second_target,second_score,margin\n"
        f"{DL},0,7,{UF},0.42,0.90,weak,{UF2},0.37,-0.48\n", encoding="utf-8")
    aff = Affinity.load(str(folder))
    row = aff.pairs[(P.key(DL), "0", P.key(UF))]
    assert row["verdict"] == "weak" and row["second_target"] == UF2
    assert row["n"] == "7" and row["margin"] == "-0.48"
    assert aff.tau == 1.0          # no calibration.json: unchanged default
