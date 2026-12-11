"""Round-2 items 9 and 10: coser partition and the affinity gate."""
import os

from test_builder_lib import (CO, DL, UF, UF2, decide, make_cat, make_cfg,
                              make_clusters, make_groups, make_tiers)

from shashin.decide import Affinity, Decider, coser_of_folder


def _decide(cfg, cat, pg, clusters, affinity=None, label=None):
    from shashin.tiers import TierContext, Tiers
    tiers = Tiers(cfg, TierContext.from_catalog(cat))
    cl = make_clusters(clusters, cat)
    return Decider(cat, tiers, pg, cl,
                   label_fn=(lambda rels: label), affinity=affinity).decide()


def _folder_cfg(tmp_path, extra_rows=None):
    rows = {UF + "/1.jpg": {"hash": "u1"}, UF + "/2.jpg": {"hash": "u2"},
            UF + "/3.jpg": {"hash": "u3"}}
    rows.update(extra_rows or {})
    cfg = make_cfg(tmp_path)
    return cfg, rows


def _affinity(tau=0.96, folders=None, images=None):
    aff = Affinity(tau=tau)
    for folder, row in (folders or {}).items():
        from shashin import paths as P
        aff.folders[P.key(folder)] = row
    for rel, row in (images or {}).items():
        aff.images[rel] = row
    return aff


# ------------------------------------------------------------------ item 9
def test_a_cluster_spanning_two_cosers_is_split(tmp_path):
    rows = {"CoserA/char_a/1.jpg": {"hash": "a1"},
            "CoserA/char_a/2.jpg": {"hash": "a2"},
            "CoserB/char_b/1.jpg": {"hash": "b1"},
            "CoserB/char_b/2.jpg": {"hash": "b2"}}
    cfg = make_cfg(tmp_path)
    cat = make_cat(cfg, rows)
    pg = make_groups({})
    dec = _decide(cfg, cat, pg, {0: list(rows)})
    assert dec.split_clusters == 1
    assert len(dec.sets) == 2
    cosers = sorted({s.target.split("/")[0] for s in dec.sets})
    assert cosers == ["CoserA", "CoserB"]


def test_coser_of_a_top_level_download_with_a_prefix(tmp_path):
    rows = {UF + "/1.jpg": {"hash": "u1"},
            "prefix-CoserA - Stray Set [10P-5MB]/t1.jpg": {"hash": "t1"},
            "prefix-CoserA - Stray Set [10P-5MB]/t2.jpg": {"hash": "t2"}}
    cfg = make_cfg(tmp_path)
    cat = make_cat(cfg, rows)
    tiers = make_tiers(cfg, cat)
    assert coser_of_folder(tiers, "prefix-CoserA - Stray Set [10P-5MB]") == "CoserA"
    # the stray download finds its coser for a new folder
    dec = _decide(cfg, cat, make_groups({}),
                  {0: ["prefix-CoserA - Stray Set [10P-5MB]/t1.jpg",
                       "prefix-CoserA - Stray Set [10P-5MB]/t2.jpg"]},
                  label="Nice Set")
    assert dec.sets
    assert dec.sets[0].target_mode == "new"
    assert dec.sets[0].target.startswith("CoserA/")


# ------------------------------------------------------------------ item 10
def _single_source_scenario(tmp_path, weak=False):
    cfg, rows = _folder_cfg(tmp_path, {
        DL + "/a.jpg": {"hash": "a"}, DL + "/b.jpg": {"hash": "b"}})
    cat = make_cat(cfg, rows)
    pg = make_groups({})
    clusters = {0: [UF + "/1.jpg", UF + "/2.jpg", UF + "/3.jpg",
                    DL + "/a.jpg", DL + "/b.jpg"]}
    row = {"top1_folder": UF if not weak else UF2,
           "top1_share": "0.60" if not weak else "0.20",
           "top1_n": "6" if not weak else "2",
           "top2_n": "2" if not weak else "6",
           "same_coser_top1": "1"}
    aff = _affinity(folders={DL: row})
    return cfg, cat, pg, clusters, aff


def test_affinity_folder_gate_allows_a_strong_top1(tmp_path):
    cfg, cat, pg, clusters, aff = _single_source_scenario(tmp_path, weak=False)
    dec = _decide(cfg, cat, pg, clusters, affinity=aff)
    d = dec.sets[0]
    assert d.target == UF
    assert DL + "/a.jpg" in d.bring and DL + "/b.jpg" in d.bring
    assert dec.affinity_stats["files_left"] == 0


def test_affinity_folder_gate_keeps_files_on_a_weak_top1(tmp_path):
    cfg, cat, pg, clusters, aff = _single_source_scenario(tmp_path, weak=True)
    dec = _decide(cfg, cat, pg, clusters, affinity=aff)
    d = dec.sets[0]
    assert DL + "/a.jpg" not in d.bring and DL + "/b.jpg" not in d.bring
    assert dec.affinity_stats["enabled"] and dec.affinity_stats["files_left"] == 2
    items = [r for r in dec.review if r["category"] == "weak-folder-match"]
    assert items and items[0]["where"] == DL
    assert items[0]["data"]["top1_folder"] == UF2


def test_affinity_identity_override_wins_over_a_weak_folder(tmp_path):
    # three photographs are verified in both the download and the user folder
    rows = {UF + "/1.jpg": {"hash": "u1"}, UF + "/2.jpg": {"hash": "u2"},
            UF + "/3.jpg": {"hash": "u3"},
            DL + "/1.jpg": {"hash": "d1"}, DL + "/2.jpg": {"hash": "d2"},
            DL + "/3.jpg": {"hash": "d3"}, DL + "/extra.jpg": {"hash": "d4"}}
    cfg = make_cfg(tmp_path)
    cat = make_cat(cfg, rows)
    pg = make_groups({"g1": [UF + "/1.jpg", DL + "/1.jpg"],
                      "g2": [UF + "/2.jpg", DL + "/2.jpg"],
                      "g3": [UF + "/3.jpg", DL + "/3.jpg"]})
    clusters = {0: [UF + "/1.jpg", UF + "/2.jpg", UF + "/3.jpg",
                    DL + "/1.jpg", DL + "/2.jpg", DL + "/3.jpg", DL + "/extra.jpg"]}
    aff = _affinity(folders={DL: {"top1_folder": UF2, "top1_share": "0.10",
                                  "top1_n": "1", "top2_n": "9",
                                  "same_coser_top1": "0"}})
    dec = _decide(cfg, cat, pg, clusters, affinity=aff)
    assert DL + "/extra.jpg" in dec.sets[0].bring


def test_affinity_collection_gate_is_per_image(tmp_path):
    rows = {UF + "/1.jpg": {"hash": "u1"}, UF + "/2.jpg": {"hash": "u2"},
            UF + "/3.jpg": {"hash": "u3"},
            CO + "/good.jpg": {"hash": "g"}, CO + "/bad.jpg": {"hash": "b"}}
    cfg = make_cfg(tmp_path)
    cat = make_cat(cfg, rows)
    pg = make_groups({})
    clusters = {0: [UF + "/1.jpg", UF + "/2.jpg", UF + "/3.jpg",
                    CO + "/good.jpg", CO + "/bad.jpg"]}
    aff = _affinity(tau=0.96, images={
        CO + "/good.jpg": {"best_u_folder": UF, "best_cos": "0.99",
                           "identity_partner": "0"},
        CO + "/bad.jpg": {"best_u_folder": UF, "best_cos": "0.50",
                          "identity_partner": "0"}})
    dec = _decide(cfg, cat, pg, clusters, affinity=aff)
    d = dec.sets[0]
    assert CO + "/good.jpg" in d.bring
    assert CO + "/bad.jpg" not in d.bring
    assert dec.affinity_stats["files_left"] == 1
    assert "weak-folder-match" in [r["category"] for r in dec.review]


def test_affinity_does_not_gate_a_new_folder(tmp_path):
    rows = {CO + "/n1.jpg": {"hash": "1"}, CO + "/n2.jpg": {"hash": "2"},
            CO + "/n3.jpg": {"hash": "3"}}
    cfg = make_cfg(tmp_path)
    cat = make_cat(cfg, rows)
    pg = make_groups({})
    clusters = {0: list(rows)}
    aff = _affinity(images={})                     # no affinity rows at all
    dec = _decide(cfg, cat, pg, clusters, affinity=aff, label="New Set")
    d = dec.sets[0]
    assert d.target_mode == "new"
    assert len(d.bring) == 3                       # not gated
    assert dec.affinity_stats["files_left"] == 0


def test_without_affinity_nothing_is_gated(tmp_path):
    cfg, cat, pg, clusters, _aff = _single_source_scenario(tmp_path, weak=True)
    dec = _decide(cfg, cat, pg, clusters, affinity=None)
    assert DL + "/a.jpg" in dec.sets[0].bring
    assert dec.affinity_stats.get("enabled") is False


def test_builder_records_coser_split_and_affinity_in_meta(tmp_path):
    rows = {"CoserA/char_a/1.jpg": {"hash": "a1"},
            "CoserA/char_a/2.jpg": {"hash": "a2"},
            "CoserB/char_b/1.jpg": {"hash": "b1"},
            "CoserB/char_b/2.jpg": {"hash": "b2"}}
    cfg = make_cfg(tmp_path)
    cat = make_cat(cfg, rows)
    pg = make_groups({})
    clusters = {0: list(rows)}
    from shashin.plan.builder import build
    tiers = make_tiers(cfg, cat)
    cl = make_clusters(clusters, cat)
    dec = Decider(cat, tiers, pg, cl, label_fn=lambda rels: None).decide()
    plan = build(cfg, cat, tiers, dec, pg, clustering=cl)
    assert plan.meta["clusters_split_by_coser"] >= 1
    assert "affinity_gate" in plan.meta
