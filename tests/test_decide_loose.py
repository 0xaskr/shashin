"""Decide extensions: loose photographs, relocations, split suggestions."""
from test_builder_lib import (CO, DL, EX, UF, UF2, decide, make_cat, make_cfg,
                              make_clusters, make_groups, make_tiers)


def _setup(tmp_path, rows, groups=None, clusters=None, exclude=(), label=None):
    cfg = make_cfg(tmp_path, exclude=exclude)
    cat = make_cat(cfg, rows)
    tiers = make_tiers(cfg, cat)
    return cfg, cat, tiers, decide(cat, tiers, make_groups(groups or {}),
                                   clusters or {}, label=label)


def test_loose_better_download_copy_replaces_user_copy(tmp_path):
    rows = {UF + "/1.jpg": {"hash": "u1"}, DL + "/a.jpg": {"hash": "d1"}}
    cfg, cat, tiers, dec = _setup(tmp_path, rows, {"g": [DL + "/a.jpg", UF + "/1.jpg"]})
    assert dec.sets == []
    assert len(dec.loose) == 1
    loose = dec.loose[0]
    assert loose.target == UF and loose.target_mode == "stay"
    assert loose.replace == {DL + "/a.jpg": UF + "/1.jpg"}
    assert loose.redundant == {UF + "/1.jpg": DL + "/a.jpg"}


def test_loose_without_user_copy_keeps_the_best_copy(tmp_path):
    rows = {DL + "/a.jpg": {"hash": "a"}, CO + "/b.jpg": {"hash": "b"}}
    cfg, cat, tiers, dec = _setup(tmp_path, rows, {"g": [DL + "/a.jpg", CO + "/b.jpg"]})
    loose = dec.loose[0]
    assert loose.target == DL
    assert loose.redundant == {CO + "/b.jpg": DL + "/a.jpg"}
    assert loose.replace == {}


def test_loose_never_moves_a_copy_out_of_another_user_folder(tmp_path):
    rows = {UF + "/1.jpg": {"hash": "a"}, UF2 + "/2.jpg": {"hash": "b"},
            DL + "/c.jpg": {"hash": "c"}}
    cfg, cat, tiers, dec = _setup(tmp_path, rows,
                                  {"g": [UF + "/1.jpg", UF2 + "/2.jpg", DL + "/c.jpg"]})
    loose = dec.loose[0]
    assert loose.target == UF
    assert UF2 + "/2.jpg" in loose.untouched
    assert UF2 + "/2.jpg" not in loose.redundant
    assert loose.redundant == {DL + "/c.jpg": UF + "/1.jpg"}


def test_loose_ignores_claimed_photographs(tmp_path):
    rows = {UF + "/1.jpg": {"hash": "a"}, DL + "/a.jpg": {"hash": "b"},
            UF + "/2.jpg": {"hash": "c"}}
    clusters = {0: [UF + "/1.jpg", DL + "/a.jpg", UF + "/2.jpg"]}
    cfg, cat, tiers, dec = _setup(tmp_path, rows,
                                  {"g": [UF + "/1.jpg", DL + "/a.jpg"]}, clusters)
    assert len(dec.sets) == 1
    assert dec.loose == []


def test_relocate_top_level_download_that_names_a_coser(tmp_path):
    # a top-level folder with " - " is a download; the coser folder already exists
    rows = {UF + "/1.jpg": {"hash": "u"},
            "CoserA - Stray Set [12P]/t1.jpg": {"hash": "t1"}}
    cfg, cat, tiers, dec = _setup(tmp_path, rows)
    assert dec.relocate == {"CoserA - Stray Set [12P]": "CoserA"}


def test_absorbed_download_is_not_relocated(tmp_path):
    rows = {UF + "/1.jpg": {"hash": "u1"}, UF + "/2.jpg": {"hash": "u2"},
            UF + "/3.jpg": {"hash": "u3"},
            "CoserA - Mixed Set [12P]/t1.jpg": {"hash": "t1"}}
    clusters = {0: [UF + "/1.jpg", UF + "/2.jpg", UF + "/3.jpg",
                    "CoserA - Mixed Set [12P]/t1.jpg"]}
    cfg, cat, tiers, dec = _setup(tmp_path, rows, clusters=clusters)
    fates = {f: v.state for f, v in dec.folders.items()}
    assert dec.sets[0].target == UF
    assert fates["CoserA - Mixed Set [12P]"] == "absorbed"
    assert "CoserA - Mixed Set [12P]" not in dec.relocate


def test_nested_download_folder_is_not_relocated(tmp_path):
    rows = {UF + "/1.jpg": {"hash": "u"}, "CoserA/Inner - Set [12P]/t.jpg": {"hash": "t"}}
    cfg, cat, tiers, dec = _setup(tmp_path, rows)
    assert dec.relocate == {}


def test_split_suggestion_for_a_non_collection_folder(tmp_path):
    rows = {f"{UF}/{i}.jpg": {"hash": f"h{i}"} for i in range(1, 13)}
    clusters = {0: [f"{UF}/{i}.jpg" for i in range(1, 7)],
                1: [f"{UF}/{i}.jpg" for i in range(7, 13)]}
    cfg, cat, tiers, dec = _setup(tmp_path, rows, clusters=clusters)
    items = [r for r in dec.review if r["category"] == "split-suggestion"]
    assert len(items) == 1
    assert items[0]["where"] == UF
    assert len(items[0]["data"]["clusters"]) == 2


def test_no_split_suggestion_for_a_collection(tmp_path):
    rows = {f"{CO}/{i}.jpg": {"hash": f"h{i}"} for i in range(1, 13)}
    clusters = {0: [f"{CO}/{i}.jpg" for i in range(1, 7)],
                1: [f"{CO}/{i}.jpg" for i in range(7, 13)]}
    cfg, cat, tiers, dec = _setup(tmp_path, rows, clusters=clusters)
    assert [r for r in dec.review if r["category"] == "split-suggestion"] == []


def test_excluded_folder_files_are_never_touched(tmp_path):
    rows = {EX + "/ai1.jpg": {"hash": "x"}, EX + "/ai2.jpg": {"hash": "y"}}
    cfg, cat, tiers, dec = _setup(tmp_path, rows, exclude=(EX,))
    assert dec.sets == [] and dec.loose == []
    assert all(not r["where"].startswith(EX) for r in dec.review)
