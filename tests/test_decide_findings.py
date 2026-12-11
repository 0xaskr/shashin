"""Reviewer findings on decide.py: B1 and M1-M8, each with a synthetic probe."""
from test_builder_lib import (CO, CO2, DL, EX, UF, UF2, decide, make_cat, make_cfg,
                              make_clusters, make_groups, make_tiers, order_fn,
                              review_ctx)

from shashin.plan import model as M
from shashin.plan.builder import build
from shashin.plan.review import review
from shashin.plan.simulate import simulate
from shashin.tiers import TierContext, Tiers


def _setup(tmp_path, rows, groups=None, clusters=None, label=None, multi_set=(),
           exclude=(), ad_patterns=()):
    cfg = make_cfg(tmp_path, exclude=exclude, ad_patterns=ad_patterns)
    cat = make_cat(cfg, rows)
    tiers = Tiers(cfg, TierContext.from_catalog(cat, set(multi_set or ())))
    pg = make_groups(groups or {})
    dec = decide(cat, tiers, pg, clusters or {}, label=label)
    return cfg, cat, tiers, pg, dec, make_clusters(clusters or {}, cat)


def _build(setup, **kwargs):
    cfg, cat, tiers, pg, dec, cl = setup
    return build(cfg, cat, tiers, dec, pg, clustering=cl,
                 order_fn=kwargs.pop("order_fn", order_fn("ok")), **kwargs)


def _img_rows(n, folder, prefix="p", extra=None, start=1):
    rows = {f"{folder}/{prefix}{i}.jpg": {"hash": f"{prefix}{i}"}
            for i in range(start, start + n)}
    rows.update(extra or {})
    return rows


# --------------------------------------------------------------------- B1/M8
def test_advert_images_never_become_a_set_or_follow_one(tmp_path):
    rows = {UF + "/1.jpg": {"hash": "u1"}, UF + "/2.jpg": {"hash": "u2"},
            UF + "/3.jpg": {"hash": "u3"},
            DL + "/a.jpg": {"hash": "a"},
            DL + "/ewm_123.jpg": {"hash": "ad1"},
            UF2 + "/ewm_123.jpg": {"hash": "ad2"}}
    clusters = {0: [UF + "/1.jpg", UF + "/2.jpg", UF + "/3.jpg", DL + "/a.jpg",
                    DL + "/ewm_123.jpg", UF2 + "/ewm_123.jpg"]}
    cfg, cat, tiers, pg, dec, cl = _setup(tmp_path, rows, clusters=clusters,
                                          ad_patterns=[r"^ewm_"])
    for d in dec.sets:
        assert not any("ewm_" in r for r in d.photographs)
        assert not any("ewm_" in r for r in d.bring)
        assert not any("ewm_" in r for r in d.bring_media)
    plan = _build((cfg, cat, tiers, pg, dec, cl),
                  audit={"adverts": [DL + "/ewm_123.jpg", UF2 + "/ewm_123.jpg"]})
    sim = simulate(plan, cat)
    assert not sim.refused
    assert sim.final_of(DL + "/ewm_123.jpg")[0] == "quar"


def test_b1_a_source_folder_follows_its_set_with_videos_and_leftovers(tmp_path):
    rows = {
        UF + "/a.jpg": {"hash": "u1"}, UF + "/b.jpg": {"hash": "u2"},
        UF + "/c.jpg": {"hash": "u3"},
    }
    rows.update({f"{DL}/d{i}.jpg": {"hash": f"d{i}"} for i in range(1, 10)})
    rows[DL + "/noise.jpg"] = {"hash": "n1"}
    rows[DL + "/clip.mp4"] = {"kind": "video", "size": 100}
    rows[DL + "/note.txt"] = {"kind": "other", "size": 3}
    rows[EX + "/ai.jpg"] = {"hash": "ai"}
    clusters = {0: [UF + "/a.jpg", UF + "/b.jpg", UF + "/c.jpg"]
                + [f"{DL}/d{i}.jpg" for i in range(1, 10)]}
    cfg, cat, tiers, pg, dec, cl = _setup(tmp_path, rows, clusters=clusters,
                                          exclude=(EX,))
    assert len(dec.sets) == 1
    d = dec.sets[0]
    assert d.target == UF and d.target_mode == "user"
    # 9 of the folder's 10 images go to one target -> the rest of the folder follows
    assert DL + "/noise.jpg" in d.bring_media
    assert DL + "/clip.mp4" in d.bring_media
    assert DL + "/note.txt" in dec.cleanup
    assert dec.folders[DL].state == "absorbed"
    plan = _build((cfg, cat, tiers, pg, dec, cl))
    sim = simulate(plan, cat)
    assert not sim.refused
    assert (sim.final_of(DL + "/noise.jpg") or ("", ""))[0] == "lib"
    assert sim.final_of(DL + "/clip.mp4") == ("lib", UF + "/clip.mp4")
    assert sim.final_of(DL + "/note.txt")[0] == "quar"
    report = review(review_ctx(cfg, plan, cat, pg, tiers))
    assert report.ok, report.to_text()


def test_b1_a_partial_folder_gets_a_review_item(tmp_path):
    rows = _img_rows(4, UF, "u")
    rows.update({
        UF + "/u1.jpg": {"hash": "u1"},
        DL + "/a.jpg": {"hash": "a1"}, DL + "/b.jpg": {"hash": "b1"},
        DL + "/keep.jpg": {"hash": "k1"},
    })
    clusters = {0: [UF + "/u1.jpg", UF + "/u2.jpg", UF + "/u3.jpg",
                    DL + "/a.jpg", DL + "/b.jpg"]}
    cfg, cat, tiers, pg, dec, cl = _setup(tmp_path, rows, clusters=clusters)
    assert DL in dec.folders and dec.folders[DL].state == "partial"
    assert "partial-leftover" in [r["category"] for r in dec.review]


# ------------------------------------------------------------------------ M1
def test_m1_evidence_needs_a_verified_chain_to_the_target(tmp_path):
    rows = {
        UF + "/u1.jpg": {"hash": "u1"}, UF + "/u2.jpg": {"hash": "u2"},
        UF + "/u3.jpg": {"hash": "u3"},
        DL + "/a1.jpg": {"hash": "a1"}, DL + "/a2.jpg": {"hash": "a2"},
        "CoserA/Set B [8P]/b1.jpg": {"hash": "b1"},
        "CoserA/Set B [8P]/b2.jpg": {"hash": "b2"},
    }
    # the two downloads share photographs with each other, never with the user folder
    groups = {"g1": [DL + "/a1.jpg", "CoserA/Set B [8P]/b1.jpg"],
              "g2": [DL + "/a2.jpg", "CoserA/Set B [8P]/b2.jpg"]}
    clusters = {0: [UF + "/u1.jpg", UF + "/u2.jpg", UF + "/u3.jpg",
                    DL + "/a1.jpg", DL + "/a2.jpg",
                    "CoserA/Set B [8P]/b1.jpg", "CoserA/Set B [8P]/b2.jpg"]}
    cfg, cat, tiers, pg, dec, cl = _setup(tmp_path, rows, groups=groups,
                                          clusters=clusters)
    d = dec.sets[0]
    assert d.target == UF
    assert d.evidence[DL] == "embedding"
    assert d.severity == "confirm"


def test_m1_direct_verified_link_marks_the_source_verified(tmp_path):
    rows = {UF + "/u1.jpg": {"hash": "x"}, UF + "/u2.jpg": {"hash": "u2"},
            UF + "/u3.jpg": {"hash": "u3"},
            DL + "/a1.jpg": {"hash": "x"}, DL + "/a2.jpg": {"hash": "d2"}}
    groups = {"g1": [UF + "/u1.jpg", DL + "/a1.jpg"]}
    clusters = {0: [UF + "/u1.jpg", UF + "/u2.jpg", UF + "/u3.jpg",
                    DL + "/a1.jpg", DL + "/a2.jpg"]}
    cfg, cat, tiers, pg, dec, cl = _setup(tmp_path, rows, groups=groups,
                                          clusters=clusters)
    d = dec.sets[0]
    assert d.evidence[DL] == "verified" and d.severity == "auto"


# ------------------------------------------------------------------------ M7
def test_m7_no_replace_with_a_byte_identical_copy(tmp_path):
    rows = {UF + "/1.jpg": {"hash": "same"}, UF + "/2.jpg": {"hash": "u2"},
            UF + "/3.jpg": {"hash": "u3"},
            DL + "/a.jpg": {"hash": "same"}}
    groups = {"g1": [DL + "/a.jpg", UF + "/1.jpg"]}   # download copy ranks better
    clusters = {0: [UF + "/1.jpg", UF + "/2.jpg", UF + "/3.jpg", DL + "/a.jpg"]}
    cfg, cat, tiers, pg, dec, cl = _setup(tmp_path, rows, groups=groups,
                                          clusters=clusters)
    d = dec.sets[0]
    assert d.replace == {}                         # byte-identical: the owner's file stays
    # the recorded keeper (the download copy) is never quarantined either
    assert DL + "/a.jpg" in d.untouched


def test_m7_the_owners_sidecar_stays_at_the_target(tmp_path):
    rows = {UF + "/1.jpg": {"hash": "owner"}, UF + "/1.xmp": {"kind": "sidecar"},
            UF + "/2.jpg": {"hash": "u2"}, UF + "/3.jpg": {"hash": "u3"},
            DL + "/a.jpg": {"hash": "better"},
            DL + "/a.xmp": {"kind": "sidecar"}}
    groups = {"g1": [DL + "/a.jpg", UF + "/1.jpg"]}
    clusters = {0: [UF + "/1.jpg", UF + "/2.jpg", UF + "/3.jpg", DL + "/a.jpg"]}
    setup = _setup(tmp_path, rows, groups=groups, clusters=clusters)
    plan = _build(setup)
    cfg, cat = setup[0], setup[1]
    sim = simulate(plan, cat)
    assert not sim.refused
    media = sim.final_of(DL + "/a.jpg")
    assert media == ("lib", UF + "/001_1.jpg")
    # each sidecar follows its own media: the replaced copy's labels go to
    # quarantine with it, the incoming sidecar travels to the target
    assert sim.final_of(UF + "/1.xmp")[0] == "quar"
    assert sim.final_of(DL + "/a.xmp") == ("lib", UF + "/001_1.xmp")


# ------------------------------------------------------------------------ M2
def test_m2_a_user_folder_holding_min_claim_beats_a_small_download(tmp_path):
    rows = _img_rows(3, UF, "set")                 # 3 set photographs
    rows.update({f"{UF}/other{i}.jpg": {"hash": f"o{i}"} for i in range(1, 4)})
    rows.update(_img_rows(3, DL, "dl"))
    rows.update(_img_rows(6, CO, "co"))
    photos = ([f"{UF}/set{i}.jpg" for i in range(1, 4)]
              + [f"{DL}/dl{i}.jpg" for i in range(1, 4)]
              + [f"{CO}/co{i}.jpg" for i in range(1, 7)])
    cfg, cat, tiers, pg, dec, cl = _setup(tmp_path, rows, clusters={0: photos})
    d = dec.sets[0]
    assert d.target == UF and d.target_mode == "user"


def test_m2_untouched_copies_become_review_items(tmp_path):
    rows = {UF + "/1.jpg": {"hash": "a"}, UF2 + "/1b.jpg": {"hash": "b"},
            UF2 + "/1c.jpg": {"hash": "c"},
            DL + "/a.jpg": {"hash": "a"}, DL + "/b.jpg": {"hash": "b"}}
    groups = {"g1": [UF + "/1.jpg", DL + "/a.jpg"],
              "g2": [UF2 + "/1b.jpg", UF2 + "/1c.jpg"]}   # same-folder duplicates
    clusters = {0: [UF + "/1.jpg", UF2 + "/1b.jpg", UF2 + "/1c.jpg",
                    DL + "/a.jpg", DL + "/b.jpg"]}
    cfg, cat, tiers, pg, dec, cl = _setup(tmp_path, rows, groups=groups,
                                          clusters=clusters)
    d = dec.sets[0]
    if UF2 + "/1b.jpg" in d.untouched:
        cats = [r["category"] for r in dec.review]
        assert "set-split-across-user-folders" in cats or \
            "copy-in-other-user-folder" in cats


# ------------------------------------------------------------------------ M3
def test_m3_an_ancestor_never_absorbs_its_bigger_subfolder(tmp_path):
    parent = "CoserA/Char_Work"
    leaf = f"{parent}/Set [100P-200MB]"
    rows = {f"{parent}/preview{i}.jpg": {"hash": f"p{i}"} for i in range(1, 6)}
    rows.update({f"{leaf}/s{i}.jpg": {"hash": f"s{i}"} for i in range(1, 96)})
    photos = [f"{parent}/preview{i}.jpg" for i in range(1, 6)] + \
             [f"{leaf}/s{i}.jpg" for i in range(1, 96)]
    cfg, cat, tiers, pg, dec, cl = _setup(tmp_path, rows, clusters={0: photos})
    d = dec.sets[0]
    assert d.target == leaf and d.target_mode == "download"


# ------------------------------------------------------------------------ M4
def test_m4_duplicate_user_folders_get_a_review_item(tmp_path):
    other = "CoserA/Copy_Work"
    rows = {f"{UF}/p{i}.jpg": {"hash": f"h{i}"} for i in range(1, 11)}
    rows.update({f"{other}/p{i}.jpg": {"hash": f"h{i}"} for i in range(1, 10)})
    groups = {f"g{i}": [f"{UF}/p{i}.jpg", f"{other}/p{i}.jpg"]
              for i in range(1, 10)}
    cfg, cat, tiers, pg, dec, cl = _setup(tmp_path, rows, groups=groups, clusters={})
    assert "duplicate-user-folders" in [r["category"] for r in dec.review]


# ------------------------------------------------------------------------ M5
def test_m5_new_folder_name_is_ascii_and_safe(tmp_path):
    rows = {f"{CO}/n{i}.jpg": {"hash": f"n{i}"} for i in range(1, 4)}
    cfg, cat, tiers, pg, dec, cl = _setup(tmp_path, rows,
                                          clusters={0: [f"{CO}/n{i}.jpg"
                                                        for i in range(1, 4)]},
                                          label="角色/../..")
    d = dec.sets[0]
    assert d.target_mode == "new"
    parts = d.target.split("/")
    assert parts[0] == "CoserA" and len(parts) == 2
    assert all(ord(ch) < 128 for ch in parts[1])
    assert ".." not in parts[1] and "/" not in parts[1]


def test_m5_new_folder_needs_a_user_coser(tmp_path):
    top = "SomePublisher - Set [10P-5MB]"
    rows = {f"{top}/n{i}.jpg": {"hash": f"n{i}"} for i in range(1, 4)}
    cfg, cat, tiers, pg, dec, cl = _setup(tmp_path, rows,
                                          clusters={0: list(rows)},
                                          label="Some Set")
    assert dec.sets == []
    assert "set-needs-home" in [r["category"] for r in dec.review]


def test_m5_two_new_sets_with_the_same_label_stay_unique(tmp_path):
    rows = {f"{CO}/a{i}.jpg": {"hash": f"a{i}", "taken": "2024-01-05 10:00:00"}
            for i in range(1, 4)}
    rows.update({f"{CO}/b{i}.jpg": {"hash": f"b{i}", "taken": "2024-02-05 10:00:00"}
                 for i in range(1, 4)})
    clusters = {0: [f"{CO}/a{i}.jpg" for i in range(1, 4)],
                1: [f"{CO}/b{i}.jpg" for i in range(1, 4)]}
    cfg, cat, tiers, pg, dec, cl = _setup(tmp_path, rows, clusters=clusters,
                                          label="Nice Set")
    targets = [s.target for s in dec.sets]
    assert len(targets) == 2
    assert len({t.casefold() for t in targets}) == 2


def test_m5_new_folder_nests_under_the_character_folder(tmp_path):
    char = "CoserA/Char_Work"
    rows = {f"{char}/Big collection/x/n{i}.jpg": {"hash": f"n{i}"}
            for i in range(1, 4)}
    cfg, cat, tiers, pg, dec, cl = _setup(tmp_path, rows,
                                          clusters={0: list(rows)},
                                          label="Nice Set")
    d = dec.sets[0]
    assert d.target_mode == "new"
    assert d.target == f"{char}/Nice Set"


# ------------------------------------------------------------------------ M6
def test_m6_a_top_level_download_is_never_a_target(tmp_path):
    top = "CoserA - Stray [12P-40MB]"
    rows = {UF + "/u1.jpg": {"hash": "u1"}}
    rows.update({f"{top}/t{i}.jpg": {"hash": f"t{i}"} for i in range(1, 5)})
    cfg, cat, tiers, pg, dec, cl = _setup(
        tmp_path, rows, clusters={0: [f"{top}/t{i}.jpg" for i in range(1, 5)]},
        label="Some Set")
    for d in dec.sets:
        assert d.target != top
    assert dec.sets and dec.sets[0].target_mode == "new"


# ------------------------------------------------------------------------ M8
def test_m8_a_folder_split_between_targets_does_not_move(tmp_path):
    rows = {f"{UF}/a{i}.jpg": {"hash": f"a{i}"} for i in range(1, 4)}
    rows.update({f"{UF2}/b{i}.jpg": {"hash": f"b{i}"} for i in range(1, 4)})
    rows.update({f"{DL}/m{i}.jpg": {"hash": f"m{i}"} for i in range(1, 7)})
    clusters = {
        0: [f"{UF}/a{i}.jpg" for i in range(1, 4)] + [f"{DL}/m{i}.jpg" for i in range(1, 4)],
        1: [f"{UF2}/b{i}.jpg" for i in range(1, 4)] + [f"{DL}/m{i}.jpg" for i in range(4, 7)],
    }
    cfg, cat, tiers, pg, dec, cl = _setup(tmp_path, rows, clusters=clusters)
    assert "folder-split-by-clustering" in [r["category"] for r in dec.review]
    all_bring = {r for d in dec.sets for r in list(d.bring) + list(d.replace)}
    assert not any(r.startswith(DL + "/") for r in all_bring)
    # "none of its files move" includes quarantine: no redundant copy of that folder
    all_redundant = {r for d in list(dec.sets) + list(dec.loose) for r in d.redundant}
    assert not any(r.startswith(DL + "/") for r in all_redundant)
