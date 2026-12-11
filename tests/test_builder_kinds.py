"""Plan builder: every kind of action, on synthetic libraries."""
import os

from test_builder_lib import (CO, DL, EX, UF, UF2, decide, make_cat, make_cfg,
                              make_clusters, make_groups, make_tiers, order_fn,
                              review_ctx)

from shashin.plan.builder import build
from shashin.plan.review import review
from shashin.plan.simulate import simulate


def _decide_setup(tmp_path, rows, groups=None, clusters=None, exclude=(), label=None,
                  multi_set=()):
    cfg = make_cfg(tmp_path, exclude=exclude)
    cat = make_cat(cfg, rows)
    tiers = make_tiers(cfg, cat, multi_set=multi_set)
    pg = make_groups(groups or {})
    dec = decide(cat, tiers, pg, clusters or {}, label=label)
    return cfg, cat, tiers, pg, dec, make_clusters(clusters or {}, cat)


def _build(setup, **kwargs):
    cfg, cat, tiers, pg, dec, cl = setup
    return build(cfg, cat, tiers, dec, pg, clustering=cl,
                 order_fn=kwargs.pop("order_fn", order_fn("ok")), **kwargs)


def test_advert_images_are_quarantined(tmp_path):
    rows = {DL + "/ewm_123.jpg": {"hash": "a"}, DL + "/e1.jpg": {"hash": "b"}}
    setup = _decide_setup(tmp_path, rows)
    plan = _build(setup, audit={"adverts": [DL + "/ewm_123.jpg"]})
    actions = [a for a in plan.actions if a.kind == "ad-quarantine"]
    assert len(actions) == 1
    assert actions[0].ops[0].dst_area == "quar"
    sim = simulate(plan, setup[1])
    assert sim.final_of(DL + "/ewm_123.jpg")[0] == "quar"
    assert sim.final_of(DL + "/e1.jpg") == ("lib", DL + "/e1.jpg")


def test_format_fix_renames_and_unknown_container_is_reported(tmp_path):
    rows = {DL + "/fake.jpg": {"hash": "f"}, DL + "/odd.bin": {"hash": "o"}}
    setup = _decide_setup(tmp_path, rows)
    audit = {"formats": [
        {"rel": DL + "/fake.jpg", "ext": ".jpg", "sniffed": "PNG", "fix_ext": ".png"},
        {"rel": DL + "/odd.bin", "ext": ".bin", "sniffed": "UNKNOWN", "fix_ext": ""},
    ]}
    plan = _build(setup, audit=audit)
    assert [a.kind for a in plan.actions] == ["format-fix"]
    sim = simulate(plan, setup[1])
    assert sim.final_of(DL + "/fake.jpg") == ("lib", DL + "/fake.png")
    assert "format-unknown" in [r.category for r in plan.review]


def test_contained_archive_is_quarantined_encrypted_stays(tmp_path):
    rows = {DL + "/pack.zip": {"kind": "archive", "hash": "p"},
            DL + "/locked.rar": {"kind": "archive", "hash": "l"}}
    setup = _decide_setup(tmp_path, rows)
    audit = {"archives": [
        {"rel": DL + "/pack.zip", "status": "CONTAINED", "members": 2, "matched": 2},
        {"rel": DL + "/locked.rar", "status": "ENCRYPTED", "members": 2, "matched": 0},
    ]}
    plan = _build(setup, audit=audit)
    assert [a.kind for a in plan.actions] == ["archive-quarantine"]
    sim = simulate(plan, setup[1])
    assert sim.final_of(DL + "/pack.zip")[0] == "quar"
    assert sim.final_of(DL + "/locked.rar") == ("lib", DL + "/locked.rar")
    assert "archive-encrypted" in [r.category for r in plan.review]


def test_video_duplicates_keep_the_better_copy(tmp_path):
    rows = {UF + "/v.mp4": {"kind": "video", "size": 100},
            DL + "/v.mp4": {"kind": "video", "size": 200},
            "CoserA/Set D [6P]/d1.mp4": {"kind": "video", "size": 50},
            "CoserA/Set E [6P]/d2.mp4": {"kind": "video", "size": 50}}
    setup = _decide_setup(tmp_path, rows)
    vdups = [
        {"a": UF + "/v.mp4", "b": DL + "/v.mp4", "kind": "reencode",
         "keeper": DL + "/v.mp4", "evidence": "frames"},
        {"a": "CoserA/Set D [6P]/d1.mp4", "b": "CoserA/Set E [6P]/d2.mp4",
         "kind": "identical", "keeper": "CoserA/Set D [6P]/d1.mp4", "evidence": "payload"},
    ]
    plan = _build(setup, video_dups=vdups)
    sim = simulate(plan, setup[1])
    assert not sim.refused
    # the better copy takes the user-folder copy's place and name
    assert sim.final_of(DL + "/v.mp4") == ("lib", UF + "/v.mp4")
    assert sim.final_of(UF + "/v.mp4")[0] == "quar"
    # the identical extra copy goes to quarantine, the keeper stays
    assert sim.final_of("CoserA/Set E [6P]/d2.mp4")[0] == "quar"
    assert sim.final_of("CoserA/Set D [6P]/d1.mp4") == \
        ("lib", "CoserA/Set D [6P]/d1.mp4")


def test_video_copies_in_another_user_folder_stay(tmp_path):
    rows = {UF + "/keeper.mp4": {"kind": "video", "size": 50},
            UF2 + "/d2.mp4": {"kind": "video", "size": 50},
            DL + "/d3.mp4": {"kind": "video", "size": 50}}
    setup = _decide_setup(tmp_path, rows)
    plan = _build(setup, video_dups=[
        {"a": UF + "/keeper.mp4", "b": UF2 + "/d2.mp4", "kind": "identical",
         "keeper": UF + "/keeper.mp4"},
        {"a": UF + "/keeper.mp4", "b": DL + "/d3.mp4", "kind": "identical",
         "keeper": UF + "/keeper.mp4"}])
    sim = simulate(plan, setup[1])
    assert sim.final_of(UF + "/keeper.mp4") == ("lib", UF + "/keeper.mp4")
    # a worse copy in another user folder is never moved, only reported
    assert sim.final_of(UF2 + "/d2.mp4") == ("lib", UF2 + "/d2.mp4")
    assert sim.final_of(DL + "/d3.mp4")[0] == "quar"
    assert "video-in-user-folder" in [r.category for r in plan.review]


def test_name_fix_renames_files_and_folders(tmp_path):
    rows = {"CoserA/Garbled Folder/x.jpg": {"hash": "x"},
            "CoserA/Fine/dirty.jpg": {"hash": "d"}}
    setup = _decide_setup(tmp_path, rows)
    names = [
        {"path": "CoserA/Garbled Folder", "kind": "folder",
         "component": "Garbled Folder", "decoded": "Clean Folder",
         "method": "cp437", "confidence": "high", "sibling_conflict": ""},
        {"path": "CoserA/Fine/dirty.jpg", "kind": "file",
         "component": "dirty.jpg", "decoded": "clean.jpg",
         "method": "cp437", "confidence": "high", "sibling_conflict": ""},
    ]
    plan = _build(setup, names=names)
    kinds = sorted(a.kind for a in plan.actions)
    assert kinds == ["name-fix", "name-fix"]
    sim = simulate(plan, setup[1])
    assert not sim.refused
    assert sim.final_of("CoserA/Garbled Folder/x.jpg") == \
        ("lib", "CoserA/Clean Folder/x.jpg")
    assert sim.final_of("CoserA/Fine/dirty.jpg") == ("lib", "CoserA/Fine/clean.jpg")
    cfg, cat, tiers, pg = setup[0], setup[1], setup[2], setup[3]
    report = review(review_ctx(cfg, plan, cat, pg, tiers))
    assert report.check("4.sidecars").status == "pass"


def test_name_fix_onto_identical_sibling_quarantines_the_garbled_copy(tmp_path):
    rows = {"CoserA/Fine/dirty.jpg": {"hash": "same", "size": 10},
            "CoserA/Fine/clean.jpg": {"hash": "same", "size": 10}}
    setup = _decide_setup(tmp_path, rows)
    names = [{"path": "CoserA/Fine/dirty.jpg", "kind": "file",
              "component": "dirty.jpg", "decoded": "clean.jpg",
              "method": "cp437", "confidence": "high", "sibling_conflict": "1"}]
    plan = _build(setup, names=names)
    assert [a.kind for a in plan.actions] == ["name-fix"]
    sim = simulate(plan, setup[1])
    assert sim.final_of("CoserA/Fine/dirty.jpg")[0] == "quar"
    assert sim.final_of("CoserA/Fine/clean.jpg") == ("lib", "CoserA/Fine/clean.jpg")


def test_duplicate_garbled_folder_is_quarantined_not_renamed(tmp_path):
    rows = {"CoserA/Fine/clean.jpg": {"hash": "same", "size": 10},
            "CoserA/Garbled/clean.jpg": {"hash": "same", "size": 10}}
    setup = _decide_setup(tmp_path, rows)
    names = [{"path": "CoserA/Garbled", "kind": "folder", "component": "Garbled",
              "decoded": "Fine", "method": "cp437", "confidence": "high",
              "sibling_conflict": "1"}]
    plan = _build(setup, names=names)
    assert [a.kind for a in plan.actions] == ["name-fix"]
    op = plan.actions[0].ops[0]
    assert op.dst_area == "quar" and op.role == "dir"
    assert plan.actions[0].severity == "confirm"
    sim = simulate(plan, setup[1])
    assert sim.final_of("CoserA/Garbled/clean.jpg")[0] == "quar"
    assert sim.final_of("CoserA/Fine/clean.jpg") == ("lib", "CoserA/Fine/clean.jpg")


def test_relocate_moves_the_folder_with_its_name(tmp_path):
    rows = {UF + "/1.jpg": {"hash": "u"},
            "CoserA - Stray Set [12P]/t1.jpg": {"hash": "t"}}
    setup = _decide_setup(tmp_path, rows)
    plan = _build(setup)
    assert [a.kind for a in plan.actions] == ["relocate"]
    assert plan.actions[0].severity == "confirm"
    op = plan.actions[0].ops[0]
    assert op.role == "dir" and op.src == "CoserA - Stray Set [12P]"
    assert op.dst == "CoserA/CoserA - Stray Set [12P]"
    sim = simulate(plan, setup[1])
    assert sim.final_of("CoserA - Stray Set [12P]/t1.jpg") == \
        ("lib", "CoserA/CoserA - Stray Set [12P]/t1.jpg")


def test_cleanup_quarantines_leftovers_and_reports_empty_folders(tmp_path):
    rows = {UF + "/1.jpg": {"hash": "u1"}, UF + "/2.jpg": {"hash": "u2"},
            UF + "/3.jpg": {"hash": "u3"},
            DL + "/a.jpg": {"hash": "d"}, DL + "/readme.txt": {"kind": "other"},
            DL + "/note.json": {"kind": "other"},
            EX + "/ai.jpg": {"hash": "ai"}}
    clusters = {0: [UF + "/1.jpg", UF + "/2.jpg", UF + "/3.jpg", DL + "/a.jpg"]}
    setup = _decide_setup(tmp_path, rows, clusters=clusters, exclude=(EX,))
    plan = _build(setup)
    sim = simulate(plan, setup[1])
    assert not sim.refused
    assert sim.final_of(DL + "/readme.txt")[0] == "quar"
    assert sim.final_of(DL + "/note.json")[0] == "quar"
    # the emptied folder itself is removed by a cleanup rmdir op (deepest first)
    rmdir = [op for a in plan.actions if a.kind == "cleanup"
             for op in a.ops if op.op == "rmdir"]
    assert DL in [op.src for op in rmdir]
    dirs = {e.rel for e in sim.state.entries.values()
            if e.is_dir and e.area == "lib"}
    assert DL not in dirs
    assert plan.meta["summary"]["empty_folders"] == 0


def test_new_set_gets_an_ascii_folder(tmp_path):
    rows = {f"{CO}/{i}.jpg": {"hash": f"h{i}"} for i in range(1, 5)}
    clusters = {0: [f"{CO}/{i}.jpg" for i in range(1, 5)]}
    setup = _decide_setup(tmp_path, rows, clusters=clusters, label="Caf茅 Set")
    plan = _build(setup)
    action = plan.actions[0]
    assert action.kind == "set-new" and action.severity == "confirm"
    folder = os.path.dirname(action.ops[0].dst)
    assert folder.startswith("CoserA/")
    assert all(ord(ch) < 128 for ch in folder.split("/")[-1])
    sim = simulate(plan, setup[1])
    assert not sim.refused


def test_videos_of_a_mixed_download_are_split_by_capture_day(tmp_path):
    rows = {
        "CoserA/CharA_Work/a1.jpg": {"hash": "a1", "taken": "2024-01-01 10:00:00"},
        "CoserA/CharA_Work/a2.jpg": {"hash": "a2", "taken": "2024-01-01 10:01:00"},
        "CoserA/CharA_Work/a3.jpg": {"hash": "a3", "taken": "2024-01-01 10:02:00"},
        "CoserA/CharB_Work/b1.jpg": {"hash": "b1", "taken": "2024-02-01 10:00:00"},
        "CoserA/CharB_Work/b2.jpg": {"hash": "b2", "taken": "2024-02-01 10:01:00"},
        "CoserA/CharB_Work/b3.jpg": {"hash": "b3", "taken": "2024-02-01 10:02:00"},
        DL + "/mix1.jpg": {"hash": "m1", "taken": "2024-01-01 11:00:00"},
        DL + "/mix2.jpg": {"hash": "m2", "taken": "2024-01-01 11:01:00"},
        DL + "/mix3.jpg": {"hash": "m3", "taken": "2024-02-01 11:00:00"},
        DL + "/mix4.jpg": {"hash": "m4", "taken": "2024-02-01 11:01:00"},
        DL + "/v1.mp4": {"kind": "video", "size": 100, "taken": "2024-01-01 12:00:00"},
        DL + "/v2.mp4": {"kind": "video", "size": 100, "taken": "2024-01-01 12:05:00"},
        DL + "/v3.mp4": {"kind": "video", "size": 100, "taken": "2024-01-01 12:10:00"},
        DL + "/v4.mp4": {"kind": "video", "size": 100, "taken": "2024-02-01 12:00:00"},
        DL + "/v5.mp4": {"kind": "video", "size": 100, "taken": "2024-02-01 12:05:00"},
    }
    clusters = {
        0: ["CoserA/CharA_Work/a1.jpg", "CoserA/CharA_Work/a2.jpg",
            "CoserA/CharA_Work/a3.jpg", DL + "/mix1.jpg", DL + "/mix2.jpg"],
        1: ["CoserA/CharB_Work/b1.jpg", "CoserA/CharB_Work/b2.jpg",
            "CoserA/CharB_Work/b3.jpg", DL + "/mix3.jpg", DL + "/mix4.jpg"],
    }
    setup = _decide_setup(tmp_path, rows, clusters=clusters, multi_set=(DL,))
    plan = _build(setup)
    sim = simulate(plan, setup[1])
    assert not sim.refused
    a_videos = [r for r in ("v1", "v2", "v3", "v4", "v5")
                if (sim.final_of(DL + f"/{r}.mp4") or ("", ""))[1].startswith(
                    "CoserA/CharA_Work/")]
    b_videos = [r for r in ("v1", "v2", "v3", "v4", "v5")
                if (sim.final_of(DL + f"/{r}.mp4") or ("", ""))[1].startswith(
                    "CoserA/CharB_Work/")]
    assert (len(a_videos), len(b_videos)) == (3, 2)


def test_excluded_folders_get_no_ops(tmp_path):
    rows = {EX + "/fake.jpg": {"hash": "x"}, EX + "/advert.jpg": {"hash": "y"}}
    setup = _decide_setup(tmp_path, rows, exclude=(EX,))
    plan = _build(setup, audit={"adverts": [EX + "/advert.jpg"],
                                "formats": [{"rel": EX + "/fake.jpg", "ext": ".jpg",
                                             "sniffed": "PNG", "fix_ext": ".png"}]})
    assert plan.actions == []
    sim = simulate(plan, setup[1])
    assert sim.final_of(EX + "/fake.jpg") == ("lib", EX + "/fake.jpg")


def test_garbled_folder_on_identical_clean_sibling_is_quarantined(tmp_path):
    rows = {"CoserA/Fine/1.jpg": {"hash": "same", "size": 10},
            "CoserA/Garbled/1.jpg": {"hash": "same", "size": 10}}
    setup = _decide_setup(tmp_path, rows)
    names = [{"path": "CoserA/Garbled", "kind": "dir", "component": "Garbled",
              "decoded": "Fine", "method": "cp437", "confidence": "high",
              "sibling_conflict": "exists: dir 'Fine'; contents 1 vs 1 files: "
                                  "1 same decoded names, 1 same size, "
                                  "1 of 1 hashed media byte-identical"}]
    plan = _build(setup, names=names)
    assert [a.kind for a in plan.actions] == ["name-fix"]
    assert plan.actions[0].severity == "confirm"
    op = plan.actions[0].ops[0]
    assert op.dst_area == "quar" and op.role == "dir"
    sim = simulate(plan, setup[1])
    assert not sim.refused
    assert sim.final_of("CoserA/Garbled/1.jpg")[0] == "quar"
    assert sim.final_of("CoserA/Fine/1.jpg") == ("lib", "CoserA/Fine/1.jpg")


def test_two_garbled_twins_decode_to_one_name(tmp_path):
    rows = {"CoserA/A/TwinA/1.jpg": {"hash": "same", "size": 10},
            "CoserA/A/TwinB/1.jpg": {"hash": "same", "size": 10}}
    setup = _decide_setup(tmp_path, rows)
    names = [{"path": "CoserA/A/TwinA", "kind": "dir", "component": "TwinA",
              "decoded": "Clean", "method": "cp437", "confidence": "high",
              "sibling_conflict": "same decoded name as flagged sibling 'TwinB'; "
                                  "contents 1 vs 1 files: 1 same decoded names, "
                                  "1 same size, 1 of 1 hashed media byte-identical"},
             {"path": "CoserA/A/TwinB", "kind": "dir", "component": "TwinB",
              "decoded": "Clean", "method": "cp437", "confidence": "high",
              "sibling_conflict": "same decoded name as flagged sibling 'TwinA'; "
                                  "contents 1 vs 1 files: 1 same decoded names, "
                                  "1 same size, 1 of 1 hashed media byte-identical"}]
    plan = _build(setup, names=names)
    sim = simulate(plan, setup[1])
    assert not sim.refused
    finals = {r: sim.final_of(r)[0] for r in rows}
    assert sorted(finals.values()) == ["lib", "quar"]   # one kept, one quarantined
    kept = [r for r, area in finals.items() if area == "lib"][0]
    assert sim.final_of(kept)[1] == "CoserA/A/Clean/1.jpg"


def test_a_renamed_empty_shell_is_not_rmdir_ed_under_its_new_name(tmp_path):
    rows = {UF + "/1.jpg": {"hash": "u1"}, UF + "/2.jpg": {"hash": "u2"},
            UF + "/3.jpg": {"hash": "u3"},
            "CoserA/Garbled/1.jpg": {"hash": "g1"}}
    clusters = {0: [UF + "/1.jpg", UF + "/2.jpg", UF + "/3.jpg",
                    "CoserA/Garbled/1.jpg"]}
    setup = _decide_setup(tmp_path, rows, clusters=clusters)
    names = [{"path": "CoserA/Garbled", "kind": "dir", "component": "Garbled",
              "decoded": "Fine", "method": "cp437", "confidence": "high",
              "sibling_conflict": ""}]
    plan = _build(setup, names=names)
    sim = simulate(plan, setup[1])
    assert not sim.refused
    rmdirs = [op.src for a in plan.actions for op in a.ops if op.op == "rmdir"]
    assert "CoserA/Fine" not in rmdirs           # never the post-rename path
    assert all("CoserA/Garbled" in r for r in rmdirs)


def test_real_capture_times_do_not_reorder_separate_series(tmp_path):
    # O1: capture times sort only *inside* a series; single-file blocks keep the
    # browse order, so the two user files are not swapped by their timestamps
    rows = {UF + "/late.jpg": {"hash": "l", "taken": "2024-03-03 10:00:00"},
            UF + "/mid.jpg": {"hash": "m", "taken": "2024-03-02 10:00:00"},
            UF + "/early.jpg": {"hash": "e", "taken": "2024-03-01 10:00:00"},
            DL + "/b.jpg": {"hash": "b", "taken": "2024-03-04 10:00:00"}}
    clusters = {0: [UF + "/late.jpg", UF + "/mid.jpg", UF + "/early.jpg", DL + "/b.jpg"]}
    setup = _decide_setup(tmp_path, rows, clusters=clusters)
    plan = _build(setup, order_fn=order_fn("ok"))
    sim = simulate(plan, setup[1])
    assert not sim.refused
    order = [sim.final_of(r)[1] for r in
             (DL + "/b.jpg", UF + "/early.jpg", UF + "/late.jpg", UF + "/mid.jpg")]
    assert order[0].endswith("001_b.jpg")           # blocks keep their browse order
    assert order[1].endswith("002_early.jpg")
    assert order[2].endswith("003_late.jpg")        # browse order, not capture time
    assert order[3].endswith("004_mid.jpg")


def test_review_gate_keeps_the_current_order_even_with_capture_times(tmp_path):
    rows = {UF + "/late.jpg": {"hash": "l", "taken": "2024-03-03 10:00:00"},
            UF + "/mid.jpg": {"hash": "m", "taken": "2024-03-02 10:00:00"},
            UF + "/early.jpg": {"hash": "e", "taken": "2024-03-01 10:00:00"},
            DL + "/b.jpg": {"hash": "b", "taken": "2024-03-04 10:00:00"}}
    clusters = {0: [UF + "/late.jpg", UF + "/mid.jpg", UF + "/early.jpg", DL + "/b.jpg"]}
    setup = _decide_setup(tmp_path, rows, clusters=clusters)
    plan = _build(setup, order_fn=order_fn("review"))
    # rel (catalog) order of the target is kept: early, late, mid, then brought b
    sim = simulate(plan, setup[1])
    assert not sim.refused
    order = [sim.final_of(r)[1] for r in
             (UF + "/early.jpg", UF + "/late.jpg", UF + "/mid.jpg", DL + "/b.jpg")]
    assert order == sorted(order)
    assert order[0].endswith("001_early.jpg") and order[-1].endswith("004_b.jpg")
