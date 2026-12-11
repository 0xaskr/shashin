"""Round-2 review fixes: sidecars, report identity, rmdir, why, confirm, videos."""
import json
import os

from test_builder_lib import (DL, UF, decide, make_cat, make_cfg, make_clusters,
                              make_groups, make_tiers, order_fn, review_ctx)

from shashin.plan import builder as B
from shashin.plan import model as M
from shashin.plan.builder import build, empty_folder_rmdirs
from shashin.plan.report import write_report_data
from shashin.plan.review import review
from shashin.plan.simulate import simulate


def _setup(tmp_path, rows, groups=None, clusters=None, label=None):
    cfg = make_cfg(tmp_path)
    cat = make_cat(cfg, rows)
    tiers = make_tiers(cfg, cat)
    pg = make_groups(groups or {})
    dec = decide(cat, tiers, pg, clusters or {}, label=label)
    return cfg, cat, tiers, pg, dec, make_clusters(clusters or {}, cat)


def _build(setup, **kwargs):
    cfg, cat, tiers, pg, dec, cl = setup
    return build(cfg, cat, tiers, dec, pg, clustering=cl, **kwargs)


# ---------------------------------------------------------------- 1 sidecars
def test_a_shared_sidecar_follows_the_first_media_file(tmp_path):
    rows = {UF + "/a.jpg": {"hash": "a1"}, UF + "/a.png": {"hash": "a2"},
            UF + "/a.xmp": {"kind": "sidecar", "size": 5},
            UF + "/b.jpg": {"hash": "b1"}}
    clusters = {0: [UF + "/a.jpg", UF + "/a.png", UF + "/b.jpg"]}
    setup = _setup(tmp_path, rows, clusters=clusters)
    plan = _build(setup, order_fn=order_fn("ok"))
    sim = simulate(plan, setup[1])
    assert not sim.refused
    moves = [op for a in plan.actions for op in a.ops if op.src == UF + "/a.xmp"]
    assert len(moves) == 1
    report = review(review_ctx(setup[0], plan, setup[1], setup[3], setup[2]))
    assert report.check("4.sidecars").status == "pass", report.to_text()


def test_a_replacement_sidecar_follows_its_media_to_the_new_stem(tmp_path):
    rows = {UF + "/target.jpg": {"hash": "owner"},
            UF + "/2.jpg": {"hash": "u2"}, UF + "/3.jpg": {"hash": "u3"},
            DL + "/incoming.jpg": {"hash": "better"},
            DL + "/incoming.xmp": {"kind": "sidecar", "size": 7}}
    groups = {"g": [DL + "/incoming.jpg", UF + "/target.jpg"]}
    clusters = {0: [UF + "/target.jpg", UF + "/2.jpg", UF + "/3.jpg",
                    DL + "/incoming.jpg"]}
    setup = _setup(tmp_path, rows, groups=groups, clusters=clusters)
    plan = _build(setup, order_fn=order_fn("ok"))
    sim = simulate(plan, setup[1])
    assert not sim.refused
    media = sim.final_of(DL + "/incoming.jpg")
    sc = sim.final_of(DL + "/incoming.xmp")
    assert media[0] == "lib" and sc[0] == "lib"
    assert os.path.splitext(os.path.basename(media[1]))[0] == \
        os.path.splitext(os.path.basename(sc[1]))[0]


# ------------------------------------------------------------ 2 report (M14)
def test_report_shows_the_identity_final_place_of_a_replacement(tmp_path):
    rows = {UF + "/x.jpg": {"hash": "owner"}, UF + "/2.jpg": {"hash": "u2"},
            UF + "/3.jpg": {"hash": "u3"},
            DL + "/better.jpg": {"hash": "better"}}
    groups = {"g": [DL + "/better.jpg", UF + "/x.jpg"]}
    clusters = {0: [UF + "/x.jpg", UF + "/2.jpg", UF + "/3.jpg", DL + "/better.jpg"]}
    setup = _setup(tmp_path, rows, groups=groups, clusters=clusters)
    plan = _build(setup, order_fn=order_fn("ok"))
    sim = simulate(plan, setup[1])
    report = review(review_ctx(setup[0], plan, setup[1], setup[3], setup[2]))
    out = str(tmp_path / "plan")
    data = write_report_data(plan, sim, report, out)
    with open(data["examples"], encoding="utf-8") as fh:
        examples = json.load(fh)
    better_after = [op["after"] for ex in examples["per_kind"].get("version-merge", [])
                    for op in ex["ops"] if op["before"] == f"lib:{DL}/better.jpg"]
    assert better_after
    assert better_after[0] == f"lib:{sim.final_of(DL + '/better.jpg')[1]}"
    assert not better_after[0].startswith("quar:")


# ------------------------------------------------------------------ 5 rmdir
def test_empty_folder_rmdirs_are_deepest_first_and_bounded(tmp_path):
    ops = empty_folder_rmdirs(
        empty_folders=["A/B/C", "A/B", "A", "Other/leaf"],
        emptying_units=["A/B/C"], created=[], dir_op_sources=[],
        is_excluded=lambda rel: rel == "A")
    assert [op.op for op in ops] == ["rmdir", "rmdir"]
    assert [op.src for op in ops] == ["A/B/C", "A/B"]
    assert all(op.role == "dir" and op.src == op.dst for op in ops)
    # a folder the plan created, or the source of a directory op, is never removed
    ops2 = empty_folder_rmdirs(empty_folders=["A/B/C", "A/B"], emptying_units=["A/B/C"],
                               created=["A/B"], dir_op_sources=[])
    assert [op.src for op in ops2] == ["A/B/C"]
    ops3 = empty_folder_rmdirs(empty_folders=["A/B"], emptying_units=["A/B"],
                               dir_op_sources=["A/B"])
    assert ops3 == []
    # nothing outside the emptying unit is touched
    assert all(op.src.startswith("A/B") for op in ops2)
    # an empty sub-folder of a candidate goes too, even when no unit names it
    ops4 = empty_folder_rmdirs(empty_folders=["P/VID", "P"], emptying_units=["P/1"],
                               created=[], dir_op_sources=[])
    assert [op.src for op in ops4] == ["P/VID", "P"]
    # a directory-op destination is only created by a later batch: never rmdir it
    ops5 = empty_folder_rmdirs(empty_folders=["Q"], emptying_units=["Q"],
                               dir_op_sources=[], dir_op_dests=["Q"])
    assert ops5 == []


# ---------------------------------------------------------------- 6 why
def test_every_quarantine_op_has_a_why(tmp_path):
    rows = {UF + "/1.jpg": {"hash": "x"}, UF + "/2.jpg": {"hash": "y"},
            DL + "/a1.jpg": {"hash": "x"}, DL + "/a2.jpg": {"hash": "z"},
            DL + "/ewm_1.jpg": {"hash": "ad"}, DL + "/note.txt": {"kind": "other"}}
    groups = {"g1": [UF + "/1.jpg", DL + "/a1.jpg"],
              "g2": [UF + "/2.jpg", DL + "/a2.jpg"]}
    clusters = {0: [UF + "/1.jpg", UF + "/2.jpg", DL + "/a1.jpg", DL + "/a2.jpg"]}
    setup = _setup(tmp_path, rows, groups=groups, clusters=clusters)
    plan = _build(setup, audit={"adverts": [DL + "/ewm_1.jpg"]},
                  order_fn=order_fn("ok"))
    quar = [op for _a, op in plan.ops() if op.dst_area == M.QUAR]
    assert quar
    for op in quar:
        assert op.why in M.WHY, (op.src, op.why)


# -------------------------------------------------------------- 7 confirm
def test_an_uncertain_version_rank_makes_the_action_confirm(tmp_path):
    rows = {UF + "/1.jpg": {"hash": "u1"}, UF + "/2.jpg": {"hash": "u2"},
            UF + "/3.jpg": {"hash": "u3"}, DL + "/a2.jpg": {"hash": "d2"}}
    groups = {"g2": [UF + "/2.jpg", DL + "/a2.jpg"]}
    clusters = {0: [UF + "/1.jpg", UF + "/2.jpg", UF + "/3.jpg", DL + "/a2.jpg"]}
    setup = _setup(tmp_path, rows, groups=groups, clusters=clusters)
    pg = setup[3]
    pg.confirm = {DL + "/a2.jpg": True}          # sets arrive later; read with default
    plan = _build(setup, order_fn=order_fn("ok"))
    actions = [a for a in plan.actions if a.kind == "version-merge"]
    assert actions and actions[0].severity == "confirm"
    assert "uncertain-version-rank" in [r.category for r in plan.review]


def test_a_confident_rank_keeps_version_merge_auto(tmp_path):
    rows = {UF + "/1.jpg": {"hash": "u1"}, UF + "/2.jpg": {"hash": "u2"},
            UF + "/3.jpg": {"hash": "u3"}, DL + "/a2.jpg": {"hash": "d2"}}
    groups = {"g2": [UF + "/2.jpg", DL + "/a2.jpg"]}
    clusters = {0: [UF + "/1.jpg", UF + "/2.jpg", UF + "/3.jpg", DL + "/a2.jpg"]}
    setup = _setup(tmp_path, rows, groups=groups, clusters=clusters)
    plan = _build(setup, order_fn=order_fn("ok"))
    actions = [a for a in plan.actions if a.kind == "version-merge"]
    assert actions and actions[0].severity == "auto"


# --------------------------------------------------------------- 8 videos
def _video_rows():
    rows = {UF + "/1.jpg": {"hash": "u1"}, UF + "/2.jpg": {"hash": "u2"},
            UF + "/3.jpg": {"hash": "u3"}}
    rows.update({f"{DL}/d{i}.jpg": {"hash": f"d{i}"} for i in range(1, 10)})
    # target videos: same size / same duration / clearly different
    rows[UF + "/va.mp4"] = {"kind": "video", "size": 100, "duration": 10.0}
    rows[UF + "/vb.mp4"] = {"kind": "video", "size": 250, "duration": 20.0}
    rows[UF + "/vc.mp4"] = {"kind": "video", "size": 999, "duration": 99.0}
    rows[DL + "/va.mp4"] = {"kind": "video", "size": 100, "duration": 10.0}
    rows[DL + "/vb.mp4"] = {"kind": "video", "size": 200, "duration": 20.4}
    rows[DL + "/vc.mp4"] = {"kind": "video", "size": 300, "duration": 30.0}
    clusters = {0: [UF + "/1.jpg", UF + "/2.jpg", UF + "/3.jpg"]
                + [f"{DL}/d{i}.jpg" for i in range(1, 10)]}
    return rows, clusters


def test_video_name_collisions_outside_dups_are_renamed_never_twinned(tmp_path):
    rows, clusters = _video_rows()
    setup = _setup(tmp_path, rows, clusters=clusters)
    plan = _build(setup, order_fn=order_fn("ok"))
    # V2: same size / same duration is not enough; only dups.csv membership twins
    assert plan.meta["video_name_twins"] == []
    sim = simulate(plan, setup[1])
    assert not sim.refused
    for name in ("va.mp4", "vb.mp4", "vc.mp4"):
        place = sim.final_of(DL + "/" + name)
        assert place[0] == "lib"
        assert place[1] != UF + "/" + name
        assert os.path.basename(place[1]).endswith("_" + name)
    assert "video-name-collision" in [r.category for r in plan.review]


def test_video_twin_is_decided_by_dups_csv_membership_only(tmp_path):
    from test_builder_lib import decide
    from shashin import paths as P
    from shashin.plan.builder import _Builder
    rows = {UF + "/va.mp4": {"kind": "video", "size": 100, "duration": 10.0},
            DL + "/va.mp4": {"kind": "video", "size": 100, "duration": 10.0},
            DL + "/va_copy.mp4": {"kind": "video", "size": 100, "duration": 10.0}}
    cfg = make_cfg(tmp_path)
    cat = make_cat(cfg, rows)
    tiers = make_tiers(cfg, cat)
    pg = make_groups({})
    b = _Builder(cfg, cat, tiers, decide(cat, tiers, pg, {}), pg,
                 order_fn=order_fn("ok"))
    b._prepare()
    b.planned_videos["lib:" + P.key(UF + "/va.mp4")] = DL + "/va_copy.mp4"
    # no dups.csv membership: the same size/duration pair is *not* a twin
    dst = b._video_dst(DL + "/va.mp4", UF, "set-merge")
    assert dst != "" and os.path.basename(dst).endswith("_va.mp4")
    assert b.video_twins == []
    # membership in the union-find groups makes it a twin
    b2 = _Builder(cfg, cat, tiers, decide(cat, tiers, pg, {}), pg,
                  order_fn=order_fn("ok"))
    b2._prepare()
    b2.planned_videos["lib:" + P.key(UF + "/va.mp4")] = DL + "/va_copy.mp4"
    b2.video_groups = {DL + "/va.mp4": "root",
                       DL + "/va_copy.mp4": "root"}
    assert b2._video_dst(DL + "/va.mp4", UF, "set-merge") == ""
    assert [t["cause"] for t in b2.video_twins] == ["dups-csv"]


def test_duplicate_member_names_are_each_planned_once(tmp_path):
    rows = {UF + "/1.jpg": {"hash": "u1"}, UF + "/2.jpg": {"hash": "u2"},
            UF + "/3.jpg": {"hash": "u3"}, DL + "/1.jpg": {"hash": "d1"}}
    clusters = {0: [UF + "/1.jpg", UF + "/2.jpg", UF + "/3.jpg", DL + "/1.jpg"]}
    setup = _setup(tmp_path, rows, clusters=clusters)
    plan = _build(setup, order_fn=order_fn("ok"))
    sim = simulate(plan, setup[1])
    assert not sim.refused
    finals = [sim.final_of(rel)[1] for rel in
              (UF + "/1.jpg", UF + "/2.jpg", UF + "/3.jpg", DL + "/1.jpg")]
    assert len(set(finals)) == 4
    report = review(review_ctx(setup[0], plan, setup[1], setup[3], setup[2]))
    assert report.check("9.order").status == "pass", report.to_text()


def test_a_parent_rmdir_waits_for_a_dir_op_child(tmp_path):
    # a child that is renamed/moved in a later batch still exists at cleanup time
    ops = empty_folder_rmdirs(empty_folders=["A/B", "A"], emptying_units=["A/B"],
                              dir_op_sources=["A/B"])
    assert ops == []
    ops = empty_folder_rmdirs(empty_folders=["A/B", "A"], emptying_units=["A/B"],
                              created=["A/B"])
    assert ops == []


def test_video_name_twins_are_written_to_a_csv(tmp_path):
    rows, clusters = _video_rows()
    setup = _setup(tmp_path, rows, clusters=clusters)
    plan = _build(setup, order_fn=order_fn("ok"))
    plan.meta["video_name_twins"] = [{
        "source": DL + "/va.mp4", "target_folder": UF,
        "occupant": UF + "/va.mp4", "cause": "dups-csv",
        "source_size": 100, "occupant_size": 100,
        "source_duration": 10.0, "occupant_duration": 10.0}]
    sim = simulate(plan, setup[1])
    report = review(review_ctx(setup[0], plan, setup[1], setup[3], setup[2]))
    from shashin.plan.report import write_report_data
    out = str(tmp_path / "plan")
    plan.save(out)
    report.save(out)
    write_report_data(plan, sim, report, out)
    from shashin.commands import plan as plan_cmd
    paths = plan_cmd._write_tables(plan, out)
    twins_path = [p for p in paths if p.endswith("video_name_twins.csv")]
    assert twins_path and os.path.isfile(twins_path[0])
    with open(twins_path[0], encoding="utf-8") as fh:
        header = fh.readline().strip()
        row = fh.readline().strip()
    assert header.startswith("source,target_folder,occupant,cause,")
    assert "dups-csv" in row
