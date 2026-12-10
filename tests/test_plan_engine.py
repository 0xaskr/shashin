"""Plan engine: state simulation, conflict-free op ordering, invariant review.

Synthetic names and in-memory catalogs only; nothing here touches a real library.
pytest-free so the same file also runs under the plain Windows Python.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_plan_engine_lib import (LIB, QUAR, Sandbox, act, counts_meta, mkcat,  # noqa: E402
                                 mkdir, mv, plan_of, raisesthat, rn)

from shashin.config import Config  # noqa: E402
from shashin.photos.base import PhotoGroups  # noqa: E402
from shashin.plan.model import KINDS, Action, Op, Plan  # noqa: E402
from shashin.plan.ops import (CollisionError, order_moves, quarantine_op,  # noqa: E402
                              shared_sidecars, with_sidecar)
from shashin.plan.review import FAIL, NA, PASS, ReviewContext, review  # noqa: E402
from shashin.plan.simulate import State, simulate, valid_rel  # noqa: E402

UF = "CoserA/Char_Work/Outfit"            # user folder (synthetic names)
DF = "CoserA/Set [30P-100MB]"             # download folder
AI = "CoserA/AI"


# =========================================================================== simulate
def test_state_ntfs_case_semantics():
    cat = mkcat([f"{UF}/X.JPG", f"{UF}/y.jpg"])
    st = State.from_catalog(cat)
    assert st.file_entry(LIB, f"{UF}/x.jpg") is not None          # case-insensitive lookup
    ok, why = st.apply(rn(f"{UF}/X.JPG", f"{UF}/x.jpg"))
    assert ok, why
    assert st.file_entry(LIB, f"{UF}/x.jpg").rel == f"{UF}/x.jpg"  # case-only rename
    assert not [e for e in st.entries.values() if e.rel == f"{UF}/X.JPG"]
    # a case-only *directory* rename rewrites the spelling of the whole subtree
    ok, why = st.apply(rn(f"{UF}", f"{UF.lower()}"))
    assert ok, why
    assert st.file_entry(LIB, f"{UF.lower()}/x.jpg") is not None


def test_apply_validation_rules():
    cat = mkcat([f"{UF}/a.jpg", f"{UF}/b.jpg"])
    st = State.from_catalog(cat)
    assert st.apply(mv(f"{UF}/missing.jpg", f"{UF}/c.jpg")) == (False, "source missing")
    assert st.apply(mv(f"{UF}/a.jpg", f"{UF}/b.jpg")) == (
        False, "destination exists (file)")
    assert "rename must stay in one folder" in st.apply(
        rn(f"{UF}/a.jpg", f"{UF}/sub/a.jpg"))[1]
    # Op.validate_shape (core paths.check_rel) rejects these before the simulator
    # looks at the tree; the reason names the side and says the path is unsafe.
    assert "bad source path" in st.apply(mv("../escape.jpg", f"{UF}/c.jpg"))[1]
    assert "bad destination path" in st.apply(mv(f"{UF}/a.jpg", "../escape.jpg"))[1]
    bad = Op("move", f"{UF}/a.jpg", f"{UF}/c.jpg", src_area="x")
    assert st.apply(bad)[1].startswith("bad op shape")
    # implicit parents, and the source still exists afterwards
    ok, why = st.apply(mv(f"{UF}/a.jpg", f"{UF}/New/Deeper/a.jpg"))
    assert ok, why and st.is_dir(LIB, f"{UF}/New/Deeper")
    assert st.apply(mv(f"{UF}/b.jpg", f"{UF}/New/Deeper/b.jpg"))[0]
    # mkdir: new folder, existing folder ok, existing file refused
    assert st.apply(mkdir(f"{UF}/Created"))[0]
    assert st.is_dir(LIB, f"{UF}/Created")
    assert st.apply(mkdir(f"{UF}/Created"))[0]
    st.add_file(LIB, f"{UF}/asfile")
    assert st.apply(mkdir(f"{UF}/asfile")) == (False, "mkdir target exists as a file")


def test_directory_rename_moves_whole_subtree():
    cat = mkcat([f"{UF}/dir/a.jpg", f"{UF}/dir/deep/b.jpg", f"{UF}/other/c.jpg"])
    st = State.from_catalog(cat)
    ok, why = st.apply(rn(f"{UF}/dir", f"{UF}/renamed", role="dir"))
    assert ok, why
    assert st.file_entry(LIB, f"{UF}/renamed/a.jpg") is not None
    assert st.file_entry(LIB, f"{UF}/renamed/deep/b.jpg") is not None
    assert st.file_entry(LIB, f"{UF}/dir/a.jpg") is None
    assert st.is_dir(LIB, f"{UF}/renamed/deep")
    # a directory cannot be moved into its own subtree
    assert st.apply(rn(f"{UF}/renamed", f"{UF}/renamed/inside"))[0] is False


def test_simulate_batch_order_and_refusals():
    cat = mkcat([f"{UF}/a.jpg", f"{UF}/b.jpg"])
    plan = plan_of([
        act("bad", "order-fix", [rn(f"{UF}/missing.jpg", f"{UF}/x.jpg")]),
        act("good", "name-fix", [rn(f"{UF}/b.jpg", f"{UF}/0_b.jpg")]),
    ], sort=True)
    sim = simulate(plan, cat)
    assert sim.n_ops == 2 and sim.n_actions == 2
    assert len(sim.refused) == 1
    ref = sim.refused[0]
    assert tuple(ref)[:2] == ("bad", plan.actions[0].ops[0]) and ref.reason == "source missing"
    assert sim.final[f"{UF}/b.jpg"] == (LIB, f"{UF}/0_b.jpg")   # later ops still simulated
    # unsorted plan is reported
    unsorted = Plan([act("late", "name-fix", []), act("early", "dup-exact", [])])
    sim2 = simulate(unsorted, cat)
    assert sim2.batch_sorted is False and sim2.ok is False


def test_simulate_quarantine_final_map():
    cat = mkcat([f"{UF}/a.jpg", f"{UF}/a.xmp"])
    plan = plan_of([act("q", "dup-exact",
                        [quarantine_op(f"{UF}/a.jpg", keeper=f"{DF}/a.jpg"),
                         quarantine_op(f"{UF}/a.xmp", keeper=f"{DF}/a.jpg")])])
    sim = simulate(plan, cat)
    assert sim.ok
    assert sim.final[f"{UF}/a.jpg"] == (QUAR, f"{UF}/a.jpg")
    assert len(sim.final) == 2
    assert sim.summary()["files_in_quarantine"] == 2


def test_state_from_disk_is_read_only_snapshot():
    with Sandbox() as sb:
        sb.write(f"{UF}/a.jpg", b"aaa")
        sb.write(f"{UF}/dir/b.jpg", b"bb")
        os.makedirs(sb.path(f"{UF}/empty"), exist_ok=True)
        st = State.from_disk(sb.cfg, with_size=True)
        assert st.file_entry(LIB, f"{UF}/a.jpg").size == 3
        assert st.file_entry(LIB, f"{UF}/dir/b.jpg").size == 2
        assert st.is_dir(LIB, f"{UF}/empty")
        before = sb.files()
        st.apply(rn(f"{UF}/a.jpg", f"{UF}/z.jpg"))
        assert sb.files() == before          # simulation never writes
        assert not sb.exists(f"{UF}/z.jpg")


def test_catalog_key_collision_is_recorded():
    cat = mkcat([f"{UF}/x.jpg", f"{UF}/X.jpg"])   # impossible on NTFS, possible in a stale scan
    st = State.from_catalog(cat)
    assert st.collisions, "a catalog with two names on one NTFS key must be flagged"
    assert len(list(st.files(LIB))) == 1


# =========================================================================== ops
def _apply_all(state, ops):
    for op in ops:
        ok, why = state.apply(op)
        assert ok, f"{op}: {why}"


def test_order_moves_chain_up_and_down():
    cat = mkcat([f"{UF}/{i}.jpg" for i in (1, 2, 3, 4)])
    st = State.from_catalog(cat)          # shifts up into the free name 5.jpg
    ops = order_moves([(f"{UF}/1.jpg", f"{UF}/2.jpg"), (f"{UF}/2.jpg", f"{UF}/3.jpg"),
                       (f"{UF}/3.jpg", f"{UF}/5.jpg")], st)
    assert [(o.src, o.dst) for o in ops] == [(f"{UF}/3.jpg", f"{UF}/5.jpg"),
                                             (f"{UF}/2.jpg", f"{UF}/3.jpg"),
                                             (f"{UF}/1.jpg", f"{UF}/2.jpg")]
    assert all(not o.tmp for o in ops)
    _apply_all(st, ops)
    assert st.file_entry(LIB, f"{UF}/2.jpg").origin == f"{UF}/1.jpg"
    assert st.file_entry(LIB, f"{UF}/5.jpg").origin == f"{UF}/3.jpg"
    # down: 4 -> 3 -> 2 -> 0 (0.jpg is free)
    st = State.from_catalog(mkcat([f"{UF}/{i}.jpg" for i in (1, 2, 3, 4)]))
    ops = order_moves([(f"{UF}/4.jpg", f"{UF}/3.jpg"), (f"{UF}/3.jpg", f"{UF}/2.jpg"),
                       (f"{UF}/2.jpg", f"{UF}/0.jpg")], st)
    assert [(o.src, o.dst) for o in ops] == [(f"{UF}/2.jpg", f"{UF}/0.jpg"),
                                             (f"{UF}/3.jpg", f"{UF}/2.jpg"),
                                             (f"{UF}/4.jpg", f"{UF}/3.jpg")]
    _apply_all(st, ops)


def test_order_moves_two_cycle_uses_temporary_name():
    cat = mkcat([f"{UF}/1.jpg", f"{UF}/2.jpg"])
    st = State.from_catalog(cat)
    ops = order_moves([(f"{UF}/1.jpg", f"{UF}/2.jpg"), (f"{UF}/2.jpg", f"{UF}/1.jpg")], st)
    assert sum(o.tmp for o in ops) == 2
    assert [o.op for o in ops].count("rename") == 3
    _apply_all(st, ops)
    assert st.file_entry(LIB, f"{UF}/1.jpg").origin == f"{UF}/2.jpg"
    assert st.file_entry(LIB, f"{UF}/2.jpg").origin == f"{UF}/1.jpg"
    assert not [e for e in st.entries.values() if "shashin-tmp" in e.rel]


def test_order_moves_three_cycle():
    cat = mkcat([f"{UF}/1.jpg", f"{UF}/2.jpg", f"{UF}/3.jpg"])
    st = State.from_catalog(cat)
    ops = order_moves([(f"{UF}/1.jpg", f"{UF}/2.jpg"), (f"{UF}/2.jpg", f"{UF}/3.jpg"),
                       (f"{UF}/3.jpg", f"{UF}/1.jpg")], st)
    _apply_all(st, ops)
    assert st.file_entry(LIB, f"{UF}/2.jpg").origin == f"{UF}/1.jpg"
    assert st.file_entry(LIB, f"{UF}/3.jpg").origin == f"{UF}/2.jpg"
    assert st.file_entry(LIB, f"{UF}/1.jpg").origin == f"{UF}/3.jpg"
    assert not [e for e in st.entries.values() if "shashin-tmp" in e.rel]


def test_renumber_1_to_n_never_adds_a_suffix():
    # new names 2..6 collide with the old ones 2..5; only 6 is free
    rels = [f"{UF}/{i}.jpg" for i in range(1, 6)]
    st = State.from_catalog(mkcat(rels))
    moves = [(f"{UF}/{i}.jpg", f"{UF}/{i + 1}.jpg") for i in range(1, 6)]
    ops = order_moves(moves, st)
    assert len(ops) == 5
    assert not any("__" in o.dst or "(" in o.dst for o in ops)
    _apply_all(st, ops)
    assert sorted(e.rel for e in st.files(LIB)) == sorted(
        f"{UF}/{i}.jpg" for i in range(2, 7))
    # a true permutation cycle (2->1, 1->2, 3->1) still works and restores every name
    st2 = State.from_catalog(mkcat([f"{UF}/1.jpg", f"{UF}/2.jpg"]))
    ops2 = order_moves([(f"{UF}/1.jpg", f"{UF}/2.jpg"), (f"{UF}/2.jpg", f"{UF}/1.jpg")], st2)
    _apply_all(st2, ops2)
    assert sorted(e.rel for e in st2.files(LIB)) == [f"{UF}/1.jpg", f"{UF}/2.jpg"]


def test_order_moves_case_only_rename_needs_no_tmp():
    st = State.from_catalog(mkcat([f"{UF}/X.JPG"]))
    ops = order_moves([(f"{UF}/X.JPG", f"{UF}/x.jpg")], st)
    assert len(ops) == 1 and ops[0].op == "rename" and not ops[0].tmp
    assert st.apply(ops[0])[0]
    assert st.file_entry(LIB, f"{UF}/x.jpg").rel == f"{UF}/x.jpg"


def test_order_moves_refuses_a_real_collision():
    st = State.from_catalog(mkcat([f"{UF}/1.jpg", f"{UF}/2.jpg"]))
    exc = raisesthat(lambda: order_moves([(f"{UF}/1.jpg", f"{UF}/2.jpg")], st),
                     CollisionError, "for an occupied destination")
    assert "not being moved" in str(exc)
    raisesthat(lambda: order_moves([(f"{UF}/1.jpg", f"{UF}/a.jpg"),
                                    (f"{UF}/1.jpg", f"{UF}/b.jpg")], st),
               CollisionError, "for a duplicate source")
    raisesthat(lambda: order_moves([(f"{UF}/1.jpg", f"{UF}/c.jpg"),
                                    (f"{UF}/2.jpg", f"{UF}/c.jpg")], st),
               CollisionError, "for a duplicate target")


def test_with_sidecar_pairs_and_shared_is_reported():
    cat = mkcat([f"{UF}/x.jpg", f"{UF}/x.xmp", f"{UF}/y.jpg"])
    op = mv(f"{UF}/x.jpg", f"{UF}/New/001_x.jpg")
    paired = with_sidecar(cat, op)
    assert [o.op for o in paired] == ["move", "move"]
    assert paired[1].src == f"{UF}/x.xmp" and paired[1].dst == f"{UF}/New/001_x.xmp"
    assert paired[1].role == "sidecar"
    # a media rename that leaves the sidecar name alone needs no sidecar op
    assert len(with_sidecar(cat, rn(f"{UF}/x.jpg", f"{UF}/x.png"))) == 1
    # shared sidecar: two media of one stem -> reported, sidecar not moved
    shared_cat = mkcat([f"{UF}/z.jpg", f"{UF}/z.png", f"{UF}/z.xmp"])
    problems = []
    out = with_sidecar(shared_cat, mv(f"{UF}/z.jpg", f"{UF}/New/z.jpg"), problems)
    assert len(out) == 1 and problems and problems[0]["category"] == "shared-sidecar"
    assert shared_sidecars(shared_cat)[0]["sidecars"][0].endswith("z.xmp")


def test_quarantine_op_keeps_the_mirror_layout():
    op = quarantine_op(f"{UF}/a.jpg", keeper=f"{DF}/a.jpg")
    assert (op.op, op.src_area, op.dst_area) == ("move", LIB, QUAR)
    assert op.src == op.dst == f"{UF}/a.jpg"
    assert op.keeper == f"{DF}/a.jpg" and op.role == "media"
    assert quarantine_op(f"{UF}/a.xmp").role == "sidecar"
    raisesthat(lambda: quarantine_op("../a.jpg"), CollisionError, "for a traversing path")


def test_valid_rel_rejects_escapes():
    assert valid_rel("a/b.jpg") and valid_rel("写真/a.jpg")
    for bad in ("", "../a.jpg", "a/../../b", "C:/x", "a\\b", "a/b:stream", "/abs.jpg"):
        assert not valid_rel(bad), bad


# =========================================================================== review
def _good_case():
    cfg = Config()
    cfg.exclude = [AI]
    rels = [f"{UF}/1.jpg", f"{UF}/1.xmp", f"{UF}/2.jpg",
            f"{DF}/a1.jpg", f"{DF}/a2.jpg", f"{AI}/x.jpg"]
    cat = mkcat(rels)
    pg = PhotoGroups()
    for gid, members, keeper in (("g1", [f"{UF}/1.jpg", f"{DF}/a1.jpg"], f"{UF}/1.jpg"),
                                 ("g2", [f"{UF}/2.jpg", f"{DF}/a2.jpg"], f"{UF}/2.jpg")):
        for i, r in enumerate(members):
            pg.group_of[r] = gid
            pg.rank[r] = i
        pg.keeper[gid] = keeper
    plan = plan_of([
        act("dup-1", "dup-exact", [mv(f"{DF}/a1.jpg", f"{DF}/a1.jpg", dst_area=QUAR,
                                      keeper=f"{UF}/001_1.jpg"),
                                   mv(f"{DF}/a2.jpg", f"{DF}/a2.jpg", dst_area=QUAR,
                                      keeper=f"{UF}/002_2.jpg")],
            "lower versions of g1 and g2 are redundant", folder=DF),
        act("ren-1", "order-fix",
            [rn(f"{UF}/1.jpg", f"{UF}/001_1.jpg"),
             rn(f"{UF}/1.xmp", f"{UF}/001_1.xmp", role="sidecar"),
             rn(f"{UF}/2.jpg", f"{UF}/002_2.jpg")],
            "renumber the target folder", folder=UF),
    ], sort=True)
    plan.meta = counts_meta(plan)
    units = [{"folder": DF, "mode": "absorb"}]
    order = {UF: "renumber"}
    ctx = ReviewContext.from_cfg(cfg, plan, catalog=cat, groups=pg, units=units, order=order)
    return cfg, cat, plan, pg, ctx


def _status(report, cid):
    c = report.check(cid)
    assert c is not None, f"no check {cid}"
    return c.status


def test_review_passes_a_good_plan():
    cfg, cat, plan, pg, ctx = _good_case()
    report = review(ctx)
    assert report.ok, report.to_text()
    for cid in ("1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11"):
        assert _status(report, cid) == PASS, (cid, report.check(cid))
    assert report.simulated and report.summary()["failed"] == 0


def test_review_reports_na_when_inputs_are_absent():
    report = review(ReviewContext(plan=plan_of([])))
    assert report.ok
    for cid in ("1", "2", "3", "4", "5", "7", "8", "9", "10", "11"):
        assert _status(report, cid) == NA, (cid, report.check(cid))
    # an empty plan has no quarantine op, so invariant 6 holds trivially
    assert _status(report, "6") == PASS
    # cfg given (exclude/tier exist) but no catalog: still n/a for simulation checks
    cfg = Config()
    report2 = review(ReviewContext.from_cfg(cfg, plan_of([])))
    assert _status(report2, "2") == NA and _status(report2, "7") == NA
    # a quarantine op with a keeper but no simulation: the identity sub-check is n/a
    plan_q = plan_of([act("q", "dup-exact",
                          [mv("A/a.jpg", "A/a.jpg", dst_area=QUAR, keeper="A/b.jpg")],
                          "duplicate")])
    assert _status(review(ReviewContext(plan=plan_q)), "6") == NA


def test_review_catches_broken_ops():
    cat = mkcat([f"{UF}/1.jpg"])
    plan = plan_of([act("bad", "order-fix", [rn(f"{UF}/missing.jpg", f"{UF}/0.jpg")])])
    report = review(ReviewContext(catalog=cat, plan=plan))
    assert _status(report, "1") == FAIL
    assert any("source missing" in ex for ex in report.check("1").examples)
    # unsorted plan, even without a catalog
    unsorted = Plan([act("late", "name-fix", []), act("early", "dup-exact", [])])
    rep2 = review(ReviewContext(plan=unsorted))
    assert _status(rep2, "1") == FAIL and "batch" in rep2.check("1").examples[0].lower()


def test_review_catches_conservation_break():
    cat = mkcat([f"{UF}/x.jpg", f"{UF}/X.jpg"])            # two files on one NTFS key
    report = review(ReviewContext(catalog=cat, plan=plan_of([])))
    assert _status(report, "2") == FAIL
    assert report.check("2").counts["missing"] == 1


def test_review_catches_touched_excluded_folder():
    cat = mkcat([f"{UF}/1.jpg", f"{AI}/x.jpg"])
    cfg = Config()
    cfg.exclude = [AI]
    plan = plan_of([act("bad", "name-fix", [rn(f"{AI}/x.jpg", f"{AI}/y.jpg")])])
    report = review(ReviewContext.from_cfg(cfg, plan, catalog=cat))
    assert _status(report, "3") == FAIL
    assert any(AI in ex for ex in report.check("3").examples)


def test_review_catches_orphaned_sidecar():
    cat = mkcat([f"{UF}/1.jpg", f"{UF}/1.xmp"])
    plan = plan_of([act("mv", "set-merge", [mv(f"{UF}/1.jpg", f"{UF}/New/1.jpg")])])
    report = review(ReviewContext(catalog=cat, plan=plan))
    assert _status(report, "1") == PASS
    assert _status(report, "4") == FAIL


def test_review_catches_photograph_problems():
    cat = mkcat([f"{UF}/1.jpg", f"{DF}/a1.jpg"])
    pg = PhotoGroups()
    pg.group_of = {f"{UF}/1.jpg": "g1", f"{DF}/a1.jpg": "g1"}
    pg.keeper = {"g1": f"{UF}/1.jpg"}
    # the best version leaves the library -> fail
    plan = plan_of([act("q", "version-merge",
                        [mv(f"{UF}/1.jpg", f"{UF}/1.jpg", dst_area=QUAR,
                            keeper=f"{DF}/a1.jpg")],
                        "quarantine the worse copy")])
    report = review(ReviewContext(catalog=cat, plan=plan, groups=pg))
    assert _status(report, "5") == FAIL
    assert report.check("5").counts["lost_keepers"] == 1
    # two versions of one photograph in one folder -> fail
    cat2 = mkcat([f"{UF}/1.jpg", f"{DF}/a1.jpg"])
    plan2 = plan_of([act("m", "set-merge", [mv(f"{DF}/a1.jpg", f"{UF}/a1.jpg")],
                         "merge the set")])
    report2 = review(ReviewContext(catalog=cat2, plan=plan2, groups=pg))
    assert _status(report2, "5") == FAIL
    assert report2.check("5").counts["folders_with_two_versions"] >= 1


def test_review_catches_unexplained_quarantine():
    cat = mkcat([f"{DF}/a1.jpg"])
    plan = plan_of([act("bad", "relocate",
                        [mv(f"{DF}/a1.jpg", f"{DF}/a1.jpg", dst_area=QUAR)],
                        reason="")])
    report = review(ReviewContext(catalog=cat, plan=plan))
    assert _status(report, "6") == FAIL
    assert report.check("6").counts["quarantine_ops"] == 1
    # a keeper that is not in the library
    cat2 = mkcat([f"{DF}/a1.jpg", f"{DF}/a2.jpg"])
    plan2 = plan_of([act("q", "dup-exact",
                         [mv(f"{DF}/a1.jpg", f"{DF}/a1.jpg", dst_area=QUAR,
                             keeper=f"{DF}/a2.jpg"),
                          mv(f"{DF}/a2.jpg", f"{DF}/a2.jpg", dst_area=QUAR,
                             keeper=f"{DF}/a1.jpg")],
                         "both copies")])
    report2 = review(ReviewContext(catalog=cat2, plan=plan2))
    assert _status(report2, "6") == FAIL


def test_review_accepts_a_name_fix_quarantine():
    # a garbled name that decodes onto a byte-identical sibling cannot be renamed
    # (that would collide), so a name-fix action quarantines it and keeps the sibling
    cat = mkcat([f"{DF}/garbled.jpg", f"{DF}/clean.jpg"])
    plan = plan_of([act("nf", "name-fix",
                        [mv(f"{DF}/garbled.jpg", f"{DF}/garbled.jpg", dst_area=QUAR,
                            keeper=f"{DF}/clean.jpg")],
                        "garbled name decodes onto a byte-identical sibling")])
    report = review(ReviewContext(catalog=cat, plan=plan))
    assert _status(report, "1") == PASS
    assert _status(report, "6") == PASS, report.check("6")
    assert report.check("6").counts["self_keeper_checked"] == 1


def test_review_version_replacement_keeper_is_a_different_file():
    # the worse copy at T/1.jpg is quarantined, then the better T/2.jpg takes the name
    # T/1.jpg. The keeper path equals the quarantined path but it is a different file.
    cat = mkcat([f"{UF}/1.jpg", f"{UF}/2.jpg"])
    plan = plan_of([act("vm", "version-merge",
                        [mv(f"{UF}/1.jpg", f"{UF}/1.jpg", dst_area=QUAR,
                            keeper=f"{UF}/1.jpg"),
                         mv(f"{UF}/2.jpg", f"{UF}/1.jpg")],
                        "the better version replaces the worse one")])
    report = review(ReviewContext(catalog=cat, plan=plan))
    assert _status(report, "1") == PASS
    assert _status(report, "6") == PASS, report.check("6")


def test_review_catches_a_real_identity_self_keeper():
    # the quarantined file itself comes back into the library and is the recorded
    # keeper: the same original file would be both quarantined and kept
    cat = mkcat([f"{UF}/1.jpg"])
    plan = plan_of([
        act("q", "dup-exact", [mv(f"{UF}/1.jpg", f"{UF}/1.jpg", dst_area=QUAR,
                                  keeper=f"{UF}/1.jpg")], "a duplicate copy"),
        act("back", "set-merge", [mv(f"{UF}/1.jpg", f"{UF}/1.jpg", src_area=QUAR,
                                      dst_area=LIB)], "wrongly brought back"),
    ])
    report = review(ReviewContext(catalog=cat, plan=plan))
    assert _status(report, "6") == FAIL
    assert any("own recorded keeper" in ex for ex in report.check("6").examples)


def test_review_catches_wrong_direction():
    cat = mkcat([f"{UF}/1.jpg"])
    cfg = Config()
    plan = plan_of([act("m", "set-merge", [mv(f"{UF}/1.jpg", f"{DF}/1.jpg")],
                        "merge into the download folder")])
    report = review(ReviewContext.from_cfg(cfg, plan, catalog=cat))
    assert _status(report, "1") == PASS
    assert _status(report, "7") == FAIL
    assert "user folder" in report.check("7").examples[0]


def test_review_catches_leftovers_in_absorbed_units():
    cat = mkcat([f"{DF}/a1.jpg"])
    plan = plan_of([])
    report = review(ReviewContext(catalog=cat, plan=plan,
                                  units=[{"folder": DF, "mode": "absorb"}]))
    assert _status(report, "8") == FAIL
    assert report.check("8").counts["leftovers"] == 1


def test_review_catches_broken_order():
    cat = mkcat([f"{UF}/1.jpg", f"{UF}/2.jpg"])
    plan = plan_of([act("ren", "order-fix",
                        [rn(f"{UF}/1.jpg", f"{UF}/001_1.jpg"),
                         rn(f"{UF}/2.jpg", f"{UF}/003_2.jpg")], "renumber")])
    report = review(ReviewContext(catalog=cat, plan=plan, order={UF: "renumber"}))
    assert _status(report, "9") == FAIL
    assert "1..2" in report.check("9").examples[0] or "1..n" in report.check("9").examples[0]
    # "keep" but the plan reverses the browse order
    cat2 = mkcat([f"{UF}/1.jpg", f"{UF}/2.jpg"])
    plan2 = plan_of([act("ren", "order-fix",
                         [rn(f"{UF}/1.jpg", f"{UF}/9_1.jpg"),
                          rn(f"{UF}/2.jpg", f"{UF}/0_2.jpg")], "order")])
    report2 = review(ReviewContext(catalog=cat2, plan=plan2, order={UF: "keep"}))
    assert _status(report2, "9") == FAIL
    # good renumbering passes
    plan3 = plan_of([act("ren", "order-fix",
                         [rn(f"{UF}/1.jpg", f"{UF}/001_1.jpg"),
                          rn(f"{UF}/2.jpg", f"{UF}/002_2.jpg")], "renumber")])
    report3 = review(ReviewContext(catalog=cat2, plan=plan3, order={UF: "renumber"}))
    assert _status(report3, "9") == PASS


def test_review_catches_naming_problems():
    cat = mkcat([f"{UF}/1.jpg"])
    # an added collision suffix
    plan = plan_of([act("x", "order-fix", [rn(f"{UF}/1.jpg", f"{UF}/1__dup.jpg")])])
    assert _status(review(ReviewContext(catalog=cat, plan=plan)), "10") == FAIL
    # a temporary name that was never restored
    plan2 = plan_of([act("x", "order-fix", [rn(f"{UF}/1.jpg", f"{UF}/1.shashin-tmp1.jpg")])])
    assert _status(review(ReviewContext(catalog=cat, plan=plan2)), "10") == FAIL
    # a new folder with a non-ASCII name
    plan3 = plan_of([act("x", "set-new", [mkdir(f"CoserA/新 Set")], "create a set folder")])
    rep3 = review(ReviewContext(catalog=cat, plan=plan3))
    assert _status(rep3, "10") == FAIL
    assert any("ASCII" in ex for ex in rep3.check("10").examples)
    # a path over the limit (needs configured roots to measure the absolute length)
    cfg = Config(library="/synthetic/lib", quarantine="/synthetic/quar")
    rep4 = review(ReviewContext(catalog=cat, plan=plan_of([]), cfg=cfg, max_path=5))
    assert _status(rep4, "10") == FAIL


def test_review_catches_wrong_summary_numbers():
    cat = mkcat([f"{UF}/1.jpg"])
    plan = plan_of([act("x", "order-fix", [rn(f"{UF}/1.jpg", f"{UF}/0_1.jpg")])])
    plan.meta = {"actions_by_kind": {"not-what-the-plan-has": 3}}
    report = review(ReviewContext(catalog=cat, plan=plan))
    assert _status(report, "11") == FAIL
    plan.meta = counts_meta(plan)
    report2 = review(ReviewContext(catalog=cat, plan=plan))
    assert _status(report2, "11") == PASS


def test_report_writers():
    cfg, cat, plan, pg, ctx = _good_case()
    report = review(ctx)
    text = report.to_text()
    assert "1.ops" in text and "11.numbers" in text
    js = report.to_json()
    assert js["ok"] is True and len(js["checks"]) == 11
    with Sandbox() as sb:
        txt, jp = report.save(sb.work)
        assert os.path.isfile(txt) and os.path.isfile(jp)
        with open(jp, encoding="utf-8") as f:
            assert json.load(f)["checks"][0]["id"] == "1.ops"
