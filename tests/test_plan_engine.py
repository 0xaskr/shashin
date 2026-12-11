"""Plan engine: state simulation, conflict-free op ordering, invariant review.

Synthetic names and in-memory catalogs only; nothing here touches a real library.
pytest-free so the same file also runs under the plain Windows Python.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_plan_engine_lib import (AI, LIB, QUAR, Sandbox, act, counts_meta,  # noqa: E402
                                 mkcat, mkdir, mv, plan_of, raisesthat, rmdir, rn)

from shashin.config import Config  # noqa: E402
from shashin.photos.base import PhotoGroups  # noqa: E402
from shashin.plan.model import KINDS, Action, Op, Plan  # noqa: E402
from shashin.plan.ops import (CollisionError, order_moves, quarantine_op,  # noqa: E402
                              shared_sidecars, with_sidecar)
from shashin.plan.review import (FAIL, NA, PASS, ReviewContext, plan_hash,  # noqa: E402
                                 review)
from shashin.plan.simulate import State, simulate, valid_rel  # noqa: E402

UF = "CoserA/Char_Work/Outfit"            # user folder (synthetic names)
DF = "CoserA/Set [30P-100MB]"             # download folder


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
    assert "reserved device name" in st.apply(rn(f"{UF}/a.jpg", f"{UF}/aux.jpg"))[1]
    bad = Op("move", f"{UF}/a.jpg", f"{UF}/c.jpg", src_area="x")
    assert st.apply(bad)[1].startswith("bad op shape")
    # implicit parents, and the source still exists afterwards
    ok, why = st.apply(mv(f"{UF}/a.jpg", f"{UF}/New/Deeper/a.jpg"))
    assert ok and st.is_dir(LIB, f"{UF}/New/Deeper")
    assert st.apply(mv(f"{UF}/b.jpg", f"{UF}/New/Deeper/b.jpg"))[0]
    # mkdir: new folder, existing folder ok, existing file refused
    assert st.apply(mkdir(f"{UF}/Created"))[0]
    assert st.is_dir(LIB, f"{UF}/Created")
    assert st.apply(mkdir(f"{UF}/Created"))[0]
    st.add_file(LIB, f"{UF}/asfile")
    assert st.apply(mkdir(f"{UF}/asfile")) == (False, "mkdir target exists as a file")


def test_rmdir_op():
    cat = mkcat([f"{UF}/dir/a.jpg", f"{UF}/other/b.jpg"])
    st = State.from_catalog(cat)
    # a non-empty folder is refused (os.rmdir would fail the same way)
    ok, why = st.apply(rmdir(f"{UF}/dir"), kind="cleanup")
    assert not ok and "non-empty" in why
    assert st.apply(mv(f"{UF}/dir/a.jpg", f"{UF}/other/a.jpg"))[0]
    ok, why = st.apply(rmdir(f"{UF}/dir"), kind="cleanup")
    assert ok, why
    assert not st.is_dir(LIB, f"{UF}/dir")
    # rmdir is a cleanup-only op and cannot hit the area root
    st2 = State.from_catalog(mkcat([f"{UF}/x.jpg"]))
    st2.add_dir(LIB, "A/B")
    assert st2.apply(rmdir("A/B"), kind="set-merge")[0] is False
    assert "rmdir is only allowed" in st2.apply(rmdir("A/B"), kind="set-merge")[1]
    assert st2.apply(rmdir("A/B"), kind="cleanup")[0]
    assert st2.apply(rmdir("missing"), kind="cleanup") == (False, "rmdir target missing")


def test_directory_rename_moves_whole_subtree():
    cat = mkcat([f"{UF}/dir/a.jpg", f"{UF}/dir/deep/b.jpg", f"{UF}/other/c.jpg"])
    st = State.from_catalog(cat)
    ok, why = st.apply(rn(f"{UF}/dir", f"{UF}/renamed", role="dir"), kind="name-fix")
    assert ok, why
    assert st.file_entry(LIB, f"{UF}/renamed/a.jpg") is not None
    assert st.file_entry(LIB, f"{UF}/renamed/deep/b.jpg") is not None
    assert st.file_entry(LIB, f"{UF}/dir/a.jpg") is None
    assert st.is_dir(LIB, f"{UF}/renamed/deep")
    # a directory cannot be moved into its own subtree
    assert st.apply(rn(f"{UF}/renamed", f"{UF}/renamed/inside"), kind="name-fix")[0] is False
    # a directory op is only allowed in the model's DIR_OP_KINDS
    st2 = State.from_catalog(mkcat([f"{UF}/d/x.jpg"]))
    ok, why = st2.apply(rn(f"{UF}/d", f"{UF}/e", role="dir"), kind="set-merge")
    assert not ok and "directory op" in why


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


def test_simulate_quarantine_final_map_and_provenance():
    cat = mkcat([f"{UF}/a.jpg", f"{UF}/a.xmp"])
    plan = plan_of([act("q", "dup-exact",
                        [quarantine_op(f"{UF}/a.jpg", keeper=f"{DF}/a.jpg", why="dup-exact"),
                         quarantine_op(f"{UF}/a.xmp", keeper=f"{DF}/a.jpg", why="dup-exact")])])
    sim = simulate(plan, cat)
    assert sim.ok
    assert sim.final[f"{UF}/a.jpg"] == (QUAR, f"{UF}/a.jpg")
    assert len(sim.final) == 2
    assert sim.summary()["files_in_quarantine"] == 2
    for _a, op in plan.ops():
        assert sim.op_origin(op) == (LIB, op.src)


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


def test_state_from_disk_skips_a_non_nfc_name():
    if os.name == "nt":
        return                                # cannot create an NFD name on Windows
    with Sandbox() as sb:
        import unicodedata
        nfc = f"{UF}/Café.jpg"
        nfd = unicodedata.normalize("NFD", nfc)
        if nfd == nfc:
            return
        sb.write(nfd, b"nfd")
        st = State.from_disk(sb.cfg)
        assert any("not NFC" in u for u in st.unreadable)
        # the plan spells the name NFC (as the catalog does), so the dry run refuses
        plan = plan_of([act("x", "order-fix", [rn(nfc, f"{UF}/Café_2.jpg")])])
        sim = simulate(plan, state=State.from_disk(sb.cfg))
        assert not sim.ok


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


def test_order_moves_keeps_size_why_and_keeper():
    cat = mkcat([f"{UF}/a.jpg", f"{DF}/k.jpg"])
    st = State.from_catalog(cat)
    src = mv(f"{UF}/a.jpg", f"{UF}/a.jpg", dst_area=QUAR, keeper=f"{DF}/k.jpg",
             why="dup-exact", size=42)
    ops = order_moves([src], st)
    assert len(ops) == 1 and ops[0].size == 42 and ops[0].why == "dup-exact"
    assert ops[0].keeper == f"{DF}/k.jpg"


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
    # a quarantine keeps its reason on the sidecar too
    q = with_sidecar(cat, mv(f"{UF}/x.jpg", f"{UF}/x.jpg", dst_area=QUAR,
                             why="version"), None)
    assert q[1].dst_area == QUAR and q[1].why == "version"
    # a media rename that leaves the sidecar name alone needs no sidecar op
    assert len(with_sidecar(cat, rn(f"{UF}/x.jpg", f"{UF}/x.png"))) == 1
    # shared sidecar: two media of one stem -> reported, sidecar not moved
    shared_cat = mkcat([f"{UF}/z.jpg", f"{UF}/z.png", f"{UF}/z.xmp"])
    problems = []
    out = with_sidecar(shared_cat, mv(f"{UF}/z.jpg", f"{UF}/New/z.jpg"), problems)
    assert len(out) == 1 and problems and problems[0]["category"] == "shared-sidecar"
    assert shared_sidecars(shared_cat)[0]["sidecars"][0].endswith("z.xmp")


def test_quarantine_op_keeps_the_mirror_layout_and_the_reason():
    op = quarantine_op(f"{UF}/a.jpg", keeper=f"{DF}/a.jpg", why="version", size=7)
    assert (op.op, op.src_area, op.dst_area) == ("move", LIB, QUAR)
    assert op.src == op.dst == f"{UF}/a.jpg"
    assert op.keeper == f"{DF}/a.jpg" and op.role == "media"
    assert op.why == "version" and op.size == 7
    assert quarantine_op(f"{UF}/a.xmp", why="dup-exact").role == "sidecar"
    raisesthat(lambda: quarantine_op("../a.jpg"), CollisionError, "for a traversing path")


def test_check_rel_and_valid_rel_reject_unsafe_names():
    assert valid_rel("a/b.jpg") and valid_rel("写真/a.jpg")
    for bad in ("", "../a.jpg", "a/../../b", "C:/x", "a/b:stream", "/abs.jpg"):
        assert not valid_rel(bad), bad
    # a backslash is a separator that check_rel normalises, not an escape
    assert valid_rel("a\\b")
    # the strict rules apply to names a plan *creates*; sources may be lenient
    from shashin.paths import check_rel
    for bad in ("A/CON.jpg", "A/nul", "A/aux.xmp", "A/x.", "A/x "):
        raisesthat(lambda b=bad: check_rel(b, strict=True), ValueError, f"for {bad!r}")


# =========================================================================== review
def _good_case():
    cfg = Config()
    cfg.exclude = [AI]
    rels = [f"{UF}/1.jpg", f"{UF}/1.xmp", f"{UF}/2.jpg",
            f"{DF}/a1.jpg", f"{DF}/a2.jpg", f"{AI}/keep.jpg"]
    cat = mkcat(rels)
    pg = PhotoGroups()
    for gid, members, keeper in (("g1", [f"{UF}/1.jpg", f"{DF}/a1.jpg"], f"{UF}/1.jpg"),
                                 ("g2", [f"{UF}/2.jpg", f"{DF}/a2.jpg"], f"{UF}/2.jpg")):
        for i, r in enumerate(members):
            pg.group_of[r] = gid
            pg.rank[r] = i
        pg.keeper[gid] = keeper
    plan = plan_of([
        act("dup-1", "dup-exact",
            [mv(f"{DF}/a1.jpg", f"{DF}/a1.jpg", dst_area=QUAR,
                keeper=f"{UF}/001_1.jpg", why="dup-exact"),
             mv(f"{DF}/a2.jpg", f"{DF}/a2.jpg", dst_area=QUAR,
                keeper=f"{UF}/002_2.jpg", why="dup-exact")],
            "lower versions of g1 and g2 are redundant", folder=DF),
        act("ren-1", "order-fix",
            [rn(f"{UF}/1.jpg", f"{UF}/001_1.jpg"),
             rn(f"{UF}/1.xmp", f"{UF}/001_1.xmp", role="sidecar"),
             rn(f"{UF}/2.jpg", f"{UF}/002_2.jpg")],
            "renumber the target folder", folder=UF),
        act("clean-1", "cleanup", [rmdir(DF)],
            "the absorbed download folder is gone", folder=DF),
    ], sort=True)
    plan.meta = counts_meta(plan)
    units = [{"folder": DF, "mode": "absorb"}]
    order = {UF: "renumber"}
    ctx = ReviewContext.from_cfg(cfg, plan, catalog=cat, groups=pg, units=units,
                                 order=order)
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
    assert not report.summary()["required_not_pass"]


def test_review_ok_requires_the_expected_checks_to_pass():
    # M9: n/a is not a pass; a review without a catalog verifies nothing
    report = review(ReviewContext(plan=plan_of([])))
    assert not report.ok
    assert report.required_not_pass
    assert _status(report, "6") == PASS        # an empty plan quarantines nothing
    # without cfg there is no exclude list: invariant 3 cannot pass
    assert _status(report, "3") == NA
    # every base invariant is required
    for cid in ("1.ops", "2.conservation", "3.excluded", "4.sidecars",
                "6.quarantine", "7.direction", "10.names"):
        assert cid in report.required
    # an empty plan with a catalog and a real exclude list is ok
    cfg, cat, _plan, _pg, ctx = _good_case()
    cfg2 = Config()
    cfg2.exclude = [AI]
    cat2 = mkcat([f"{AI}/keep.jpg"])
    rep2 = review(ReviewContext.from_cfg(cfg2, plan_of([]), catalog=cat2))
    assert rep2.ok, rep2.to_text()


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
    # rmdir in a non-cleanup action is refused by the simulation
    plan3 = plan_of([act("bad", "set-merge", [rmdir("A/B")])])
    rep3 = review(ReviewContext(catalog=cat, plan=plan3))
    assert _status(rep3, "1") == FAIL


def test_review_catches_conservation_break():
    cat = mkcat([f"{UF}/x.jpg", f"{UF}/X.jpg"])            # two files on one NTFS key
    report = review(ReviewContext(catalog=cat, plan=plan_of([])))
    assert _status(report, "2") == FAIL
    assert report.check("2").counts["missing"] == 1


def test_review_requires_a_real_excluded_folder():
    cfg = Config()
    cat = mkcat([f"{AI}/x.jpg", f"{UF}/1.jpg"])
    plan = plan_of([])
    # M8: an empty exclude protects nothing
    cfg.exclude = []
    rep = review(ReviewContext.from_cfg(cfg, plan, catalog=cat))
    assert _status(rep, "3") == FAIL and "empty" in " ".join(rep.check("3").examples)
    # ... and a typo in the excluded folder protects nothing either
    cfg.exclude = ["CoserA/AI Folder"]
    rep2 = review(ReviewContext.from_cfg(cfg, plan, catalog=cat))
    assert _status(rep2, "3") == FAIL
    assert any("matches no catalog folder" in ex for ex in rep2.check("3").examples)
    # a real excluded folder that the plan does not touch passes
    cfg.exclude = [AI]
    rep3 = review(ReviewContext.from_cfg(cfg, plan, catalog=cat))
    assert _status(rep3, "3") == PASS


def test_review_catches_touched_excluded_folder():
    cat = mkcat([f"{UF}/1.jpg", f"{AI}/x.jpg"])
    cfg = Config()
    cfg.exclude = [AI]
    plan = plan_of([act("bad", "name-fix", [rn(f"{AI}/x.jpg", f"{AI}/y.jpg")])])
    report = review(ReviewContext.from_cfg(cfg, plan, catalog=cat))
    assert _status(report, "3") == FAIL
    assert any(AI in ex for ex in report.check("3").examples)
    # moving an ancestor of an excluded folder is refused too (M13)
    cat2 = mkcat([f"{AI}/x.jpg", "A/y.jpg"])
    cfg2 = Config()
    cfg2.exclude = [AI]
    plan2 = plan_of([act("d", "name-fix", [Op("rename", "CoserA", "CoserB",
                                                        role="dir")], "rename")])
    rep2 = review(ReviewContext.from_cfg(cfg2, plan2, catalog=cat2))
    assert _status(rep2, "3") == FAIL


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
                            keeper=f"{DF}/a1.jpg", why="version")],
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


def test_review_quarantine_rules():
    cat = mkcat([f"{DF}/a1.jpg", f"{DF}/a2.jpg", f"{DF}/a1.xmp"])
    # M5: a version/dup media op without a keeper fails
    plan = plan_of([act("q", "version-merge",
                        [mv(f"{DF}/a1.jpg", f"{DF}/a1.jpg", dst_area=QUAR,
                            why="version")], "lower version")])
    rep = review(ReviewContext(catalog=cat, plan=plan))
    assert _status(rep, "6") == FAIL
    assert any("without a keeper" in ex for ex in rep.check("6").examples)
    # M5: a quarantine op without a why fails everywhere
    plan2 = plan_of([act("q", "dup-exact",
                         [mv(f"{DF}/a2.jpg", f"{DF}/a2.jpg", dst_area=QUAR)],
                         "duplicate")])
    rep2 = review(ReviewContext(catalog=cat, plan=plan2))
    assert _status(rep2, "6") == FAIL
    assert any("without a why" in ex for ex in rep2.check("6").examples)
    # M5: a sidecar quarantined without its media in the same action fails
    plan3 = plan_of([act("q", "dup-exact",
                         [mv(f"{DF}/a1.xmp", f"{DF}/a1.xmp", dst_area=QUAR,
                             why="dup-exact", role="sidecar")],
                         "duplicate sidecar")])
    rep3 = review(ReviewContext(catalog=cat, plan=plan3))
    assert _status(rep3, "6") == FAIL
    assert any("without its media" in ex for ex in rep3.check("6").examples)
    # an unexplained kind is refused as a quarantine source
    plan4 = plan_of([act("bad", "relocate",
                         [mv(f"{DF}/a1.jpg", f"{DF}/a1.jpg", dst_area=QUAR)],
                         reason="")])
    assert _status(review(ReviewContext(catalog=cat, plan=plan4)), "6") == FAIL


def test_review_accepts_a_name_fix_quarantine():
    # a garbled name that decodes onto a byte-identical sibling cannot be renamed
    # (that would collide), so a name-fix action quarantines it and keeps the sibling
    cat = mkcat([f"{DF}/garbled.jpg", f"{DF}/clean.jpg"])
    plan = plan_of([act("nf", "name-fix",
                        [mv(f"{DF}/garbled.jpg", f"{DF}/garbled.jpg", dst_area=QUAR,
                            keeper=f"{DF}/clean.jpg", why="name-dup")],
                        "garbled name decodes onto a byte-identical sibling")])
    report = review(ReviewContext(catalog=cat, plan=plan))
    assert _status(report, "1") == PASS
    assert _status(report, "6") == PASS, report.check("6")
    assert report.check("6").counts["self_keeper_checked"] == 1


def test_review_version_replacement_keeper_is_a_different_file():
    # the worse copy at T/1.jpg is quarantined, then the better T/2.jpg takes the name
    cat = mkcat([f"{UF}/1.jpg", f"{UF}/2.jpg"])
    plan = plan_of([act("vm", "version-merge",
                        [mv(f"{UF}/1.jpg", f"{UF}/1.jpg", dst_area=QUAR,
                            keeper=f"{UF}/1.jpg", why="version"),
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
                                  keeper=f"{UF}/1.jpg", why="dup-exact")],
            "a duplicate copy"),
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


def test_review_units_rules():
    # M6: every remaining entry counts, not just media
    cat = mkcat([f"{DF}/a.jpg", f"{DF}/readme.txt", f"{DF}/pack.zip", f"{DF}/b.xmp"])
    plan = plan_of([act("m", "set-merge", [mv(f"{DF}/a.jpg", f"{UF}/a.jpg")], "merge")])
    rep = review(ReviewContext(catalog=cat, plan=plan,
                               units=[{"folder": DF, "mode": "absorb"}]))
    assert _status(rep, "8") == FAIL
    assert rep.check("8").counts["leftovers"] >= 3
    # M6: an unknown unit mode is not silently skipped
    rep2 = review(ReviewContext(catalog=cat, plan=plan_of([]),
                                units=[{"folder": DF, "mode": "absorbe"}]))
    assert _status(rep2, "8") == FAIL
    # M7: a folder the plan emptied but did not rmdir still fails (empty shell)
    rep3 = review(ReviewContext(catalog=mkcat([f"{DF}/a.jpg"]),
                                plan=plan_of([act("m", "set-merge",
                                                  [mv(f"{DF}/a.jpg", f"{UF}/a.jpg")],
                                                  "merge")]),
                                units=[{"folder": DF, "mode": "absorb"}]))
    assert _status(rep3, "8") == FAIL
    assert "still exists" in rep3.check("8").examples[0]
    # M7: with the rmdir, the unit is gone and the check passes
    rep4 = review(ReviewContext(catalog=mkcat([f"{DF}/a.jpg"]),
                                plan=plan_of([act("m", "set-merge",
                                                  [mv(f"{DF}/a.jpg", f"{UF}/a.jpg")],
                                                  "merge"),
                                              act("c", "cleanup", [rmdir(DF)],
                                                  "remove the empty folder")],
                                             sort=True),
                                units=[{"folder": DF, "mode": "absorb"}]))
    assert _status(rep4, "8") == PASS, rep4.check("8")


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


def test_review_keep_order_uses_the_natural_browse_order():
    # M4: a natural renumber keeps 1, 2, 10 in order and must PASS
    rels = [f"{UF}/1.jpg", f"{UF}/2.jpg", f"{UF}/10.jpg"]
    plan = plan_of([act("o", "order-fix",
                        [rn(f"{UF}/1.jpg", f"{UF}/001_1.jpg"),
                         rn(f"{UF}/2.jpg", f"{UF}/002_2.jpg"),
                         rn(f"{UF}/10.jpg", f"{UF}/003_10.jpg")], "renumber")])
    rep = review(ReviewContext(catalog=mkcat(rels), plan=plan, order={UF: "keep"}))
    assert _status(rep, "9") == PASS, rep.check("9")
    # ... and moving 10 before 2 must FAIL
    plan2 = plan_of([act("o", "order-fix",
                         [rn(f"{UF}/1.jpg", f"{UF}/001_1.jpg"),
                          rn(f"{UF}/10.jpg", f"{UF}/002_10.jpg"),
                          rn(f"{UF}/2.jpg", f"{UF}/003_2.jpg")], "renumber")])
    rep2 = review(ReviewContext(catalog=mkcat(rels), plan=plan2, order={UF: "keep"}))
    assert _status(rep2, "9") == FAIL


def test_review_order_accepts_the_builder_dict():
    # M3: builder meta.order is {folder: {"decision", "series"}}; "gated" must keep
    rels = [f"{UF}/1.jpg", f"{UF}/2.jpg"]
    reverse = [rn(f"{UF}/2.jpg", f"{UF}/001_2.jpg"),
               rn(f"{UF}/1.jpg", f"{UF}/002_1.jpg")]
    plan = plan_of([act("o", "order-fix", reverse, "renumber", folder=UF)])
    order = {UF: {"decision": "gated", "series": []}}
    rep = review(ReviewContext(catalog=mkcat(rels), plan=plan, order=order))
    assert _status(rep, "9") == FAIL
    # a kept folder with a dict decision passes (the probe saw a false "no prefix")
    rep2 = review(ReviewContext(catalog=mkcat(rels), plan=plan_of([]),
                                order={UF: {"decision": "keep", "series": []}}))
    assert _status(rep2, "9") == PASS
    # per-folder series from the same dict is checked for contiguity
    rels3 = [f"{UF}/{i}.jpg" for i in (1, 2, 3)]
    plan3 = plan_of([act("o", "order-fix",
                         [rn(f"{UF}/1.jpg", f"{UF}/001_1.jpg"),
                          rn(f"{UF}/2.jpg", f"{UF}/002_2.jpg"),
                          rn(f"{UF}/3.jpg", f"{UF}/003_3.jpg")], "renumber")])
    series = {UF: {"decision": "renumber",
                   "series": [[f"{UF}/1.jpg", f"{UF}/2.jpg", f"{UF}/3.jpg"]]}}
    rep3 = review(ReviewContext(catalog=mkcat(rels3), plan=plan3, order=series))
    assert _status(rep3, "9") == PASS, rep3.check("9")


def test_review_names_rules():
    cat = mkcat([f"{UF}/1.jpg"])
    # an added collision suffix (on the plan's numbered name)
    plan = plan_of([act("x", "order-fix", [rn(f"{UF}/1.jpg", f"{UF}/001_1__dup.jpg")])])
    assert _status(review(ReviewContext(catalog=cat, plan=plan)), "10") == FAIL
    # a temporary name that was never restored
    plan2 = plan_of([act("x", "order-fix", [rn(f"{UF}/1.jpg", f"{UF}/1.shashin-tmp1.jpg")])])
    assert _status(review(ReviewContext(catalog=cat, plan=plan2)), "10") == FAIL
    # a new folder with a non-ASCII name
    plan3 = plan_of([act("x", "set-new", [mkdir("CoserA/新 Set")], "create a set folder")])
    rep3 = review(ReviewContext(catalog=cat, plan=plan3))
    assert _status(rep3, "10") == FAIL
    assert any("ASCII" in ex for ex in rep3.check("10").examples)
    # M10: common collision suffixes on names the plan created fail
    plan4 = plan_of([act("o", "order-fix",
                         [rn(f"{UF}/1.jpg", f"{UF}/001_x_2.jpg")])])
    assert _status(review(ReviewContext(catalog=cat, plan=plan4)), "10") == FAIL
    cat5 = mkcat([f"{UF}/a.jpg", f"{UF}/b.jpg", f"{UF}/c.jpg"])
    plan5 = plan_of([act("o", "order-fix",
                         [rn(f"{UF}/a.jpg", f"{UF}/001_x_2.jpg"),
                          rn(f"{UF}/b.jpg", f"{UF}/002_x (1).jpg"),
                          rn(f"{UF}/c.jpg", f"{UF}/003_x - Copy.jpg")])])
    rep5 = review(ReviewContext(catalog=cat5, plan=plan5))
    assert _status(rep5, "10") == FAIL
    assert rep5.check("10").counts["collision_suffixes"] >= 3
    # a suffix that the source name already had is library data, not a plan suffix:
    # a publisher name "1 (48).jpg" that gets the NNN_ prefix must pass
    cat6 = mkcat([f"{UF}/1 (48).jpg", f"{UF}/2.jpg"])
    plan6 = plan_of([act("o", "order-fix",
                         [rn(f"{UF}/1 (48).jpg", f"{UF}/001_1 (48).jpg")])])
    rep6 = review(ReviewContext(catalog=cat6, plan=plan6))
    assert _status(rep6, "10") == PASS, rep6.check("10")


def test_review_names_ignores_untouched_long_paths():
    # M10: a pre-existing over-long path is info, not a failure
    long_rel = "A/" + "n" * 260 + ".jpg"
    cfg = Config(library="/synthetic/lib", quarantine="/synthetic/quar")
    short_cat = mkcat([long_rel])
    rep = review(ReviewContext(catalog=short_cat, plan=plan_of([]), cfg=cfg))
    assert _status(rep, "10") == PASS, rep.check("10")
    assert rep.check("10").counts["untouched_too_long"] == 1
    # a path the plan changed is checked and fails when it is too long
    plan = plan_of([act("o", "order-fix",
                        [rn(long_rel, "A/0_" + P_name(long_rel))])])
    rep2 = review(ReviewContext(catalog=short_cat, plan=plan, cfg=cfg))
    assert _status(rep2, "10") == FAIL
    assert rep2.check("10").counts["too_long"] == 1


def P_name(rel):
    return rel.rsplit("/", 1)[-1]


def test_review_catches_wrong_summary_numbers():
    from shashin.plan.review import ReviewContext as Ctx, _recompute_summary
    cat = mkcat([f"{UF}/1.jpg"])
    plan = plan_of([act("x", "order-fix", [rn(f"{UF}/1.jpg", f"{UF}/0_1.jpg")])])
    ctx = Ctx(catalog=cat, plan=plan)
    plan.meta = {"actions_by_kind": {"not-what-the-plan-has": 3}}
    report = review(ctx)
    assert _status(report, "11") == FAIL
    plan.meta = {**plan.counts()}
    assert _status(review(ctx), "11") == PASS
    # M11: every recomputable summary number is checked
    sim = simulate(plan, cat)
    summary = _recompute_summary(ctx, sim)
    plan.meta = {"summary": dict(summary)}
    assert _status(review(ctx), "11") == PASS, review(ctx).check("11")
    bad = dict(summary)
    bad["files_in_quarantine"] = 999
    plan.meta = {"summary": bad}
    rep = review(ctx)
    assert _status(rep, "11") == FAIL
    assert any("files_in_quarantine" in ex for ex in rep.check("11").examples)
    unknown = dict(summary)
    unknown["new_magic_number"] = 1
    plan.meta = {"summary": unknown}
    rep2 = review(ctx)
    assert _status(rep2, "11") == FAIL
    assert any("cannot be recomputed" in ex for ex in rep2.check("11").examples)


def test_report_writers_and_plan_hash():
    cfg, cat, plan, pg, ctx = _good_case()
    report = review(ctx)
    text = report.to_text()
    assert "1.ops" in text and "11.numbers" in text and "required" in text
    js = report.to_json()
    assert js["ok"] is True and len(js["checks"]) == 11
    with Sandbox() as sb:
        plan.save(sb.plan_dir())
        txt, jp = report.save(sb.plan_dir())
        assert os.path.isfile(txt) and os.path.isfile(jp)
        assert report.plan_sha256 == plan_hash(sb.plan_dir())
        with open(jp, encoding="utf-8") as f:
            doc = json.load(f)
        assert doc["checks"][0]["id"] == "1.ops"
        assert doc["plan_sha256"] == plan_hash(sb.plan_dir())
        # the hash changes when the plan changes
        plan.save(sb.plan_dir())
        old = plan_hash(sb.plan_dir())
        plan.actions[0].reason += " (edited)"
        plan.save(sb.plan_dir())
        assert plan_hash(sb.plan_dir()) != old
