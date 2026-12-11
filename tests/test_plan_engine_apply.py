"""Plan executor and undo: safety rules, review gate, dry-run/apply agreement.

Every test runs in a throwaway tmp library + quarantine + workdir; the real roots
are never touched. pytest-free so the same file runs under the plain Windows
Python as well.
"""
import argparse
import contextlib
import io
import json
import os
import sys
from unittest.mock import patch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_plan_engine_lib import (AI, LIB, QUAR, Sandbox, act, mkcat, mkdir,  # noqa: E402
                                 mv, plan_of, rmdir, rn, write_approvals,
                                 write_ok_report)

import shashin.plan.apply as applyp  # noqa: E402
from shashin.catalog import Catalog  # noqa: E402
from shashin.plan.apply import read_approved, run as run_apply  # noqa: E402
from shashin.plan.model import KINDS, Action, Op, Plan  # noqa: E402
from shashin.plan.ops import order_moves  # noqa: E402
from shashin.plan.simulate import State  # noqa: E402
from shashin.plan.undo import read_log, undo  # noqa: E402

UF = "CoserA/Char_Work/Outfit"
DF = "CoserA/Set [30P-100MB]"


# --------------------------------------------------------------------------- helpers
def _plan_dir(sb):
    return sb.plan_dir()


def _log(sb):
    return sb.log()


def _round_trip_plan():
    return plan_of([
        act("q-1", "dup-exact",
            [mv(f"{DF}/a.jpg", f"{DF}/a.jpg", dst_area=QUAR,
                keeper=f"{UF}/001_1.jpg", why="dup-exact")],
            "an exact duplicate of the target copy", folder=DF),
        act("m-1", "set-merge",
            [mv(f"{UF}/1.jpg", f"{UF}/001_1.jpg"),
             mv(f"{UF}/1.xmp", f"{UF}/001_1.xmp", role="sidecar"),
             mv("CoserA/Other/b.jpg", f"{UF}/b.jpg")],
            "merge the set into the user folder", folder=UF),
        act("n-1", "set-new", [mkdir("CoserA/New Set")], "create the set folder"),
        act("f-1", "name-fix", [Op("rename", "CoserA/写真", "CoserA/Photo", role="dir")],
            "decode a garbled folder name"),
        act("c-1", "cleanup", [rmdir(DF)], "remove the absorbed folder"),
    ], sort=True)


def _round_trip_files():
    return [f"{UF}/1.jpg", f"{UF}/1.xmp", f"{UF}/2.jpg", f"{DF}/a.jpg",
            "CoserA/Other/b.jpg", "CoserA/写真/c.jpg"]


def _kinds_all():
    return {"dup-exact", "set-merge", "set-new", "name-fix", "cleanup"}


def _run(sb, plan, kinds, apply=False, **kw):
    return run_apply(sb.cfg, plan, kinds=kinds, apply=apply, log_path=_log(sb),
                     plan_dir=_plan_dir(sb), **kw)


def _op_records(path):
    return [r for r in read_log(path) if r.get("status")]


# =========================================================================== apply
def test_dry_run_changes_nothing_and_predicts_apply():
    with Sandbox() as sb:
        sb.write_many(_round_trip_files())
        before = sb.files()
        plan = _round_trip_plan()
        sb.approve(plan)
        dry = _run(sb, plan, _kinds_all(), apply=False)
        assert dry.dry_run and dry.ok, dry.to_text()
        assert dry.review_status == "ok"
        assert dry.executed == 0 and len(dry.outcomes) == 7
        assert all(o.status == "ready" for o in dry.outcomes)
        assert sb.files() == before                     # nothing changed
        assert not os.path.exists(_log(sb))             # no log in a dry run

        applied = _run(sb, plan, _kinds_all(), apply=True)
        assert applied.ok, applied.to_text()
        assert applied.executed == len(dry.outcomes) == 7
        assert [(o.action_id, o.op, o.src, o.dst) for o in applied.outcomes] == \
               [(o.action_id, o.op, o.src, o.dst) for o in dry.outcomes]
        # the tree is exactly what the dry run predicted
        assert not sb.exists(f"{DF}/a.jpg") and sb.exists(f"{DF}/a.jpg", QUAR)
        assert sb.exists(f"{UF}/001_1.jpg") and sb.exists(f"{UF}/001_1.xmp")
        assert not sb.exists(f"{UF}/1.jpg")
        assert sb.exists(f"{UF}/b.jpg") and not sb.exists("CoserA/Other/b.jpg")
        assert sb.exists("CoserA/Photo/c.jpg") and not sb.exists("CoserA/写真/c.jpg")
        assert sb.exists("CoserA/New Set")
        assert not os.path.isdir(sb.path(DF))            # rmdir removed the shell
        records = _op_records(_log(sb))
        assert len(records) == 7 and all(r["status"] == "ok" for r in records)
        assert records[0]["size"] == len(before[(LIB, f"{DF}/a.jpg")])
        assert applied.run_id and os.path.exists(_log(sb))


def test_apply_requires_kinds_and_validates_arguments():
    with Sandbox() as sb:
        sb.write(f"{UF}/1.jpg")
        before = sb.files()
        plan = plan_of([act("x", "order-fix", [rn(f"{UF}/1.jpg", f"{UF}/001_1.jpg")])])
        for kinds in (None, ""):
            res = run_apply(sb.cfg, plan, kinds=kinds, apply=True, log_path=_log(sb),
                            plan_dir=_plan_dir(sb))
            assert not res.ok and "--kinds" in res.error, res.error
        res = run_apply(sb.cfg, plan, kinds={"not-a-kind"}, apply=False,
                        plan_dir=_plan_dir(sb))
        assert not res.ok and "unknown kind" in res.error
        res = run_apply(sb.cfg, plan, kinds={"order-fix"}, apply=True, limit=0,
                        plan_dir=_plan_dir(sb))
        assert not res.ok and "limit" in res.error
        unsorted = Plan([act("late", "name-fix", []), act("early", "dup-exact", [])])
        dry = run_apply(sb.cfg, unsorted, kinds={"dup-exact"}, apply=False,
                        plan_dir=_plan_dir(sb))
        assert not dry.ok and "batch-sorted" in dry.error
        assert sb.files() == before and not os.path.exists(_log(sb))


def test_review_gate_missing_stale_and_failed():
    with Sandbox() as sb:
        sb.write(f"{UF}/1.jpg")
        plan = plan_of([act("x", "order-fix", [rn(f"{UF}/1.jpg", f"{UF}/001_1.jpg")])])
        # missing report -> apply refuses
        res = run_apply(sb.cfg, plan, kinds={"order-fix"}, apply=True,
                        log_path=_log(sb), plan_dir=_plan_dir(sb))
        assert not res.ok and "review gate" in res.error
        assert sb.exists(f"{UF}/1.jpg")
        # a not-ok report refuses too, unless the failed invariants are accepted
        sb.approve(plan, ok=False, failed=["4.sidecars", "10.names"])
        res = run_apply(sb.cfg, plan, kinds={"order-fix"}, apply=True,
                        log_path=_log(sb), plan_dir=_plan_dir(sb))
        assert not res.ok and "4.sidecars" in res.error
        res = run_apply(sb.cfg, plan, kinds={"order-fix"}, apply=True,
                        log_path=_log(sb), plan_dir=_plan_dir(sb),
                        accept=("4.sidecars", "10.names"))
        assert res.ok, res.to_text()
        docs = _op_records(_log(sb))
        assert docs and docs[0]["status"] == "ok"
        run_rec = [r for r in read_log(_log(sb)) if r.get("type") == "run"][0]
        assert run_rec["accepted_checks"] == ["10.names", "4.sidecars"] or \
            sorted(run_rec["accepted_checks"]) == ["10.names", "4.sidecars"]
        # a stale report is refused after the plan changed
        with Sandbox() as sb2:
            sb2.write(f"{UF}/1.jpg")
            plan2 = plan_of([act("x", "order-fix",
                                 [rn(f"{UF}/1.jpg", f"{UF}/001_1.jpg")])])
            sb2.approve(plan2)
            plan2.actions[0].reason = "edited after the review"
            plan2.save(_plan_dir(sb2))
            res2 = run_apply(sb2.cfg, plan2, kinds={"order-fix"}, apply=True,
                             log_path=_log(sb2), plan_dir=_plan_dir(sb2))
            assert not res2.ok and "stale" in res2.error
            assert sb2.exists(f"{UF}/1.jpg")


def test_refuses_everything_when_an_op_is_refused():
    with Sandbox() as sb:
        sb.write(f"{UF}/1.jpg")
        before = sb.files()
        plan = plan_of([act("ok", "order-fix", [rn(f"{UF}/1.jpg", f"{UF}/001_1.jpg")]),
                        act("bad", "order-fix", [rn(f"{UF}/missing.jpg", f"{UF}/002_2.jpg")])])
        sb.approve(plan)
        dry = _run(sb, plan, {"order-fix"}, apply=False)
        assert not dry.ok and len(dry.refused) == 1
        assert dry.refused[0].reason == "source missing"
        applied = _run(sb, plan, {"order-fix"}, apply=True)
        assert not applied.ok and "refusing to apply" in applied.error
        assert sb.files() == before and not os.path.exists(_log(sb))


def test_never_overwrites_and_refuses_unsafe_paths():
    with Sandbox() as sb:
        sb.write(f"{UF}/a.jpg", b"AAA")
        sb.write(f"{UF}/b.jpg", b"BBB")
        plan = plan_of([act("x", "order-fix", [rn(f"{UF}/a.jpg", f"{UF}/b.jpg")])])
        sb.approve(plan)
        res = _run(sb, plan, {"order-fix"}, apply=True)
        assert not res.ok and "destination exists" in res.refused[0].reason
        assert sb.read(f"{UF}/b.jpg") == b"BBB" and sb.exists(f"{UF}/a.jpg")
        # a traversing path and an absolute path are refused before any disk access
        plan2 = plan_of([act("x", "order-fix", [mv("../evil.jpg", f"{UF}/c.jpg")])])
        sb.approve(plan2)
        res2 = _run(sb, plan2, {"order-fix"}, apply=False)
        assert not res2.ok and "unsafe path" in res2.refused[0].reason
        plan3 = plan_of([act("x", "order-fix", [mv(f"{UF}/a.jpg", "C:/evil.jpg")])])
        sb.approve(plan3)
        res3 = _run(sb, plan3, {"order-fix"}, apply=False)
        assert not res3.ok and "unsafe path" in res3.refused[0].reason
        # excluded folders are refused even if the plan asks (M13: ancestors too)
        sb.cfg.exclude = [AI]
        plan4 = plan_of([act("x", "name-fix", [rn(f"{AI}/keep.jpg", f"{AI}/y.jpg")])])
        sb.approve(plan4)
        res4 = _run(sb, plan4, {"name-fix"}, apply=False)
        assert not res4.ok and "excluded folder" in res4.refused[0].reason
        plan5 = plan_of([act("d", "name-fix",
                             [Op("rename", "CoserA", "CoserB", role="dir")], "rename")])
        sb.approve(plan5)
        res5 = _run(sb, plan5, {"name-fix"}, apply=True)
        assert not res5.ok and "excluded folder" in res5.refused[0].reason
        assert sb.exists(f"{AI}/keep.jpg")


def test_case_only_rename_works_on_disk():
    with Sandbox() as sb:
        sb.write(f"{UF}/X.JPG", b"case")
        plan = plan_of([act("x", "name-fix", [rn(f"{UF}/X.JPG", f"{UF}/x.jpg")])])
        sb.approve(plan)
        res = _run(sb, plan, {"name-fix"}, apply=True)
        assert res.ok, res.to_text()
        names = os.listdir(sb.path(UF))
        assert names == ["x.jpg"], names
        assert res.outcomes[0].status == "ok"
        undone = undo(sb.cfg, log_path=_log(sb), apply=True)
        assert undone.ok, undone.to_text()
        assert os.listdir(sb.path(UF)) == ["X.JPG"]


def test_casefold_name_pair_is_never_overwritten():
    # M1: Straße.jpg and Strasse.jpg share an NTFS key but are two files on drvfs;
    # the executor must not let one replace the other.
    if os.name == "nt":
        return
    with Sandbox() as sb:
        sb.write(f"{UF}/Straße.jpg", b"sharp")
        sb.write(f"{UF}/Strasse.jpg", b"double")
        plan = plan_of([act("x", "order-fix",
                            [rn(f"{UF}/Straße.jpg", f"{UF}/Strasse.jpg")])])
        sb.approve(plan)
        dry = _run(sb, plan, {"order-fix"}, apply=False)
        assert not dry.ok and "collide on an NTFS key" in dry.error
        res = _run(sb, plan, {"order-fix"}, apply=True)
        assert not res.ok
        assert sb.read(f"{UF}/Straße.jpg") == b"sharp"
        assert sb.read(f"{UF}/Strasse.jpg") == b"double"


def test_no_replace_move_survives_a_race():
    # M1: a file that appears between the check and the move is not replaced
    with Sandbox() as sb:
        sb.write(f"{UF}/1.jpg", b"moving")
        plan = plan_of([act("x", "order-fix", [rn(f"{UF}/1.jpg", f"{UF}/001_1.jpg")])])
        sb.approve(plan)
        real = os.link

        def racing(src, dst, *a, **k):
            with open(dst, "wb") as f:        # another process creates the name now
                f.write(b"appeared")
            return real(src, dst, *a, **k)

        with patch.object(applyp.os, "link", racing):
            res = _run(sb, plan, {"order-fix"}, apply=True)
        assert not res.ok and (res.outcomes[0].reason or res.error)
        assert sb.read(f"{UF}/001_1.jpg") == b"appeared"   # not overwritten
        assert sb.read(f"{UF}/1.jpg") == b"moving"


def test_op_size_is_checked():
    # M2: a recorded size that does not match the file refuses the op
    with Sandbox() as sb:
        sb.write(f"{UF}/1.jpg", b"12345")
        op = rn(f"{UF}/1.jpg", f"{UF}/001_1.jpg")
        op.size = 999
        plan = plan_of([act("a", "order-fix", [op])])
        sb.approve(plan)
        dry = _run(sb, plan, {"order-fix"}, apply=False)
        assert not dry.ok and "size mismatch" in dry.refused[0].reason
        assert sb.exists(f"{UF}/1.jpg")


def test_executor_uses_the_plan_op_with_all_fields():
    # M2: the executor must not rebuild a bare op (role/keeper/why/size/tmp kept)
    with Sandbox() as sb:
        sb.write(f"{DF}/a.jpg", b"12345")
        sb.write(f"{UF}/k.jpg")
        op = mv(f"{DF}/a.jpg", f"{DF}/a.jpg", dst_area=QUAR, keeper=f"{UF}/k.jpg",
                why="dup-exact", size=5)
        plan = plan_of([act("q", "dup-exact", [op])])
        sb.approve(plan)
        seen = []
        real = applyp._execute_op

        def spy(o, cfg):
            seen.append(o)
            return real(o, cfg)

        with patch.object(applyp, "_execute_op", spy):
            res = _run(sb, plan, {"dup-exact"}, apply=True)
        assert res.ok, res.to_text()
        got = seen[0]
        assert got is op and got.why == "dup-exact" and got.size == 5
        assert got.keeper == f"{UF}/k.jpg" and got.role == "media"


def test_rmdir_applies_and_undo_restores_the_folder():
    with Sandbox() as sb:
        sb.write(f"{DF}/a.jpg")
        before = sb.files()
        plan = plan_of([act("m", "set-merge", [mv(f"{DF}/a.jpg", f"{UF}/a.jpg")],
                            "merge"),
                        act("c", "cleanup", [rmdir(DF)], "remove the empty folder")],
                       sort=True)
        sb.approve(plan)
        res = _run(sb, plan, {"set-merge", "cleanup"}, apply=True)
        assert res.ok, res.to_text()
        assert not os.path.isdir(sb.path(DF))
        undone = undo(sb.cfg, log_path=_log(sb), apply=True)
        assert undone.ok, undone.to_text()
        assert os.path.isdir(sb.path(DF))              # rmdir is reversed with mkdir
        assert sb.files() == before


def test_rmdir_of_a_non_empty_folder_is_refused():
    with Sandbox() as sb:
        sb.write(f"{DF}/a.jpg")
        plan = plan_of([act("c", "cleanup", [rmdir(DF)], "remove the folder")])
        sb.approve(plan)
        dry = _run(sb, plan, {"cleanup"}, apply=False)
        assert not dry.ok and "non-empty" in dry.refused[0].reason
        res = _run(sb, plan, {"cleanup"}, apply=True)
        assert not res.ok
        assert sb.exists(f"{DF}/a.jpg")


# =========================================================================== undo
def test_undo_restores_every_byte_and_name():
    with Sandbox() as sb:
        sb.write_many(_round_trip_files())
        before = sb.files()
        plan = _round_trip_plan()
        sb.approve(plan)
        applied = _run(sb, plan, _kinds_all(), apply=True)
        assert applied.ok, applied.to_text()
        assert sb.files() != before
        dry_undo = undo(sb.cfg, log_path=_log(sb), apply=False)
        assert dry_undo.ok, dry_undo.to_text()
        assert dry_undo.executed == 0 and sb.files() != before
        res = undo(sb.cfg, log_path=_log(sb), apply=True)
        assert res.ok, res.to_text()
        assert sb.files() == before            # every byte and every name back
        # a second undo does not reverse anything twice
        again = undo(sb.cfg, log_path=_log(sb), apply=True)
        assert again.entries == [] and again.ok
        assert sb.files() == before


def test_undo_reverses_a_chain_and_a_cycle():
    # B1: undo decides readiness sequentially; chains and cycles reverse cleanly
    with Sandbox() as sb:
        sb.write(f"{UF}/1.jpg", b"one")
        sb.write(f"{UF}/2.jpg", b"two")
        before = sb.files()
        ops = order_moves([(f"{UF}/1.jpg", f"{UF}/2.jpg"),
                           (f"{UF}/2.jpg", f"{UF}/3.jpg")], State.from_disk(sb.cfg))
        plan = plan_of([act("c", "order-fix", ops)])
        sb.approve(plan)
        assert _run(sb, plan, {"order-fix"}, apply=True).ok
        res = undo(sb.cfg, log_path=_log(sb), apply=True)
        assert res.ok, res.to_text()
        assert sb.files() == before
    with Sandbox() as sb:
        sb.write(f"{UF}/1.jpg", b"one")
        sb.write(f"{UF}/2.jpg", b"two")
        before = sb.files()
        ops = order_moves([(f"{UF}/1.jpg", f"{UF}/2.jpg"),
                           (f"{UF}/2.jpg", f"{UF}/1.jpg")], State.from_disk(sb.cfg))
        plan = plan_of([act("c", "order-fix", ops)])
        sb.approve(plan)
        assert _run(sb, plan, {"order-fix"}, apply=True).ok
        res = undo(sb.cfg, log_path=_log(sb), apply=True)
        assert res.ok, res.to_text()
        assert sb.files() == before


def test_undo_reverses_a_version_replacement():
    # B1: the worse copy is quarantined, the better takes its place; undo restores
    with Sandbox() as sb:
        sb.write(f"{UF}/x.jpg", b"worse")
        sb.write(f"{DF}/x.jpg", b"better")
        before = sb.files()
        plan = plan_of([act("vm", "version-merge",
                            [mv(f"{UF}/x.jpg", f"{UF}/x.jpg", dst_area=QUAR,
                                keeper=f"{UF}/x.jpg", why="version"),
                             mv(f"{DF}/x.jpg", f"{UF}/x.jpg")],
                            "better version replaces")])
        sb.approve(plan)
        assert _run(sb, plan, {"version-merge"}, apply=True).ok
        res = undo(sb.cfg, log_path=_log(sb), apply=True)
        assert res.ok, res.to_text()
        assert sb.files() == before


def test_undo_after_an_interrupted_cycle():
    # B1: a stoP mid-cycle leaves a tmp name; undo puts the originals back
    with Sandbox() as sb:
        sb.write(f"{UF}/1.jpg", b"one")
        sb.write(f"{UF}/2.jpg", b"two")
        before = sb.files()
        ops = order_moves([(f"{UF}/1.jpg", f"{UF}/2.jpg"),
                           (f"{UF}/2.jpg", f"{UF}/1.jpg")], State.from_disk(sb.cfg))
        plan = plan_of([act("c", "order-fix", ops)])
        sb.approve(plan)
        real = applyp._execute_op
        calls = {"n": 0}

        def flaky(op, cfg):
            calls["n"] += 1
            if calls["n"] == 3:
                raise OSError("simulated disk error")
            return real(op, cfg)

        with patch.object(applyp, "_execute_op", flaky):
            res = _run(sb, plan, {"order-fix"}, apply=True)
        assert not res.ok
        assert any(".shashin-tmp" in n for n in os.listdir(sb.path(UF)))
        dry = undo(sb.cfg, log_path=_log(sb), apply=False)
        assert dry.ok, dry.to_text()
        undone = undo(sb.cfg, log_path=_log(sb), apply=True)
        assert undone.ok, undone.to_text()
        assert sb.files() == before


def test_undo_refuses_missing_or_occupied_targets():
    with Sandbox() as sb:
        sb.write(f"{UF}/1.jpg", b"one")
        plan = plan_of([act("x", "set-merge", [mv(f"{UF}/1.jpg", f"{UF}/001_1.jpg")])])
        sb.approve(plan)
        applied = _run(sb, plan, {"set-merge"}, apply=True)
        assert applied.ok, applied.to_text()
        # the file to restore disappears -> undo refuses completely
        os.remove(sb.path(f"{UF}/001_1.jpg"))
        dry = undo(sb.cfg, log_path=_log(sb), apply=False)
        assert not dry.ok and "missing" in dry.unsafe[0].reason
        res = undo(sb.cfg, log_path=_log(sb), apply=True)
        assert not res.ok and "refusing to undo" in res.error
        assert not sb.exists(f"{UF}/1.jpg")
        # put the file back; make the original place occupied -> still refuses
        sb.write(f"{UF}/001_1.jpg", b"one")
        sb.write(f"{UF}/1.jpg", b"a different file now")
        res2 = undo(sb.cfg, log_path=_log(sb), apply=True)
        assert not res2.ok and "occupied" in res2.unsafe[0].reason
        assert sb.read(f"{UF}/1.jpg") == b"a different file now"


def test_undo_never_deletes_a_created_folder():
    with Sandbox() as sb:
        sb.write(f"{UF}/1.jpg")
        plan = plan_of([act("n", "set-new", [mkdir("CoserA/New Set")])])
        sb.approve(plan)
        applied = _run(sb, plan, {"set-new"}, apply=True)
        assert applied.ok, applied.to_text()
        assert os.path.isdir(sb.path("CoserA/New Set"))
        res = undo(sb.cfg, log_path=_log(sb), apply=True)
        assert res.ok, res.to_text()
        assert os.path.isdir(sb.path("CoserA/New Set"))   # kept: no deletion, ever
        assert any(r.get("status") == "kept" for r in read_log(_log(sb)))


def test_interruption_midway_leaves_a_log_undo_can_reverse():
    with Sandbox() as sb:
        rels = [f"{UF}/{i}.jpg" for i in (1, 2, 3, 4)]
        sb.write_many(rels)
        before = sb.files()
        plan = plan_of([act("x", "order-fix",
                            [rn(f"{UF}/{i}.jpg", f"{UF}/00{i}_x.jpg") for i in (1, 2, 3, 4)])])
        sb.approve(plan)
        real = applyp._execute_op
        calls = {"n": 0}

        def flaky(op, cfg):
            calls["n"] += 1
            if calls["n"] == 3:
                raise OSError("simulated disk error")
            return real(op, cfg)

        with patch.object(applyp, "_execute_op", flaky):
            res = _run(sb, plan, {"order-fix"}, apply=True)
        assert not res.ok and "simulated disk error" in res.error
        assert res.executed == 2
        records = _op_records(_log(sb))
        assert [r["status"] for r in records] == ["ok", "ok", "error"]
        # the log is enough to put the two finished renames back
        dry = undo(sb.cfg, log_path=_log(sb), apply=False)
        assert dry.ok and dry.executed == 0
        undo(sb.cfg, log_path=_log(sb), apply=True)
        assert sb.files() == before


# =========================================================================== run log
def test_log_carries_run_id_plan_hash_why_and_keeper():
    with Sandbox() as sb:
        sb.write(f"{DF}/a.jpg")
        sb.write(f"{UF}/k.jpg")
        sb.write(f"{UF}/1.jpg")
        plan = plan_of([
            act("q", "dup-exact", [mv(f"{DF}/a.jpg", f"{DF}/a.jpg", dst_area=QUAR,
                                      keeper=f"{UF}/k.jpg", why="dup-exact")],
                "duplicate"),
            act("r", "order-fix", [rn(f"{UF}/1.jpg", f"{UF}/001_1.jpg")], "renumber"),
        ], sort=True)
        sb.approve(plan)
        res = _run(sb, plan, {"dup-exact", "order-fix"}, apply=True)
        assert res.ok, res.to_text()
        records = read_log(_log(sb))
        run_rec = [r for r in records if r.get("type") == "run"]
        ops = [r for r in records if r.get("status") == "ok"]
        assert len(run_rec) == 1 and run_rec[0]["run_id"] == res.run_id
        assert run_rec[0]["plan_sha256"] and run_rec[0]["kinds"]
        for rec in ops:
            assert rec["run_id"] == res.run_id and rec["plan_sha256"]
            assert "why" in rec and "keeper" in rec and "role" in rec
        q = [r for r in ops if r["op"] == "move"][0]
        assert q["why"] == "dup-exact" and q["keeper"] == f"{UF}/k.jpg"


def test_limit_can_be_resumed():
    # M12: a rerun skips the ops already logged ok for this plan
    with Sandbox() as sb:
        sb.write_many([f"{UF}/1.jpg", f"{UF}/2.jpg"])
        plan = plan_of([act("a", "order-fix", [rn(f"{UF}/1.jpg", f"{UF}/001_1.jpg")]),
                        act("b", "order-fix", [rn(f"{UF}/2.jpg", f"{UF}/002_2.jpg")])])
        sb.approve(plan)
        assert _run(sb, plan, {"order-fix"}, apply=True, limit=1).ok
        assert sb.exists(f"{UF}/001_1.jpg") and sb.exists(f"{UF}/2.jpg")
        again = _run(sb, plan, {"order-fix"}, apply=True)
        assert again.ok, again.to_text()
        assert any(o.status == "already-applied" for o in again.outcomes)
        assert sb.exists(f"{UF}/002_2.jpg")


def test_confirm_actions_need_approval():
    # B2: severity="confirm" actions do not run unless their id is approved
    with Sandbox() as sb:
        sb.write_many([f"{UF}/1.jpg", f"{UF}/2.jpg"])
        plan = plan_of([
            act("auto", "order-fix", [rn(f"{UF}/1.jpg", f"{UF}/001_1.jpg")]),
            act("need", "order-fix", [rn(f"{UF}/2.jpg", f"{UF}/002_2.jpg")],
                severity="confirm"),
        ])
        sb.approve(plan)
        dry = _run(sb, plan, {"order-fix"}, apply=False)
        assert dry.ok
        need = [o for o in dry.outcomes if o.status == "needs-confirmation"]
        assert len(need) == 1 and need[0].action_id == "need"
        res = _run(sb, plan, {"order-fix"}, apply=True)
        assert res.ok, res.to_text()
        assert sb.exists(f"{UF}/001_1.jpg") and sb.exists(f"{UF}/2.jpg")
        assert not sb.exists(f"{UF}/002_2.jpg")
        assert any(o.action_id == "need" and o.status == "needs-confirmation"
                   for o in res.outcomes)
        # approve the id: the action may run, and the log records the approvals
        path = write_approvals(os.path.join(sb.work, "approved.txt"), ["need"])
        approved = read_approved(path)
        assert approved == {"need"}
        res2 = _run(sb, plan, {"order-fix"}, apply=True, approved=approved)
        assert res2.ok, res2.to_text()
        assert sb.exists(f"{UF}/002_2.jpg")
        run_rec = [r for r in read_log(_log(sb)) if r.get("type") == "run"][-1]
        assert run_rec["approved_actions"] == ["need"]


def test_a_skipped_confirm_batch_blocks_a_later_batch():
    # B2+B3: a later batch must not run while an earlier batch's confirm actions
    # are still unapproved (the review checked the state with them applied)
    with Sandbox() as sb:
        sb.write_many([f"{UF}/1.jpg", f"{UF}/2.jpg"])
        plan = plan_of([
            act("maybe", "order-fix", [rn(f"{UF}/1.jpg", f"{UF}/001_1.jpg")],
                severity="confirm"),
            act("later", "set-merge", [rn(f"{UF}/2.jpg", f"{UF}/002_2.jpg")], "merge"),
        ], sort=True)
        sb.approve(plan)
        res = _run(sb, plan, {"order-fix", "set-merge"}, apply=True)
        assert not res.ok and "approve the confirm actions" in res.error
        assert sb.exists(f"{UF}/1.jpg") and sb.exists(f"{UF}/2.jpg")
        # with the approval the same run goes through
        path = write_approvals(os.path.join(sb.work, "a.txt"), ["maybe"])
        res2 = _run(sb, plan, {"order-fix", "set-merge"}, apply=True,
                    approved=read_approved(path))
        assert res2.ok, res2.to_text()
        assert sb.exists(f"{UF}/001_1.jpg") and sb.exists(f"{UF}/002_2.jpg")


def test_batches_must_be_applied_in_order():
    with Sandbox() as sb:
        sb.write(f"{UF}/x.jpg", b"worse")
        sb.write(f"{DF}/x.jpg", b"better")
        plan = plan_of([
            act("vm", "version-merge",
                [mv(f"{UF}/x.jpg", f"{UF}/x.jpg", dst_area=QUAR,
                    keeper=f"{UF}/001_x.jpg", why="version"),
                 mv(f"{DF}/x.jpg", f"{UF}/x.jpg")], "better version replaces", folder=UF),
            act("sm", "set-merge", [rn(f"{UF}/x.jpg", f"{UF}/001_x.jpg")],
                "renumber", folder=UF),
        ], sort=True)
        sb.approve(plan)
        first = _run(sb, plan, {"set-merge"}, apply=True)
        assert not first.ok and "batch order" in first.error
        assert sb.read(f"{UF}/x.jpg") == b"worse"
        assert _run(sb, plan, {"version-merge"}, apply=True).ok
        second = _run(sb, plan, {"set-merge"}, apply=True)
        assert second.ok, second.to_text()
        assert sb.read(f"{UF}/001_x.jpg") == b"better"


def test_undo_run_and_kinds():
    # M12: undo can reverse one apply run or one kind batch on its own
    with Sandbox() as sb:
        sb.write(f"{DF}/a.jpg", b"dup")
        sb.write(f"{UF}/1.jpg", b"one")
        plan = plan_of([
            act("q", "dup-exact", [mv(f"{DF}/a.jpg", f"{DF}/a.jpg", dst_area=QUAR,
                                      keeper=f"{UF}/001_1.jpg", why="dup-exact")],
                "dup"),
            act("o", "order-fix", [rn(f"{UF}/1.jpg", f"{UF}/001_1.jpg")], "renumber"),
        ], sort=True)
        sb.approve(plan)
        assert _run(sb, plan, {"dup-exact"}, apply=True).ok
        assert _run(sb, plan, {"order-fix"}, apply=True).ok
        run_id = [r for r in read_log(_log(sb)) if r.get("type") == "run"][-1]["run_id"]
        # undo only the order-fix run: the renamed file goes back, the dup stays
        res = undo(sb.cfg, log_path=_log(sb), apply=True, run=run_id)
        assert res.ok, res.to_text()
        assert sb.exists(f"{UF}/1.jpg") and sb.exists(f"{DF}/a.jpg", QUAR)
        assert not sb.exists(f"{UF}/001_1.jpg")
        # undo only the dup-exact kind: the duplicate returns
        res2 = undo(sb.cfg, log_path=_log(sb), apply=True, kinds="dup-exact")
        assert res2.ok, res2.to_text()
        assert sb.exists(f"{DF}/a.jpg") and not sb.exists(f"{DF}/a.jpg", QUAR)


# =========================================================================== config
def test_apply_checks_the_exclude_list_with_a_catalog():
    # M8: a typo in exclude must stop the apply
    with Sandbox() as sb:
        sb.write(f"{UF}/1.jpg")
        plan = plan_of([act("x", "order-fix", [rn(f"{UF}/1.jpg", f"{UF}/001_1.jpg")])])
        sb.approve(plan)
        cat = sb.catalog()
        sb.cfg.exclude = ["CoserA/Typo"]
        res = run_apply(sb.cfg, plan, kinds={"order-fix"}, apply=True,
                        log_path=_log(sb), plan_dir=_plan_dir(sb), catalog=cat)
        assert not res.ok and "match no folder" in res.error
        sb.cfg.exclude = [AI]
        assert run_apply(sb.cfg, plan, kinds={"order-fix"}, apply=True,
                         log_path=_log(sb), plan_dir=_plan_dir(sb), catalog=cat).ok


def test_log_may_not_live_inside_the_library():
    with Sandbox() as sb:
        sb.write(f"{UF}/1.jpg")
        plan = plan_of([act("x", "order-fix", [rn(f"{UF}/1.jpg", f"{UF}/001_1.jpg")])])
        sb.approve(plan)
        res = run_apply(sb.cfg, plan, kinds={"order-fix"}, apply=True,
                        log_path=sb.path("apply_log.jsonl"), plan_dir=_plan_dir(sb))
        assert not res.ok and "log file inside" in res.error
        assert sb.exists(f"{UF}/1.jpg")


def test_inside_roots_understands_windows_form_roots():
    # M1: a Windows-form root configured under WSL still matches the native path
    if os.name == "nt":
        return
    from shashin.config import Config
    cfg = Config(library="C:\\Users\\x\\lib", quarantine="C:\\Users\\x\\quar")
    assert cfg.lib.native == "/mnt/c/Users/x/lib"
    assert applyp._inside_roots(cfg, "/mnt/c/Users/x/lib/apply_log.jsonl") is True
    assert applyp._inside_roots(cfg, "/mnt/c/Users/x/quar/apply_log.jsonl") is True
    assert applyp._inside_roots(cfg, "/tmp/apply_log.jsonl") is False


def test_state_from_disk_sees_the_real_tree():
    with Sandbox() as sb:
        sb.write_many([f"{UF}/1.jpg", f"{DF}/a.jpg"])
        st = State.from_disk(sb.cfg)
        assert st.file_entry(LIB, f"{UF}/1.jpg") is not None
        assert len(list(st.files(LIB))) == 3


# --------------------------------------------------------------------------- commands
def _make_parsers():
    from shashin.commands import apply as apply_cmd
    from shashin.commands import review as review_cmd
    from shashin.commands import undo as undo_cmd
    ap = argparse.ArgumentParser(prog="shashin")
    sub = ap.add_subparsers(dest="command")
    review_cmd.add_parser(sub)
    apply_cmd.add_parser(sub)
    undo_cmd.add_parser(sub)
    return ap


def _capture(func, cfg, args):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = func(cfg, args)
    return rc, buf.getvalue()


def _simple_reviewable_plan():
    return plan_of([act("ren", "order-fix",
                        [rn(f"{UF}/1.jpg", f"{UF}/001_1.jpg"),
                         rn(f"{UF}/2.jpg", f"{UF}/002_2.jpg")], "renumber")])


def test_review_command_handles_builder_order_dicts():
    # M3 at the command level: plan.builder writes meta.order as a dict per folder
    with Sandbox() as sb:
        sb.write_many([f"{UF}/1.jpg", f"{UF}/2.jpg"])
        sb.catalog().save(Catalog.default_path(sb.cfg))
        reverse = [rn(f"{UF}/2.jpg", f"{UF}/001_2.jpg"),
                   rn(f"{UF}/1.jpg", f"{UF}/002_1.jpg")]
        plan = plan_of([act("o", "order-fix", reverse, "renumber", folder=UF)])
        plan.meta = {"order": {UF: {"decision": "gated", "series": []}}}
        plan.save(_plan_dir(sb))
        ap = _make_parsers()
        args = ap.parse_args(["review", "--plan", _plan_dir(sb)])
        rc, text = _capture(args.func, sb.cfg, args)
        assert rc == 1 and "[FAIL] 9.order" in text
        # a kept folder with a dict decision is not misread as a renumber
        plan2 = plan_of([])
        plan2.meta = {"order": {UF: {"decision": "keep", "series": []}}}
        plan2.save(_plan_dir(sb))
        args = ap.parse_args(["review", "--plan", _plan_dir(sb)])
        rc2, text2 = _capture(args.func, sb.cfg, args)
        assert rc2 == 0, text2
        assert "[PASS] 9.order" in text2


def test_commands_review_write_apply_undo():
    with Sandbox() as sb:
        sb.write_many([f"{UF}/1.jpg", f"{UF}/2.jpg"])
        sb.catalog().save(Catalog.default_path(sb.cfg))
        plan = _simple_reviewable_plan()
        plan.meta = {"order": {UF: "renumber"}}
        plan.save(_plan_dir(sb))
        ap = _make_parsers()
        log = _log(sb)
        # review (read-only) and review --write (saves the report with a plan hash)
        args = ap.parse_args(["review", "--plan", _plan_dir(sb)])
        rc, text = _capture(args.func, sb.cfg, args)
        assert rc == 0, text and ""
        assert not os.path.exists(os.path.join(_plan_dir(sb), "review_report.json"))
        args = ap.parse_args(["review", "--plan", _plan_dir(sb), "--write"])
        rc, _text = _capture(args.func, sb.cfg, args)
        assert rc == 0
        with open(os.path.join(_plan_dir(sb), "review_report.json"), encoding="utf-8") as f:
            doc = json.load(f)
        assert doc["plan_sha256"]
        # apply: dry run by default, then --apply with --kinds
        before = sb.files()
        args = ap.parse_args(["apply", "--plan", _plan_dir(sb)])
        rc, _t = _capture(args.func, sb.cfg, args)
        assert rc == 0 and sb.files() == before and not os.path.exists(log)
        args = ap.parse_args(["apply", "--plan", _plan_dir(sb), "--apply"])
        rc, _t = _capture(args.func, sb.cfg, args)
        assert rc == 2 and sb.files() == before
        args = ap.parse_args(["apply", "--plan", _plan_dir(sb), "--apply",
                              "--kinds", "order-fix"])
        rc, text = _capture(args.func, sb.cfg, args)
        assert rc == 0, text
        assert sb.exists(f"{UF}/001_1.jpg")
        # undo: dry run by default, then --apply
        before_undo = sb.files()
        args = ap.parse_args(["undo", "--log", log])
        rc, _t = _capture(args.func, sb.cfg, args)
        assert rc == 0 and sb.files() == before_undo
        args = ap.parse_args(["undo", "--log", log, "--apply"])
        rc, text = _capture(args.func, sb.cfg, args)
        assert rc == 0, text
        assert sb.exists(f"{UF}/1.jpg") and not sb.exists(f"{UF}/001_1.jpg")


def test_review_command_fails_when_nothing_was_verified():
    # M9: no catalog -> required invariants are n/a -> non-zero exit
    with Sandbox() as sb:
        sb.write(f"{UF}/1.jpg")
        plan = plan_of([act("x", "order-fix", [rn(f"{UF}/1.jpg", f"{UF}/001_1.jpg")])])
        plan.save(_plan_dir(sb))
        ap = _make_parsers()
        args = ap.parse_args(["review", "--plan", _plan_dir(sb)])
        rc, text = _capture(args.func, sb.cfg, args)
        assert rc == 1 and "not verified" in text


def test_apply_command_refuses_without_a_review_report():
    with Sandbox() as sb:
        sb.write(f"{UF}/1.jpg")
        plan = _simple_reviewable_plan()
        plan.save(_plan_dir(sb))
        ap = _make_parsers()
        args = ap.parse_args(["apply", "--plan", _plan_dir(sb), "--apply",
                              "--kinds", "order-fix"])
        rc, text = _capture(args.func, sb.cfg, args)
        assert rc == 2 and "review gate" in text
        assert sb.exists(f"{UF}/1.jpg")


def test_apply_command_accepts_and_approved_file():
    with Sandbox() as sb:
        sb.write_many([f"{UF}/1.jpg", f"{UF}/2.jpg"])
        plan = plan_of([
            act("auto", "order-fix", [rn(f"{UF}/1.jpg", f"{UF}/001_1.jpg")]),
            act("need", "order-fix", [rn(f"{UF}/2.jpg", f"{UF}/002_2.jpg")],
                severity="confirm"),
        ])
        write_ok_report(_plan_dir(sb), plan, ok=False, failed=["10.names"])
        approved_path = write_approvals(os.path.join(sb.work, "ap.txt"), ["need"])
        ap = _make_parsers()
        args = ap.parse_args(["apply", "--plan", _plan_dir(sb), "--apply",
                              "--kinds", "order-fix", "--accept", "10.names",
                              "--approved", approved_path])
        rc, text = _capture(args.func, sb.cfg, args)
        assert rc == 0, text
        assert sb.exists(f"{UF}/001_1.jpg") and sb.exists(f"{UF}/002_2.jpg")
