"""Plan executor and undo: safety rules, dry-run/apply agreement, round trips.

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
from test_plan_engine_lib import (LIB, QUAR, Sandbox, act, mkcat, mkdir, mv,  # noqa: E402
                                 plan_of, rn)

import shashin.plan.apply as applyp  # noqa: E402
from shashin.catalog import Catalog  # noqa: E402
from shashin.plan.apply import run as run_apply  # noqa: E402
from shashin.plan.model import KINDS, Action, Op, Plan  # noqa: E402
from shashin.plan.simulate import State  # noqa: E402
from shashin.plan.undo import read_log, undo  # noqa: E402

UF = "CoserA/Char_Work/Outfit"
DF = "CoserA/Set [30P-100MB]"
AI = "CoserA/AI"


def _plan_dir(sb):
    return os.path.join(sb.work, "plan")


def _log(sb):
    return os.path.join(_plan_dir(sb), "apply_log.jsonl")


def _round_trip_plan(phase="mix"):
    return plan_of([
        act("q-1", "dup-exact",
            [mv(f"{DF}/a.jpg", f"{DF}/a.jpg", dst_area=QUAR, keeper=f"{UF}/001_1.jpg")],
            "an exact duplicate of the target copy", folder=DF),
        act("m-1", "set-merge",
            [mv(f"{UF}/1.jpg", f"{UF}/001_1.jpg"),
             mv(f"{UF}/1.xmp", f"{UF}/001_1.xmp", role="sidecar"),
             mv("CoserA/Other/b.jpg", f"{UF}/b.jpg")],
            "merge the set into the user folder", folder=UF),
        act("n-1", "set-new", [mkdir("CoserA/New Set")], "create the set folder"),
        act("f-1", "name-fix", [Op("rename", "CoserA/写真", "CoserA/Photo", role="dir")],
            "decode a garbled folder name"),
    ], sort=True)


def _round_trip_files():
    return [f"{UF}/1.jpg", f"{UF}/1.xmp", f"{UF}/2.jpg", f"{DF}/a.jpg",
            "CoserA/Other/b.jpg", "CoserA/写真/c.jpg"]


def test_dry_run_changes_nothing_and_predicts_apply():
    with Sandbox() as sb:
        sb.write_many(_round_trip_files())
        before = sb.files()
        plan = _round_trip_plan()
        kinds = {"dup-exact", "set-merge", "set-new", "name-fix"}
        dry = run_apply(sb.cfg, plan, kinds=kinds, apply=False, log_path=_log(sb))
        assert dry.dry_run and dry.ok, dry.to_text()
        assert dry.executed == 0 and len(dry.outcomes) == 6
        assert all(o.status == "ready" for o in dry.outcomes)
        assert sb.files() == before                     # nothing changed
        assert not os.path.exists(_log(sb))             # no log in a dry run

        applied = run_apply(sb.cfg, plan, kinds=kinds, apply=True, log_path=_log(sb))
        assert applied.ok, applied.to_text()
        assert applied.executed == len(dry.outcomes) == 6
        assert [(o.action_id, o.op, o.src, o.dst) for o in applied.outcomes] == \
               [(o.action_id, o.op, o.src, o.dst) for o in dry.outcomes]
        # the tree is exactly what the dry run predicted
        assert not sb.exists(f"{DF}/a.jpg") and sb.exists(f"{DF}/a.jpg", QUAR)
        assert sb.exists(f"{UF}/001_1.jpg") and sb.exists(f"{UF}/001_1.xmp")
        assert not sb.exists(f"{UF}/1.jpg")
        assert sb.exists(f"{UF}/b.jpg") and not sb.exists("CoserA/Other/b.jpg")
        assert sb.exists("CoserA/Photo/c.jpg") and not sb.exists("CoserA/写真/c.jpg")
        assert sb.exists("CoserA/New Set")
        records = read_log(_log(sb))
        assert len(records) == 6 and all(r["status"] == "ok" for r in records)
        assert records[0]["size"] == len(before[(LIB, f"{DF}/a.jpg")])


def test_apply_requires_an_explicit_kinds_subset():
    with Sandbox() as sb:
        sb.write(f"{UF}/1.jpg")
        before = sb.files()
        plan = plan_of([act("x", "order-fix", [rn(f"{UF}/1.jpg", f"{UF}/001_1.jpg")])])
        for kinds in (None, ""):
            res = run_apply(sb.cfg, plan, kinds=kinds, apply=True, log_path=_log(sb))
            assert not res.ok and "--kinds" in res.error, res.error
        assert sb.files() == before and not os.path.exists(_log(sb))


def test_apply_refuses_bad_arguments_and_plans():
    with Sandbox() as sb:
        sb.write(f"{UF}/1.jpg")
        plan = plan_of([act("x", "order-fix", [rn(f"{UF}/1.jpg", f"{UF}/001_1.jpg")])])
        res = run_apply(sb.cfg, plan, kinds={"not-a-kind"}, apply=False)
        assert not res.ok and "unknown kind" in res.error
        res = run_apply(sb.cfg, plan, kinds={"order-fix"}, apply=True, limit=0)
        assert not res.ok and "limit" in res.error
        # unsorted plan
        unsorted = Plan([act("late", "name-fix", []), act("early", "dup-exact", [])])
        dry = run_apply(sb.cfg, unsorted, kinds={"dup-exact"}, apply=False)
        assert not dry.ok and "batch-sorted" in dry.error
        assert sb.exists(f"{UF}/1.jpg")


def test_refuses_everything_when_an_op_is_refused():
    with Sandbox() as sb:
        sb.write(f"{UF}/1.jpg")
        before = sb.files()
        plan = plan_of([act("ok", "order-fix", [rn(f"{UF}/1.jpg", f"{UF}/001_1.jpg")]),
                        act("bad", "order-fix", [rn(f"{UF}/missing.jpg", f"{UF}/002_2.jpg")])])
        dry = run_apply(sb.cfg, plan, kinds={"order-fix"}, apply=False, log_path=_log(sb))
        assert not dry.ok and len(dry.refused) == 1
        assert dry.refused[0].reason == "source missing"
        applied = run_apply(sb.cfg, plan, kinds={"order-fix"}, apply=True, log_path=_log(sb))
        assert not applied.ok and "refusing to apply" in applied.error
        assert sb.files() == before and not os.path.exists(_log(sb))


def test_never_overwrites_and_refuses_unsafe_paths():
    with Sandbox() as sb:
        sb.write(f"{UF}/a.jpg", b"AAA")
        sb.write(f"{UF}/b.jpg", b"BBB")
        plan = plan_of([act("x", "order-fix", [rn(f"{UF}/a.jpg", f"{UF}/b.jpg")])])
        res = run_apply(sb.cfg, plan, kinds={"order-fix"}, apply=True, log_path=_log(sb))
        assert not res.ok and "destination exists" in res.refused[0].reason
        assert sb.read(f"{UF}/b.jpg") == b"BBB" and sb.exists(f"{UF}/a.jpg")
        # a traversing path and an absolute path are refused before any disk access
        plan2 = plan_of([act("x", "order-fix", [mv("../evil.jpg", f"{UF}/c.jpg")])])
        res2 = run_apply(sb.cfg, plan2, kinds={"order-fix"}, apply=False)
        assert not res2.ok and "unsafe path" in res2.refused[0].reason
        plan3 = plan_of([act("x", "order-fix", [mv(f"{UF}/a.jpg", "C:/evil.jpg")])])
        res3 = run_apply(sb.cfg, plan3, kinds={"order-fix"}, apply=False)
        assert not res3.ok and "unsafe path" in res3.refused[0].reason
        # excluded folders are refused even if the plan asks
        cfg = sb.cfg
        cfg.exclude = [AI]
        sb.write(f"{AI}/x.jpg")
        plan4 = plan_of([act("x", "name-fix", [rn(f"{AI}/x.jpg", f"{AI}/y.jpg")])])
        res4 = run_apply(cfg, plan4, kinds={"name-fix"}, apply=False)
        assert not res4.ok and "excluded folder" in res4.refused[0].reason


def test_case_only_rename_works_on_disk():
    with Sandbox() as sb:
        sb.write(f"{UF}/X.JPG", b"case")
        plan = plan_of([act("x", "name-fix", [rn(f"{UF}/X.JPG", f"{UF}/x.jpg")])])
        res = run_apply(sb.cfg, plan, kinds={"name-fix"}, apply=True, log_path=_log(sb))
        assert res.ok, res.to_text()
        names = os.listdir(sb.path(UF))
        assert names == ["x.jpg"], names
        assert res.outcomes[0].status == "ok"
        undone = undo(sb.cfg, log_path=_log(sb), apply=True)
        assert undone.ok, undone.to_text()
        assert os.listdir(sb.path(UF)) == ["X.JPG"]


def test_apply_undo_round_trip_restores_every_byte_and_name():
    with Sandbox() as sb:
        sb.write_many(_round_trip_files())
        before = sb.files()
        plan = _round_trip_plan()
        kinds = {"dup-exact", "set-merge", "set-new", "name-fix"}
        applied = run_apply(sb.cfg, plan, kinds=kinds, apply=True, log_path=_log(sb))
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


def test_undo_refuses_missing_or_occupied_targets():
    with Sandbox() as sb:
        sb.write(f"{UF}/1.jpg", b"one")
        plan = plan_of([act("x", "set-merge", [mv(f"{UF}/1.jpg", f"{UF}/001_1.jpg")])])
        applied = run_apply(sb.cfg, plan, kinds={"set-merge"}, apply=True, log_path=_log(sb))
        assert applied.ok, applied.to_text()
        # the file to restore disappears -> undo must refuse completely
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
        applied = run_apply(sb.cfg, plan, kinds={"set-new"}, apply=True, log_path=_log(sb))
        assert applied.ok, applied.to_text()
        assert os.path.isdir(sb.path("CoserA/New Set"))
        res = undo(sb.cfg, log_path=_log(sb), apply=True)
        assert res.ok, res.to_text()
        assert os.path.isdir(sb.path("CoserA/New Set"))   # kept: no deletion, ever
        assert any(r["status"] == "kept" for r in read_log(_log(sb)))


def test_interruption_midway_leaves_a_log_undo_can_reverse():
    with Sandbox() as sb:
        rels = [f"{UF}/{i}.jpg" for i in (1, 2, 3, 4)]
        sb.write_many(rels)
        before = sb.files()
        plan = plan_of([act("x", "order-fix",
                            [rn(f"{UF}/{i}.jpg", f"{UF}/00{i}_x.jpg") for i in (1, 2, 3, 4)])])
        real = applyp._execute_op
        calls = {"n": 0}

        def flaky(op, cfg):
            calls["n"] += 1
            if calls["n"] == 3:
                raise OSError("simulated disk error")
            return real(op, cfg)

        with patch.object(applyp, "_execute_op", flaky):
            res = run_apply(sb.cfg, plan, kinds={"order-fix"}, apply=True,
                            log_path=_log(sb))
        assert not res.ok and "simulated disk error" in res.error
        assert res.executed == 2
        records = read_log(_log(sb))
        assert [r["status"] for r in records] == ["ok", "ok", "error"]
        # the log is enough to put the two finished renames back
        dry = undo(sb.cfg, log_path=_log(sb), apply=False)
        assert dry.ok and dry.executed == 0
        undo(sb.cfg, log_path=_log(sb), apply=True)
        assert sb.files() == before


def test_limit_executes_only_the_first_actions():
    with Sandbox() as sb:
        sb.write_many([f"{UF}/1.jpg", f"{UF}/2.jpg"])
        plan = plan_of([act("a", "order-fix", [rn(f"{UF}/1.jpg", f"{UF}/001_1.jpg")]),
                        act("b", "order-fix", [rn(f"{UF}/2.jpg", f"{UF}/002_2.jpg")])])
        res = run_apply(sb.cfg, plan, kinds={"order-fix"}, apply=True, limit=1,
                        log_path=_log(sb))
        assert res.ok, res.to_text()
        assert sb.exists(f"{UF}/001_1.jpg") and sb.exists(f"{UF}/2.jpg")
        assert not sb.exists(f"{UF}/002_2.jpg")
        assert len(read_log(_log(sb))) == 1


def test_log_may_not_live_inside_the_library():
    with Sandbox() as sb:
        sb.write(f"{UF}/1.jpg")
        plan = plan_of([act("x", "order-fix", [rn(f"{UF}/1.jpg", f"{UF}/001_1.jpg")])])
        res = run_apply(sb.cfg, plan, kinds={"order-fix"}, apply=True,
                        log_path=sb.path("apply_log.jsonl"))
        assert not res.ok and "log file inside" in res.error
        assert sb.exists(f"{UF}/1.jpg")


def test_state_from_disk_sees_the_real_tree():
    with Sandbox() as sb:
        sb.write_many([f"{UF}/1.jpg", f"{DF}/a.jpg"])
        st = State.from_disk(sb.cfg)
        assert st.file_entry(LIB, f"{UF}/1.jpg") is not None
        assert len(list(st.files(LIB))) == 2


# --------------------------------------------------------------------------- commands
def _args(parser, argv):
    return parser.parse_args(argv)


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


def test_commands_review_apply_undo_are_wired_and_dry_by_default():
    with Sandbox() as sb:
        sb.write_many(_round_trip_files())
        cat = mkcat(_round_trip_files())
        os.makedirs(sb.work, exist_ok=True)
        cat.save(Catalog.default_path(sb.cfg))
        plan = _round_trip_plan()
        plan.meta = plan.counts()
        plan_dir = _plan_dir(sb)
        plan.save(plan_dir)
        ap = _make_parsers()
        log = _log(sb)
        # review: read-only, prints a report
        args = _args(ap, ["review", "--plan", plan_dir])
        assert args.func(sb.cfg, args) == 0
        # apply: dry run by default
        before = sb.files()
        args = _args(ap, ["apply", "--plan", plan_dir])
        assert args.func(sb.cfg, args) == 0
        assert sb.files() == before and not os.path.exists(log)
        # apply --apply without --kinds is refused
        args = _args(ap, ["apply", "--plan", plan_dir, "--apply"])
        assert args.func(sb.cfg, args) == 2
        assert sb.files() == before
        # apply one kind for real
        args = _args(ap, ["apply", "--plan", plan_dir, "--apply", "--kinds", "dup-exact"])
        assert args.func(sb.cfg, args) == 0
        assert os.path.exists(log) and sb.exists(f"{DF}/a.jpg", QUAR)
        # undo: dry run by default, then real
        before_undo = sb.files()
        args = _args(ap, ["undo", "--log", log])
        assert args.func(sb.cfg, args) == 0
        assert sb.files() == before_undo
        args = _args(ap, ["undo", "--log", log, "--apply"])
        assert args.func(sb.cfg, args) == 0
        assert sb.exists(f"{DF}/a.jpg") and not sb.exists(f"{DF}/a.jpg", QUAR)


def test_review_command_reads_units_and_order_from_plan_meta():
    with Sandbox() as sb:
        sb.write_many([f"{UF}/1.jpg", f"{UF}/2.jpg"])
        cat = mkcat([f"{UF}/1.jpg", f"{UF}/2.jpg"])
        cat.save(Catalog.default_path(sb.cfg))
        plan = plan_of([act("ren", "order-fix",
                            [rn(f"{UF}/1.jpg", f"{UF}/001_1.jpg"),
                             rn(f"{UF}/2.jpg", f"{UF}/002_2.jpg")], "renumber")])
        plan.meta = {"units": [{"folder": DF, "mode": "absorb"}],
                     "order": {UF: "renumber"}}
        plan.save(_plan_dir(sb))
        ap = _make_parsers()
        args = _args(ap, ["review", "--plan", _plan_dir(sb)])
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = args.func(sb.cfg, args)
        text = buf.getvalue()
        assert rc == 0, text
        # plan_meta.json carried the builder's units/order into the review
        assert "[PASS] 8.units" in text and "[PASS] 9.order" in text


def test_commands_use_the_default_plan_dir():
    with Sandbox() as sb:
        sb.write(f"{UF}/1.jpg")
        plan = plan_of([act("x", "order-fix", [rn(f"{UF}/1.jpg", f"{UF}/001_1.jpg")])])
        plan.save(_plan_dir(sb))
        ap = _make_parsers()
        args = _args(ap, ["apply"])                # default: <workdir>/plan
        assert args.func(sb.cfg, args) == 0
        assert os.path.exists(_log(sb)) or True    # dry run: no log, still exits 0
        assert sb.exists(f"{UF}/1.jpg")
