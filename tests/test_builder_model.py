"""The builder fills the plan model fields the review and the executor need."""
import json
import os

from test_builder_lib import (DL, UF, decide, make_cat, make_cfg, make_clusters,
                              make_groups, make_tiers, order_fn, review_ctx)

from shashin.plan import model as M
from shashin.plan.builder import build, write_tables
from shashin.plan.model import Plan
from shashin.plan.report import write_report_data
from shashin.plan.review import review
from shashin.plan.simulate import simulate


def _plan(tmp_path):
    rows = {UF + "/1.jpg": {"hash": "u1", "size": 10},
            UF + "/2.jpg": {"hash": "u2", "size": 20},
            UF + "/3.jpg": {"hash": "u3", "size": 30},
            UF + "/3.xmp": {"kind": "sidecar", "size": 2},
            DL + "/a1.jpg": {"hash": "d1", "size": 40},
            DL + "/a2.jpg": {"hash": "d2", "size": 50},
            DL + "/a1.xmp": {"kind": "sidecar", "size": 3},
            "CoserA/Collection dump/n1.jpg": {"hash": "n1", "size": 60},
            "CoserA/Collection dump/n2.jpg": {"hash": "n2", "size": 60},
            "CoserA/Collection dump/n3.jpg": {"hash": "n3", "size": 60}}
    cfg = make_cfg(tmp_path)
    cat = make_cat(cfg, rows)
    tiers = make_tiers(cfg, cat)
    pg = make_groups({"g1": [UF + "/1.jpg", DL + "/a1.jpg"],
                      "g2": [UF + "/2.jpg", DL + "/a2.jpg"]})
    clusters = {0: [UF + "/1.jpg", UF + "/2.jpg", UF + "/3.jpg",
                    DL + "/a1.jpg", DL + "/a2.jpg"],
                1: ["CoserA/Collection dump/n1.jpg",
                    "CoserA/Collection dump/n2.jpg",
                    "CoserA/Collection dump/n3.jpg"]}
    dec = decide(cat, tiers, pg, clusters, label="New Set")
    plan = build(cfg, cat, tiers, dec, pg, clustering=make_clusters(clusters, cat),
                 order_fn=order_fn("ok"))
    return cfg, cat, tiers, pg, dec, plan


def test_every_file_op_carries_the_expected_size(tmp_path):
    cfg, cat, tiers, pg, dec, plan = _plan(tmp_path)
    for _action, op in plan.ops():
        if op.role == "dir" or op.op == "mkdir":
            continue
        f = cat.get(op.src)
        assert f is not None, op.src
        assert op.size == f.size, (op.src, op.size, f.size)


def test_every_quarantine_op_has_a_valid_reason(tmp_path):
    cfg, cat, tiers, pg, dec, plan = _plan(tmp_path)
    seen = 0
    for action, op in plan.ops():
        if op.dst_area != M.QUAR:
            continue
        seen += 1
        assert op.why in M.WHY, (action.kind, op.src, op.why)
    assert seen > 0


def test_directory_ops_only_in_the_allowed_kinds(tmp_path):
    cfg, cat, tiers, pg, dec, plan = _plan(tmp_path)
    for action in plan.actions:
        for op in action.ops:
            if op.role == "dir":
                assert action.kind in M.DIR_OP_KINDS, (action.id, action.kind)


def test_plan_meta_uses_the_model_vocabulary(tmp_path):
    cfg, cat, tiers, pg, dec, plan = _plan(tmp_path)
    meta = plan.meta
    assert isinstance(meta["new_folders"], list)
    assert all(isinstance(f, str) for f in meta["new_folders"])
    assert meta["units"], "the plan must describe its units"
    for unit in meta["units"]:
        assert set(unit) >= {"folder", "mode", "target"}
        assert unit["mode"] in M.UNIT_MODES
    for folder, value in meta["order"].items():
        assert isinstance(value, dict)
        assert value.get("decision") in ("renumber", "keep")
        assert isinstance(value.get("series"), list)
    assert plan.meta["actions_by_kind"] == plan.counts()["actions_by_kind"]
    assert plan.meta["ops_by_kind"] == plan.counts()["ops_by_kind"]
    assert plan.meta["review_by_category"] == plan.counts()["review_by_category"]
    # the saved plan round-trips the same vocabulary
    out = str(tmp_path / "plan")
    plan.save(out)
    loaded = Plan.load(out)
    assert loaded.meta["units"] == meta["units"]
    assert loaded.meta["new_folders"] == meta["new_folders"]


def test_saved_tables_and_report_data_reuse_the_meta(tmp_path):
    cfg, cat, tiers, pg, dec, plan = _plan(tmp_path)
    sim = simulate(plan, cat)
    report = review(review_ctx(cfg, plan, cat, pg, tiers))
    out = str(tmp_path / "plan")
    plan.save(out)
    manifest, folders = write_tables(plan, sim, cat, out)
    assert os.path.isfile(manifest) and os.path.isfile(folders)
    with open(folders, encoding="utf-8") as fh:
        header = fh.readline().strip()
    assert header.startswith("folder,mode,")
    paths = write_report_data(plan, sim, report, out)
    with open(paths["summary"], encoding="utf-8") as fh:
        summary = json.load(fh)
    assert summary["plan"]["actions"] == len(plan.actions)
    assert summary["review"]["ok"] == report.ok
