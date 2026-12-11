"""Plan builder: duplicates, sidecars, renumbering, replacement, collisions, summary."""
import json
import os

from test_builder_lib import (CO, DL, UF, decide, make_cat, make_cfg,
                              make_clusters, make_groups, make_tiers, order_fn,
                              review_ctx)

from shashin.plan.builder import build, write_tables
from shashin.plan.model import KINDS, Plan
from shashin.plan.report import write_report_data
from shashin.plan.review import review
from shashin.plan.simulate import simulate


def _run(tmp_path, rows, groups=None, clusters=None, order="ok", **kwargs):
    cfg = make_cfg(tmp_path)
    cat = make_cat(cfg, rows)
    tiers = make_tiers(cfg, cat)
    pg = make_groups(groups or {})
    dec = decide(cat, tiers, pg, clusters or {}, label=kwargs.pop("label", None))
    plan = build(cfg, cat, tiers, dec, pg,
                 clustering=make_clusters(clusters or {}, cat),
                 order_fn=order_fn(order), **kwargs)
    return cfg, cat, tiers, pg, dec, plan


def test_dup_exact_and_version_merge_ops(tmp_path):
    rows = {UF + "/1.jpg": {"hash": "x"}, UF + "/2.jpg": {"hash": "y"},
            DL + "/a1.jpg": {"hash": "x"}, DL + "/a2.jpg": {"hash": "z"}}
    groups = {"g1": [UF + "/1.jpg", DL + "/a1.jpg"],
              "g2": [UF + "/2.jpg", DL + "/a2.jpg"]}
    clusters = {0: [UF + "/1.jpg", UF + "/2.jpg", DL + "/a1.jpg", DL + "/a2.jpg"]}
    cfg, cat, tiers, pg, dec, plan = _run(tmp_path, rows, groups, clusters)
    exact = [a for a in plan.actions if a.kind == "dup-exact"]
    version = [a for a in plan.actions if a.kind == "version-merge"]
    assert len(exact) == 1 and len(version) == 1
    op = exact[0].ops[0]
    assert op.dst_area == "quar" and op.dst == op.src
    assert op.keeper == UF + "/001_1.jpg"          # the final path of the kept version
    assert version[0].ops[0].keeper == UF + "/002_2.jpg"
    sim = simulate(plan, cat)
    assert not sim.refused


def test_sidecar_follows_media_into_a_renumbered_target(tmp_path):
    rows = {UF + "/1.jpg": {"hash": "u1"}, UF + "/2.jpg": {"hash": "u2"},
            UF + "/3.jpg": {"hash": "u3"},
            DL + "/a.jpg": {"hash": "d1"}, DL + "/a.xmp": {"kind": "sidecar"}}
    groups = {"g1": [DL + "/a.jpg", UF + "/1.jpg"]}
    clusters = {0: [UF + "/1.jpg", UF + "/2.jpg", UF + "/3.jpg", DL + "/a.jpg"]}
    cfg, cat, tiers, pg, dec, plan = _run(tmp_path, rows, groups, clusters)
    sim = simulate(plan, cat)
    assert not sim.refused
    assert sim.final_of(DL + "/a.xmp") == ("lib", UF + "/001_1.xmp")
    assert sim.final_of(DL + "/a.jpg") == ("lib", UF + "/001_1.jpg")
    assert review(review_ctx(cfg, plan, cat, pg, tiers)).check("4.sidecars").status == "pass"


def test_merge_renumbers_1_to_n_with_series_blocks(tmp_path):
    rows = {UF + "/a1.jpg": {"hash": "1"}, UF + "/a2.jpg": {"hash": "2"},
            UF + "/a3.jpg": {"hash": "3"},
            "CoserA/Set One [8P-10MB]/s1.jpg": {"hash": "4"},
            "CoserA/Set One [8P-10MB]/s2.jpg": {"hash": "5"},
            "CoserA/Set Two [8P-10MB]/t1.jpg": {"hash": "6"}}
    clusters = {0: [UF + "/a1.jpg", UF + "/a2.jpg", UF + "/a3.jpg",
                    "CoserA/Set One [8P-10MB]/s1.jpg",
                    "CoserA/Set One [8P-10MB]/s2.jpg",
                    "CoserA/Set Two [8P-10MB]/t1.jpg"]}
    cfg, cat, tiers, pg, dec, plan = _run(tmp_path, rows, clusters=clusters, order="review")
    sim = simulate(plan, cat)
    final = {src: sim.final_of(src)[1] for src in rows}
    assert sorted(os.path.basename(final[r]) for r in rows) == [
        f"{i:03d}_{P}" for i, P in enumerate(
            ["a1.jpg", "a2.jpg", "a3.jpg", "s1.jpg", "s2.jpg", "t1.jpg"], 1)]
    # each source folder is one contiguous block
    one = [final["CoserA/Set One [8P-10MB]/s1.jpg"],
           final["CoserA/Set One [8P-10MB]/s2.jpg"]]
    two = [final["CoserA/Set Two [8P-10MB]/t1.jpg"]]
    assert one == [UF + "/004_s1.jpg", UF + "/005_s2.jpg"]
    assert two == [UF + "/006_t1.jpg"]
    assert plan.meta["order"][UF]["decision"] == "keep"


def test_replace_takes_the_replaced_copy_stem(tmp_path):
    rows = {UF + "/1.jpg": {"hash": "u1"}, UF + "/2.jpg": {"hash": "u2"},
            UF + "/3.jpg": {"hash": "u3"},
            DL + "/better.jpg": {"hash": "b1"}}
    groups = {"g1": [DL + "/better.jpg", UF + "/1.jpg"]}
    clusters = {0: [UF + "/1.jpg", UF + "/2.jpg", UF + "/3.jpg", DL + "/better.jpg"]}
    cfg, cat, tiers, pg, dec, plan = _run(tmp_path, rows, groups, clusters)
    sim = simulate(plan, cat)
    assert not sim.refused
    final = sim.final_of(DL + "/better.jpg")
    assert final == ("lib", UF + "/001_1.jpg")     # the stem of the copy it replaced
    assert sim.final_of(UF + "/1.jpg")[0] == "quar"


def test_genuine_collision_is_confirmed_and_adds_no_suffix(tmp_path):
    rows = {DL + "/garbled.jpg": {"hash": "g"}, DL + "/taken.jpg": {"hash": "t"}}
    cfg = make_cfg(tmp_path)
    cat = make_cat(cfg, rows)
    tiers = make_tiers(cfg, cat)
    pg = make_groups({})
    dec = decide(cat, tiers, pg, {})
    names = [{"path": DL + "/garbled.jpg", "kind": "file", "component": "garbled.jpg",
              "decoded": "taken.jpg", "method": "cp437", "confidence": "high",
              "sibling_conflict": ""}]
    plan = build(cfg, cat, tiers, dec, pg, names=names, order_fn=order_fn())
    assert [r.category for r in plan.review].count("name-collision") == 1
    for action in plan.actions:
        for op in action.ops:
            assert "__dup" not in op.dst and "(1)" not in op.dst
    sim = simulate(plan, cat)
    assert not sim.refused
    assert sim.final_of(DL + "/garbled.jpg") == ("lib", DL + "/garbled.jpg")


def test_order_fix_renumbers_an_untouched_folder(tmp_path):
    rows = {f"CoserA/Fixed Outfit/{n}.jpg": {"hash": n} for n in ("1", "2", "10")}
    cfg = make_cfg(tmp_path)
    cat = make_cat(cfg, rows)
    tiers = make_tiers(cfg, cat)
    pg = make_groups({})
    dec = decide(cat, tiers, pg, {})
    fixed = ["2.jpg", "10.jpg", "1.jpg"]

    def fn(names, meta):
        return {"order": list(fixed), "decision": "fix", "series": [], "decisions": [],
                "notes": [], "has_prefix": False, "index": {}}

    plan = build(cfg, cat, tiers, dec, pg, order_fn=fn)
    assert [a.kind for a in plan.actions] == ["order-fix"]
    sim = simulate(plan, cat)
    assert not sim.refused
    final = [sim.final_of(f"CoserA/Fixed Outfit/{n}.jpg")[1] for n in ("2", "10", "1")]
    assert final == ["CoserA/Fixed Outfit/001_2.jpg", "CoserA/Fixed Outfit/002_10.jpg",
                     "CoserA/Fixed Outfit/003_1.jpg"]
    assert plan.meta["order"]["CoserA/Fixed Outfit"]["decision"] == "renumber"


def test_summary_and_tables_are_consistent(tmp_path):
    rows = {UF + "/1.jpg": {"hash": "x", "size": 10}, UF + "/2.jpg": {"hash": "y", "size": 20},
            DL + "/a1.jpg": {"hash": "x", "size": 10}}
    groups = {"g1": [UF + "/1.jpg", DL + "/a1.jpg"]}
    clusters = {0: [UF + "/1.jpg", UF + "/2.jpg", DL + "/a1.jpg"]}
    cfg, cat, tiers, pg, dec, plan = _run(tmp_path, rows, groups, clusters)
    sim = simulate(plan, cat)
    out = str(tmp_path / "plan")
    plan.save(out)
    loaded = Plan.load(out)
    assert loaded.counts() == plan.counts()
    assert len(loaded.actions) == len(plan.actions)
    meta = plan.meta
    assert meta["actions_by_kind"] == plan.counts()["actions_by_kind"]
    assert meta["ops_by_kind"] == plan.counts()["ops_by_kind"]
    assert meta["review_by_category"] == plan.counts()["review_by_category"]
    summary = meta["summary"]
    for kind, row in summary["per_kind"].items():
        assert row["actions"] == len([a for a in plan.actions if a.kind == kind])
    assert sum(r["ops"] for r in summary["per_kind"].values()) == \
        sum(len(a.ops) for a in plan.actions)
    assert summary["quarantine_bytes"] == 10
    manifest, folders = write_tables(plan, sim, cat, out)
    assert os.path.isfile(manifest) and os.path.isfile(folders)
    with open(manifest, encoding="utf-8") as fh:
        head = fh.readline().strip()
    assert head == "orig_rel,final_area,final_rel,kind,reason,group,keeper"
    report = review(review_ctx(cfg, plan, cat, pg, tiers))
    data = write_report_data(plan, sim, report, out)
    for path in data.values():
        assert os.path.isfile(path)
    with open(data["summary"], encoding="utf-8") as fh:
        saved = json.load(fh)
    assert saved["plan"]["actions"] == len(plan.actions)
    assert saved["per_kind"] == {k: {"actions": v["actions"], "ops": v["ops"],
                                     "files": v["files"]}
                                 for k, v in summary["per_kind"].items()}


def test_quarantine_ops_all_carry_a_working_keeper(tmp_path):
    rows = {UF + "/1.jpg": {"hash": "x"}, UF + "/2.jpg": {"hash": "y"},
            UF + "/3.jpg": {"hash": "w"},
            DL + "/a1.jpg": {"hash": "x"}, DL + "/a2.jpg": {"hash": "z"}}
    groups = {"g1": [UF + "/1.jpg", DL + "/a1.jpg"],
              "g2": [UF + "/2.jpg", DL + "/a2.jpg"]}
    clusters = {0: [UF + "/1.jpg", UF + "/2.jpg", DL + "/a1.jpg", DL + "/a2.jpg",
                    UF + "/3.jpg"]}
    cfg, cat, tiers, pg, dec, plan = _run(tmp_path, rows, groups, clusters, order="review")
    sim = simulate(plan, cat)
    quarantined = [op for _a, op in plan.ops() if op.dst_area == "quar"]
    assert quarantined
    for op in quarantined:
        assert op.keeper
        assert sim.origin_at("lib", op.keeper) is not None
