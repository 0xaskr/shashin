"""End-to-end: decide -> build -> simulate -> review on a synthetic library.

The library mixes every situation the plan has to handle: versions of one
photograph, an exact copy, a loose photograph, an advert, a wrong extension, a
contained archive and an encrypted one, a video duplicate, a garbled name, a
top-level download that belongs to a coser, a download that gets absorbed with a
leftover file, a set only found in a collection (new folder) and a collection
source. All names are synthetic.
"""
import json
import os

from test_builder_lib import (CO, CO2, DL, EX, UF, decide, make_cat, make_cfg,
                              make_clusters, make_groups, make_tiers, review_ctx)

from shashin.plan import model as M
from shashin.plan.builder import build, write_tables
from shashin.plan.model import KINDS, Plan
from shashin.plan.report import write_report_data
from shashin.plan.review import review
from shashin.plan.simulate import simulate

TOP = "CoserA - Stray Set [12P-40MB]"


def _library(tmp_path):
    rows = {
        UF + "/1.jpg": {"hash": "h-uf1", "size": 11},
        UF + "/2.jpg": {"hash": "h-uf2", "size": 12},
        UF + "/3.jpg": {"hash": "h-uf3", "size": 13},
        UF + "/loose.jpg": {"hash": "h-loose-u", "size": 14},
        DL + "/a1.jpg": {"hash": "h-uf1", "size": 11},
        DL + "/a2.jpg": {"hash": "h-dl2", "size": 21},
        DL + "/a4.jpg": {"hash": "h-dl4", "size": 22},
        DL + "/a5.jpg": {"hash": "h-dl5", "size": 23},
        DL + "/loose.jpg": {"hash": "h-loose-d", "size": 15},
        DL + "/ewm_99.jpg": {"hash": "h-ad", "size": 2},
        DL + "/fake.jpg": {"hash": "h-fmt", "size": 30},
        DL + "/pack.zip": {"kind": "archive", "size": 99},
        DL + "/locked.rar": {"kind": "archive", "size": 88},
        DL + "/readme.txt": {"kind": "other", "size": 3},
        DL + "/b1.mp4": {"kind": "video", "size": 5000},
        UF + "/b1b.mp4": {"kind": "video", "size": 5000},
        CO + "/s4.jpg": {"hash": "h-co4", "size": 41},
        CO + "/s6.jpg": {"hash": "h-co6", "size": 42},
        TOP + "/t1.jpg": {"hash": "h-top1", "size": 5},
        TOP + "/t2.jpg": {"hash": "h-top2", "size": 6},
        EX + "/ai1.jpg": {"hash": "h-ai", "size": 7},
        CO2 + "/n1.jpg": {"hash": "h-n1", "size": 51},
        CO2 + "/n2.jpg": {"hash": "h-n2", "size": 52},
        CO2 + "/n3.jpg": {"hash": "h-n3", "size": 53},
        CO2 + "/n4.jpg": {"hash": "h-n4", "size": 54},
        CO2 + "/notes.txt": {"kind": "other", "size": 4},
    }
    groups = {
        "g1": [UF + "/1.jpg", DL + "/a1.jpg"],       # identical pair -> dup-exact
        "g2": [UF + "/2.jpg", DL + "/a2.jpg"],       # worse download copy
        "g4": [CO + "/s4.jpg", DL + "/a4.jpg"],      # better version in the collection
        "loose": [DL + "/loose.jpg", UF + "/loose.jpg"],
    }
    clusters = {
        0: [UF + "/1.jpg", UF + "/2.jpg", UF + "/3.jpg", DL + "/a1.jpg",
            DL + "/a2.jpg", DL + "/a4.jpg", DL + "/a5.jpg", CO + "/s4.jpg",
            CO + "/s6.jpg"],
        1: [CO2 + "/n1.jpg", CO2 + "/n2.jpg", CO2 + "/n3.jpg", CO2 + "/n4.jpg"],
    }
    cfg = make_cfg(tmp_path, exclude=[EX])
    cat = make_cat(cfg, rows)
    tiers = make_tiers(cfg, cat)
    pg = make_groups(groups)
    dec = decide(cat, tiers, pg, clusters, label="Chosen Label")
    return cfg, cat, tiers, pg, dec, make_clusters(clusters, cat), rows


def _plan(tmp_path, order_fn=None):
    cfg, cat, tiers, pg, dec, cl, rows = _library(tmp_path)
    vdups = [{"a": DL + "/b1.mp4", "b": UF + "/b1b.mp4", "kind": "identical",
              "keeper": UF + "/b1b.mp4", "evidence": "payload"}]
    audit = {
        "adverts": [DL + "/ewm_99.jpg"],
        "formats": [{"rel": DL + "/fake.jpg", "ext": ".jpg", "sniffed": "PNG",
                     "fix_ext": ".png"},
                    {"rel": DL + "/readme.txt", "ext": ".txt", "sniffed": "UNKNOWN",
                     "fix_ext": ""}],
        "archives": [
            {"rel": DL + "/pack.zip", "status": "CONTAINED", "members": 2, "matched": 2},
            {"rel": DL + "/locked.rar", "status": "ENCRYPTED", "members": 2,
             "matched": 0},
        ],
    }
    names = [{"path": DL + "/fake.jpg", "kind": "file", "component": "fake.jpg",
              "decoded": "real.png", "method": "cp437", "confidence": "high",
              "sibling_conflict": ""}]
    plan = build(cfg, cat, tiers, dec, pg, clustering=cl, video_dups=vdups,
                 audit=audit, names=names, order_fn=order_fn)
    return cfg, cat, tiers, pg, dec, plan, rows


def test_end_to_end_plan_passes_all_invariants(tmp_path):
    cfg, cat, tiers, pg, dec, plan, rows = _plan(tmp_path)
    sim = simulate(plan, cat)
    assert not sim.refused
    report = review(review_ctx(cfg, plan, cat, pg, tiers))
    assert report.ok, report.to_text()
    for check in report.checks:
        assert check.status in ("pass", "n/a"), (check.id, check.status, check.detail)


def test_end_to_end_with_the_real_order_module(tmp_path):
    # order_fn=None makes the builder use shashin.order.analyze when it is landed
    cfg, cat, tiers, pg, dec, plan, rows = _plan(tmp_path, order_fn=None)
    sim = simulate(plan, cat)
    assert not sim.refused
    report = review(review_ctx(cfg, plan, cat, pg, tiers))
    assert report.ok, report.to_text()


def test_end_to_end_covers_the_expected_kinds(tmp_path):
    cfg, cat, tiers, pg, dec, plan, rows = _plan(tmp_path)
    kinds = {a.kind for a in plan.actions}
    expected = {"ad-quarantine", "dup-exact", "dup-video", "version-merge", "format-fix",
                "archive-quarantine", "set-merge", "set-new", "relocate", "cleanup",
                "name-fix"}
    assert expected <= kinds, sorted(expected - kinds)
    assert kinds <= set(KINDS)


def test_end_to_end_plan_file_roundtrip_and_report_data(tmp_path):
    cfg, cat, tiers, pg, dec, plan, rows = _plan(tmp_path)
    sim = simulate(plan, cat)
    report = review(review_ctx(cfg, plan, cat, pg, tiers))
    out = str(tmp_path / "plan")
    plan.save(out)
    loaded = Plan.load(out)
    assert loaded.counts() == plan.counts()
    txt, js = report.save(out)
    assert os.path.isfile(txt) and os.path.isfile(js)
    with open(js, encoding="utf-8") as fh:
        data = json.load(fh)
    assert data["ok"] == report.ok
    manifest, folders = write_tables(plan, sim, cat, out)
    assert os.path.isfile(manifest) and os.path.isfile(folders)
    report_data = write_report_data(plan, sim, report, out)
    for path in report_data.values():
        assert os.path.isfile(path)
    with open(report_data["summary"], encoding="utf-8") as fh:
        summary = json.load(fh)
    assert summary["plan"]["actions"] == len(plan.actions)
    assert summary["review"]["ok"] == report.ok
    assert summary["quarantine_bytes"] == sum(
        f.size for f in cat if (sim.final_all.get(("lib", f.rel)) or ("lib", f.rel))[0] == "quar")


def test_end_to_end_actions_are_batch_sorted_and_normalised(tmp_path):
    cfg, cat, tiers, pg, dec, plan, rows = _plan(tmp_path)
    batches = [a.batch for a in plan.actions]
    assert batches == sorted(batches)
    assert all(a.ops for a in plan.actions)
    for action in plan.actions:
        assert action.reason
        for op in action.ops:
            assert op.dst_area in ("lib", "quar") and op.src_area in ("lib", "quar")
            assert "__dup" not in op.dst and "(1)" not in op.dst
    # excluded folder never appears in any op
    for _a, op in plan.ops():
        assert not op.src.startswith(EX) and not op.dst.startswith(EX)


def test_end_to_end_summary_equals_recomputed_counts(tmp_path):
    cfg, cat, tiers, pg, dec, plan, rows = _plan(tmp_path)
    meta = plan.meta
    counts = plan.counts()
    for key in ("actions_by_kind", "ops_by_kind", "review_by_category"):
        assert meta[key] == counts[key]
    per_kind = meta["summary"]["per_kind"]
    for kind, row in per_kind.items():
        assert row["actions"] == counts["actions_by_kind"].get(kind, 0)
        assert row["ops"] == counts["ops_by_kind"].get(kind, 0)
