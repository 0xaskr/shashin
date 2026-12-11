"""`shashin plan` command: loads workdir inputs, saves plan + report, prints review."""
import argparse
import csv
import json
import os

from test_builder_lib import (DL, EX, UF, make_cat, make_cfg, make_clusters,
                              make_groups)

from shashin.catalog import Catalog
from shashin.cluster.base import Clustering
from shashin.commands import plan as plan_cmd
from shashin.photos.base import PhotoGroups
from shashin.plan.model import Plan
from shashin.plan.review import review


def _args(**kw):
    base = dict(clustering="c1", photos=None, out=None, catalog=None,
                video_dups=None, audit=None, names=None)
    base.update(kw)
    return argparse.Namespace(**base)


def _workdir(tmp_path):
    cfg = make_cfg(tmp_path, exclude=[EX])
    os.makedirs(cfg.work, exist_ok=True)
    rows = {UF + "/1.jpg": {"hash": "u1"}, UF + "/2.jpg": {"hash": "u2"},
            UF + "/3.jpg": {"hash": "u3"},
            DL + "/a1.jpg": {"hash": "u1"}, DL + "/a2.jpg": {"hash": "d2"},
            EX + "/ai.jpg": {"hash": "ai"}}
    cat = make_cat(cfg, rows)
    cat.save(Catalog.default_path(cfg))
    pg = make_groups({"g1": [UF + "/1.jpg", DL + "/a1.jpg"]})
    os.makedirs(PhotoGroups.dir_for(cfg), exist_ok=True)
    pg.save(PhotoGroups.dir_for(cfg))
    clusters = {0: [UF + "/1.jpg", UF + "/2.jpg", UF + "/3.jpg", DL + "/a1.jpg",
                    DL + "/a2.jpg"]}
    cl = make_clusters(clusters, cat)
    os.makedirs(Clustering.dir_for(cfg, "c1"), exist_ok=True)
    cl.save(Clustering.dir_for(cfg, "c1"))
    # optional inputs: video dups, audit rows, name fixes
    os.makedirs(os.path.join(cfg.work, "video"), exist_ok=True)
    with open(os.path.join(cfg.work, "video", "dups.csv"), "w", newline="",
              encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["a", "b", "kind", "keeper", "evidence"])
    os.makedirs(os.path.join(cfg.work, "audit"), exist_ok=True)
    with open(os.path.join(cfg.work, "audit", "formats.csv"), "w", newline="",
              encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["rel", "ext", "sniffed", "fix_ext"])
    with open(os.path.join(cfg.work, "audit", "ads.csv"), "w", newline="",
              encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["rel"])
    os.makedirs(os.path.join(cfg.work, "names"), exist_ok=True)
    with open(os.path.join(cfg.work, "names", "fixes.csv"), "w", newline="",
              encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["path", "kind", "component", "decoded", "method", "confidence",
                    "sibling_conflict"])
    return cfg


def test_plan_command_writes_every_output(tmp_path, capsys):
    cfg = _workdir(tmp_path)
    rc = plan_cmd.run(cfg, _args())
    out = capsys.readouterr().out
    assert rc == 0, out
    plan_dir = os.path.join(cfg.work, "plan", "c1")
    for name in ("plan.jsonl", "review.jsonl", "plan_meta.json", "review_report.txt",
                 "review_report.json", "review.txt", "review.json", "summary.json",
                 "review_items.json", "examples.json", "file_manifest.csv",
                 "folders.csv", "units.csv", "order.csv"):
        assert os.path.isfile(os.path.join(plan_dir, name)), name
    assert "plan dir:" in out and "review:" in out
    plan = Plan.load(plan_dir)
    assert plan.actions
    with open(os.path.join(plan_dir, "summary.json"), encoding="utf-8") as fh:
        summary = json.load(fh)
    assert summary["plan"]["actions"] == len(plan.actions)
    assert "review" in summary
    # the saved order table makes `shashin review` reproduce the same verdicts
    with open(os.path.join(plan_dir, "order.csv"), newline="", encoding="utf-8") as fh:
        order = {row["folder"]: row["decision"] for row in csv.DictReader(fh)}
    saved_order = {f: (v["decision"] if isinstance(v, dict) else v)
                   for f, v in plan.meta["order"].items()}
    assert saved_order == order


def test_plan_command_reports_missing_clustering(tmp_path, capsys):
    cfg = _workdir(tmp_path)
    rc = plan_cmd.run(cfg, _args(clustering="nope"))
    out = capsys.readouterr().out
    assert rc == 2
    assert "nope" in out


def test_plan_command_says_which_inputs_are_missing(tmp_path, capsys):
    cfg = _workdir(tmp_path)
    os.remove(os.path.join(cfg.work, "video", "dups.csv"))
    rc = plan_cmd.run(cfg, _args())
    out = capsys.readouterr().out
    assert rc == 0
    assert "missing input" in out and "video duplicates" in out


def test_plan_command_is_read_only(tmp_path):
    cfg = _workdir(tmp_path)
    lib = cfg.lib.native
    os.makedirs(lib, exist_ok=True)
    before = sorted(os.listdir(lib))
    rc = plan_cmd.run(cfg, _args())
    assert rc == 0
    assert sorted(os.listdir(lib)) == before
