"""Vonam review fixes: V1 (video keeper), V2 (twins), V3 (plan once),
O1 (series blocks + time), O2 (running prefix / year)."""
import os

from test_builder_lib import (CO, DL, UF, decide, make_cat, make_cfg, make_clusters,
                              make_groups, make_tiers, order_fn, review_ctx)

from shashin.plan import model as M
from shashin.plan.builder import build
from shashin.plan.review import review
from shashin.plan.simulate import simulate


def _build(tmp_path, rows, groups=None, clusters=None, vdups=(), order=None):
    cfg = make_cfg(tmp_path)
    cat = make_cat(cfg, rows)
    tiers = make_tiers(cfg, cat)
    pg = make_groups(groups or {})
    dec = decide(cat, tiers, pg, clusters or {})
    plan = build(cfg, cat, tiers, dec, pg, clustering=make_clusters(clusters or {}, cat),
                 video_dups=vdups, order_fn=order or order_fn("ok"))
    return cfg, cat, tiers, pg, plan


def _video(name, size, duration=10.0):
    return {"kind": "video", "size": size, "duration": duration}


# ------------------------------------------------------------------ V1 / V3
def test_v1_identical_video_duplicates_keep_the_user_copy(tmp_path):
    rows = {UF + "/v.mp4": _video("u", 100),
            DL + "/v.mp4": _video("d", 500)}
    cfg, cat, tiers, pg, plan = _build(
        tmp_path, rows,
        vdups=[{"a": DL + "/v.mp4", "b": UF + "/v.mp4", "kind": "identical",
                "keeper": DL + "/v.mp4"}])          # dedup's path vote must not win
    sim = simulate(plan, cat)
    assert not sim.refused
    assert sim.final_of(UF + "/v.mp4") == ("lib", UF + "/v.mp4")
    assert sim.final_of(DL + "/v.mp4")[0] == "quar"


def test_v1_a_better_reencode_still_replaces_the_user_copy(tmp_path):
    rows = {UF + "/v.mp4": _video("u", 100, 10.0),
            DL + "/v.mp4": _video("d", 500, 10.2)}
    cfg, cat, tiers, pg, plan = _build(
        tmp_path, rows,
        vdups=[{"a": DL + "/v.mp4", "b": UF + "/v.mp4", "kind": "reencode",
                "keeper": DL + "/v.mp4"}])
    sim = simulate(plan, cat)
    assert not sim.refused
    assert sim.final_of(DL + "/v.mp4") == ("lib", UF + "/v.mp4")
    assert sim.final_of(UF + "/v.mp4")[0] == "quar"


def test_v1_a_metadata_only_pair_never_swaps_the_user_copy(tmp_path):
    # the D copy is dedup's keeper on a *reencode* pair with a collection copy, but
    # its pair with the user copy is metadata-only -> the user copy still wins
    rows = {UF + "/v.mp4": _video("u", 100, 10.0),
            DL + "/v.mp4": _video("d", 500, 10.0),
            CO + "/c.mp4": _video("c", 900, 10.0)}
    cfg, cat, tiers, pg, plan = _build(
        tmp_path, rows,
        vdups=[{"a": DL + "/v.mp4", "b": UF + "/v.mp4", "kind": "metadata-only",
                "keeper": DL + "/v.mp4"},
               {"a": DL + "/v.mp4", "b": CO + "/c.mp4",
                "kind": "reencode", "keeper": DL + "/v.mp4"}])
    sim = simulate(plan, cat)
    assert not sim.refused
    assert sim.final_of(UF + "/v.mp4") == ("lib", UF + "/v.mp4")
    assert sim.final_of(DL + "/v.mp4")[0] == "quar"


def test_v3_a_hub_swap_video_is_planned_once(tmp_path):
    rows = {UF + "/v.mp4": _video("u", 100, 10.0),
            DL + "/v.mp4": _video("d", 500, 10.2)}
    cfg, cat, tiers, pg, plan = _build(
        tmp_path, rows, vdups=[{"a": DL + "/v.mp4", "b": UF + "/v.mp4",
                                "kind": "reencode", "keeper": DL + "/v.mp4"}])
    srcs = [op.src for a in plan.actions for op in a.ops]
    assert len(srcs) == len(set(srcs))            # each file is planned once
    assert "collision" not in [r.category for r in plan.review]
    sim = simulate(plan, cat)
    assert not sim.refused


# ------------------------------------------------------------------------ V2
def test_v2_same_name_videos_outside_dups_are_renamed_not_twinned(tmp_path):
    rows = {UF + "/1.jpg": {"hash": "u1"}, UF + "/2.jpg": {"hash": "u2"},
            UF + "/3.jpg": {"hash": "u3"},
            UF + "/clip.mp4": _video("occ", 100, 10.0)}
    rows.update({f"{DL}/d{i}.jpg": {"hash": f"d{i}"} for i in range(1, 10)})
    rows[DL + "/clip.mp4"] = _video("src", 100, 10.0)   # same size/duration heuristic
    clusters = {0: [UF + "/1.jpg", UF + "/2.jpg", UF + "/3.jpg"]
                + [f"{DL}/d{i}.jpg" for i in range(1, 10)]}
    cfg, cat, tiers, pg, plan = _build(tmp_path, rows, clusters=clusters)
    assert plan.meta["video_name_twins"] == []          # not in dups.csv: no twin
    sim = simulate(plan, cat)
    assert not sim.refused
    place = sim.final_of(DL + "/clip.mp4")
    assert place[0] == "lib" and place[1] != UF + "/clip.mp4"
    assert os.path.basename(place[1]).endswith("_clip.mp4")
    assert "video-name-collision" in [r.category for r in plan.review]
    assert M.WHY  # smoke: model import


# ------------------------------------------------------------------ O1 order
def _series_write(path, rows, clusters, order=None):
    """A helper that returns final names of a renumbered folder."""
    cfg, cat, tiers, pg, plan = _build(tmp_path=path, rows=rows, clusters=clusters,
                                       order=order)
    sim = simulate(plan, cat)
    return cfg, cat, tiers, pg, plan, sim


def test_o1_time_sorts_inside_series_but_never_interleaves(tmp_path):
    rows = {}
    times = ["2024-01-01 10:00:00", "2024-01-02 10:00:00", "2024-01-03 10:00:00",
             "2024-01-04 10:00:00", "2024-01-05 10:00:00"]
    for fam in ("a", "b"):
        for i in range(1, 6):
            rows[f"{UF}/{fam}_{i}.jpg"] = {"hash": f"{fam}{i}",
                                           "taken": times[(i - 1 + (0 if fam == "a" else 2)) % 5]}
    clusters = {0: list(rows)}
    cfg, cat, tiers, pg, plan, sim = _series_write(tmp_path, rows, clusters)
    assert not sim.refused
    final = []
    for fam in ("a", "b"):
        for i in range(1, 6):
            place = sim.final_of(f"{UF}/{fam}_{i}.jpg")[1]
            final.append(os.path.basename(place))
    # each series stays contiguous; the two series do not alternate
    import re
    nums = {}
    for name in final:
        m = re.match(r"^(\d+)_([ab])_", name)
        assert m, name
        nums.setdefault(m.group(2), []).append(int(m.group(1)))
    for fam, ns in nums.items():
        assert ns == list(range(min(ns), min(ns) + len(ns))), (fam, ns)
    assert nums["a"][-1] < nums["b"][0] or nums["b"][-1] < nums["a"][0]


def test_o1_series_are_stored_before_ordering(tmp_path):
    rows = {}
    for fam in ("a", "b"):
        for i in range(1, 6):
            rows[f"{UF}/{fam}_{i}.jpg"] = {"hash": f"{fam}{i}",
                                           "taken": f"2024-0{1 + (i % 2)}-0{i} 10:00:00"}
    clusters = {0: list(rows)}
    cfg, cat, tiers, pg, plan, sim = _series_write(tmp_path, rows, clusters)
    series = plan.meta["order"][UF]["series"]
    assert len(series) == 2
    assert all(len(s) == 5 for s in series)
    report = review(review_ctx(cfg, plan, cat, pg, tiers))
    assert report.check("9.order").status == "pass", report.to_text()


# ------------------------------------------------------------------- O2 prefix
def _renamed_stems(tmp_path, names):
    rows = {f"{UF}/{n}": {"hash": n} for n in names}
    clusters = {0: list(rows)}
    cfg, cat, tiers, pg, plan, sim = _series_write(tmp_path, rows, clusters)
    assert not sim.refused
    return sorted(os.path.basename(sim.final_of(f"{UF}/{n}")[1]) for n in names)


def test_o2_a_real_running_prefix_is_stripped(tmp_path):
    names = [f"000{i}_a_{i}.jpg" for i in range(1, 7)]
    out = _renamed_stems(tmp_path, names)
    assert out == [f"{i:03d}_a_{i}.jpg" for i in range(1, 7)]


def test_o2_a_four_digit_year_is_never_stripped(tmp_path):
    names = [f"2024_a_{i}.jpg" for i in range(1, 7)]
    out = _renamed_stems(tmp_path, names)
    assert out == [f"{i:03d}_2024_a_{i}.jpg" for i in range(1, 7)]


def test_o2_no_shared_running_prefix_keeps_the_number(tmp_path):
    names = ["123_keep.jpg", "plain1.jpg", "plain2.jpg", "plain3.jpg",
             "plain4.jpg", "plain5.jpg"]
    out = _renamed_stems(tmp_path, names)
    assert "001_123_keep.jpg" in out
