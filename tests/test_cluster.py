"""Synthetic tests for set clustering: truth, constraints, algorithms, CLI wiring.

All folder names are invented ("CoserA/Char_Work/Outfit"); nothing here touches a
real library or needs a GPU (``device="numpy"`` fixes the kNN on the CPU).
"""
import argparse
import csv
import json
import os

import numpy as np
import pytest

from shashin.catalog import Catalog, MediaFile
from shashin.cluster.base import Clustering, get_clusterer
from shashin.cluster.constraints import (build_units, finalize, folder_times,
                                         parse_taken, real_times)
from shashin.cluster.truth import truth_sets
from shashin.config import Config
from shashin.embed.base import EmbeddingSet
from shashin.tiers import TierContext

DIM = 16
CORE = "CoserA/Char_Work"


# --------------------------------------------------------------- helpers
def _unit(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def _blobs(centers=3, per=8, seed=0, dim=DIM, jitter=0.02):
    rng = np.random.default_rng(seed)
    c = _unit(rng.normal(size=(centers, dim)))
    v = _unit(c[:, None, :] + jitter * rng.normal(size=(centers, per, dim)))
    return v.reshape(centers * per, dim)


def _library(rows, workdir=None):
    """(cfg, catalog, embeddings) from ``rows`` = [(rel, taken)]."""
    cfg = Config()
    if workdir is not None:
        cfg.workdir = str(workdir)
    cat = Catalog(MediaFile(rel=r, kind="image", taken=t) for r, t in rows)
    v = _blobs(centers=max(1, len(rows)), per=1)[:len(rows)]
    emb = EmbeddingSet(np.asarray(v, np.float32), [r for r, _ in rows],
                       np.ones(len(rows), bool), {})
    return cfg, cat, emb


def _set_pixels(emb, cat, vecs, by_rel):
    """Overwrite embedding rows from ``by_rel`` = {rel: vector}."""
    v = emb.vectors.copy()
    for r, vec in by_rel.items():
        i = emb.row(r)
        if i is not None:
            v[i] = vec
    return EmbeddingSet(v, emb.paths, emb.ok, dict(emb.meta))


# --------------------------------------------------------------- truth
def test_truth_leaf_user_folders_and_unlabelled_masses():
    rows = []
    for i in range(6):        # one true set: a leaf user folder
        rows.append((f"{CORE}/OutfitA/{i}.jpg", "2024-01-01 10:00:00"))
    for i in range(4):        # too small to be a truth set
        rows.append((f"{CORE}/Small/{i}.jpg", "2024-01-01 10:00:00"))
    for i in range(5):        # a download inside the user folder: same set, unlabelled
        rows.append((f"{CORE}/OutfitA [30P]/{i}.jpg", "2024-01-01 10:00:00"))
    for i in range(5):        # a collection dump
        rows.append((f"CoserB/Collection/x/{i}.jpg", "2024-02-02 10:00:00"))
    for i in range(5):        # excluded by config
        rows.append((f"CoserX/AI/foo/{i}.jpg", "2024-01-01 10:00:00"))
    cfg = Config()
    cfg.exclude = ["CoserX/AI"]
    cfg.workdir = "/nonexistent-shashin-work"
    cat = Catalog(MediaFile(rel=r, kind="image", taken=t) for r, t in rows)
    truth = truth_sets(cfg, cat)
    assert set(truth.sets) == {f"{CORE}/OutfitA"}
    assert len(truth.label_of) == 6
    reasons = dict(truth.unlabeled)
    assert reasons[f"{CORE}/OutfitA [30P]/0.jpg"] == "download"
    assert reasons["CoserB/Collection/x/0.jpg"] == "collection"
    assert reasons["CoserX/AI/foo/0.jpg"] == "excluded"
    assert reasons[f"{CORE}/Small/0.jpg"] == "small"
    assert truth.meta["labelled_sets"] == 1


def test_truth_respects_multi_set_list_and_parent_rule():
    rows = [(f"CoserC/Multi/{i}.jpg", "2024-01-01 10:00:00") for i in range(6)]
    rows += [(f"CoserD/HasKids/Own/{i}.jpg", "2024-01-01 10:00:00") for i in range(6)]
    rows += [(f"CoserD/HasKids/Own/Kid [30P]/{i}.jpg", "2024-01-01 10:00:00") for i in range(4)]
    cfg = Config()
    cfg.workdir = "/nonexistent-shashin-work"
    cat = Catalog(MediaFile(rel=r, kind="image", taken=t) for r, t in rows)
    ctx = TierContext.from_catalog(cat, {"CoserC/Multi"})
    truth = truth_sets(cfg, cat, ctx=ctx)
    # a folder on the multi-set list is not one set, even though it is a U leaf
    assert "CoserC/Multi" not in truth.sets
    assert all(truth.unlabeled[r] == "multi-set" for r, _ in rows[:6])
    # a user folder whose only child is a download of it is still one set
    assert f"CoserD/HasKids/Own" in truth.sets
    assert len(truth.sets[f"CoserD/HasKids/Own"]) == 6


def test_truth_split_days_mode():
    rows = [(f"{CORE}/OutfitA/{i}.jpg", "2024-01-01 10:00:00") for i in range(5)]
    rows += [(f"{CORE}/OutfitA/{i + 5}.jpg", "2024-02-20 10:00:00") for i in range(5)]
    rows += [(f"{CORE}/OutfitA/n.jpg", "")]
    cfg = Config()
    cfg.workdir = "/nonexistent-shashin-work"
    cat = Catalog(MediaFile(rel=r, kind="image", taken=t) for r, t in rows)
    plain = truth_sets(cfg, cat)
    assert len(plain.sets) == 1 and len(plain.label_of) == 11
    assert plain.meta["multi_day_sets"] == 1        # reported for the recall discussion
    split = truth_sets(cfg, cat, split_days_gap=2)
    assert len(split.sets) == 2
    assert {len(v) for v in split.sets.values()} == {5}
    assert split.unlabeled[f"{CORE}/OutfitA/n.jpg"] == "no-time"


# --------------------------------------------------------------- time
def test_parse_taken():
    assert parse_taken("2024-03-01 12:00:00").year == 2024
    assert parse_taken("2024:03:01 12:00:00").day == 1
    assert parse_taken("") is None
    assert parse_taken("not a date") is None
    assert parse_taken("1899-01-01 00:00:00") is None     # unset camera clock


def test_folder_times_drops_batch_written_times():
    def files(prefix, taken):
        return [MediaFile(rel=f"{prefix}/{i}.jpg", kind="image", taken=t) for i, t in enumerate(taken)]
    # 12 files inside one minute: a tool's stamp, not a camera's
    fake = files("a", [f"2024-01-01 10:00:{i % 4:02d}" for i in range(12)])
    assert folder_times(fake) == {}
    # a real burst over hours is kept
    real = files("b", [f"2024-01-01 1{i % 4}:{i:02d}:00" for i in range(12)])
    assert len(folder_times(real)) == 12
    # few files are never judged fake
    few = files("c", ["2024-01-01 10:00:00"] * 3)
    assert len(folder_times(few)) == 3


def test_units_drop_fake_folder_times_and_keep_identity(tmp_path):
    cfg, cat, emb = _library(
        [(f"{CORE}/Fake/{i}.jpg", f"2024-01-01 10:00:{i % 5:02d}") for i in range(12)]
        + [(f"{CORE}/Real/{i}.jpg", f"2024-01-02 1{i % 8}:00:00") for i in range(12)])
    cfg.workdir = str(tmp_path / "work")
    units = build_units(cfg, emb, cat)
    days = {units.folder_names[d]: int(units.day[u]) for u in range(len(units)) for d in units.folder_sets[u]}
    assert days[f"{CORE}/Fake"] == -1
    assert days[f"{CORE}/Real"] > 0
    assert units.meta["with_time"] == 12


def test_finalize_splits_one_cluster_by_day_gap():
    rows = [(f"{CORE}/Day1/{i}.jpg", "2024-01-01 10:00:00") for i in range(5)]
    rows += [(f"{CORE}/Day2/{i}.jpg", "2024-01-20 10:00:00") for i in range(5)]
    cfg, cat, emb = _library(rows)
    units = build_units(cfg, emb, cat)
    cfg.cluster.max_day_gap, cfg.cluster.min_cluster = 2, 3
    cl = finalize(cfg, units, np.zeros(len(units), np.int64), cat)
    assert len(cl.clusters) == 2
    assert all(len(c.members) == 5 for c in cl.clusters)


def test_finalize_drops_small_clusters():
    cfg, cat, emb = _library([(f"{CORE}/Outfit/{i}.jpg", "2024-01-01 10:00:00") for i in range(2)])
    units = build_units(cfg, emb, cat)
    cfg.cluster.min_cluster = 3
    cl = finalize(cfg, units, np.zeros(len(units), np.int64), cat)
    assert cl.clusters == []
    assert set(cl.assign.values()) == {-1}


# --------------------------------------------------------------- algorithms
def _blob_library():
    v = _blobs(centers=3, per=8, seed=1)
    folders = [f"{CORE}/OutfitA", f"{CORE}/OutfitB", f"{CORE}/OutfitC"]
    rows, vecs = [], []
    for c, folder in enumerate(folders):
        for j in range(8):
            rows.append((f"{folder}/{j}.jpg", "2024-01-01 10:00:00"))
            vecs.append(v[c * 8 + j])
    return rows, np.asarray(vecs, np.float32), folders


def _fit(cfg, emb, cat, algo, **opts):
    cc = get_clusterer(cfg, algo)
    for k, val in opts.items():
        setattr(cfg.cluster, k, val)
    return cc.fit(emb, cat)


@pytest.mark.parametrize("algo", ["graph", "hdbscan", "agglo"])
def test_algorithm_recovers_separated_blobs(algo):
    if algo != "graph":
        pytest.importorskip("sklearn")       # optional dependency
    rows, vecs, folders = _blob_library()
    cfg, cat, emb = _library(rows)
    emb = EmbeddingSet(vecs, emb.paths, emb.ok, {})
    cl = _fit(cfg, emb, cat, algo, device="numpy", knn=5, min_similarity=0.5,
              min_cluster=3)
    assert len(cl.clusters) == 3
    for folder in folders:
        rels = [r for r in cl.assign if r.startswith(folder + "/")]
        ids = {cl.assign[r] for r in rels}
        assert len(ids) == 1 and len(rels) == 8, (algo, folder, ids)


def test_graph_fallback_and_determinism():
    rows, vecs, _ = _blob_library()
    cfg, cat, emb = _library(rows)
    emb = EmbeddingSet(vecs, emb.paths, emb.ok, {})
    for community in ("components", "auto"):
        first = _fit(cfg, emb, cat, "graph", device="numpy", knn=5, min_similarity=0.5,
                     community=community, seed=0)
        second = _fit(cfg, emb, cat, "graph", device="numpy", knn=5, min_similarity=0.5,
                      community=community, seed=0)
        assert first.assign == second.assign
        assert len(first.clusters) == 3


def test_time_gate_keeps_same_costume_on_two_days_apart():
    """One blob, two folders, eight days apart: the day gate must keep them apart."""
    v = _blobs(centers=1, per=16, seed=2).reshape(16, DIM)
    rows = [(f"{CORE}/OutfitA/{i}.jpg", "2024-05-03 12:00:00") for i in range(8)]
    rows += [(f"{CORE}/OutfitB/{i}.jpg", "2024-05-11 12:00:00") for i in range(8)]
    cfg, cat, emb = _library(rows)
    emb = EmbeddingSet(np.asarray(v, np.float32), emb.paths, emb.ok, {})
    cfg.cluster.max_day_gap = 2
    cl = _fit(cfg, emb, cat, "graph", device="numpy", knn=5, min_similarity=0.5)
    days = {frozenset({cat.get(r).day for r in c.members}) for c in cl.clusters}
    assert frozenset({"2024-05-03"}) in days
    assert frozenset({"2024-05-11"}) in days


def test_identity_versions_never_split_and_count_once(tmp_path):
    rows = [(f"{CORE}/OutfitA/{i}.jpg", "2024-01-01 10:00:00") for i in range(6)]
    rows += [(f"CoserB/Download [30P]/{i}.jpg", "2024-01-01 10:00:00") for i in range(6)]
    cfg, cat, emb = _library(rows)
    v = _blobs(centers=2, per=6, seed=3)
    vecs = np.asarray(v, np.float32)
    emb = EmbeddingSet(vecs, emb.paths, emb.ok, {})
    # one photograph exists twice, once in each folder
    groups = {f"{CORE}/OutfitA/0.jpg": "g", f"CoserB/Download [30P]/0.jpg": "g"}
    units = build_units(cfg, emb, cat, groups)
    assert units.meta["identity_units"] == 1
    unit = next(u for u, ms in enumerate(units.members) if len(ms) == 2)
    rels = [units.rels[j] for j in units.members[unit]]
    assert set(rels) == set(groups)
    # both paths get the same cluster id
    cfg.cluster.device, cfg.cluster.knn, cfg.cluster.min_similarity = "numpy", 5, 0.5
    cl = get_clusterer(cfg, "graph").fit(emb, cat, groups)
    assert cl.assign[rels[0]] == cl.assign[rels[1]] >= 0


# --------------------------------------------------------------- fused sets
def _tiny(paths, vectors, ok=None, meta=None):
    return EmbeddingSet(np.asarray(vectors, np.float32), paths,
                        np.asarray(ok if ok is not None else [True] * len(paths), bool),
                        meta or {})


def test_fuse_sets_aligns_normalises_and_masks():
    from shashin.cluster.fuse import fuse_sets, short_name
    paths = ["A/x.jpg", "A/y.jpg", "B/z.jpg"]
    e1 = _tiny(paths, [[1, 0], [0, 1], [1, 1]], [True, False, True],
               {"backend": "one", "model": "m1"})
    e2 = _tiny(paths[:2] + ["B/other.jpg"], [[0, 1], [1, 0], [1, 0]],
               meta={"backend": "two", "model": "m2"})
    fused = fuse_sets([e1, e2], name="fused-test")
    assert fused.paths == paths[:2] and len(fused) == 2
    assert fused.vectors.shape[1] == 4
    assert np.allclose(np.linalg.norm(fused.vectors.astype(np.float32), axis=1), 1, atol=1e-3)
    assert fused.ok.tolist() == [True, False]        # valid only where every component is
    assert fused.meta["components"] == ["one", "two"] and fused.meta["dropped"] == 1
    plain = fused.vectors[0].astype(np.float32)
    heavy = fuse_sets([e1, e2], weights=[1, 3]).vectors[0].astype(np.float32)
    assert not np.allclose(plain, heavy)             # weights change the direction
    assert short_name(["dinov2", "siglip"]) == "ds"


def test_fuse_drops_unshared_paths():
    from shashin.cluster.fuse import fuse_sets
    a = _tiny(["a/1.jpg", "a/2.jpg"], [[1, 0], [0, 1]])
    b = _tiny(["a/2.jpg"], [[1, 0]])
    fused = fuse_sets([a, b])
    assert fused.paths == ["a/2.jpg"] and fused.meta["dropped"] == 1


# --------------------------------------------------------------- must-link / holdout
def test_graph_option_defaults_use_algorithm_default_when_cfg_unset():
    """Core ClusterCfg leaves algorithm options None; the clusterer's default applies."""
    cfg = Config()
    assert cfg.cluster.mutual is None and cfg.cluster.resolution is None
    cc = get_clusterer(cfg, "graph")
    assert cc.opt("mutual") is True
    assert cc.opt("resolution") == 1.0
    assert cc.opt("owner_must_link") is False
    assert cc.params()["mutual"] is True


def _must_link_library():
    """Two owner folders; folder A spans two capture days far apart."""
    v = _blobs(centers=2, per=6, seed=5)
    rows, vecs = [], []
    for i in range(6):
        rows.append((f"{CORE}/OutfitA/{i}.jpg",
                     "2024-01-01 10:00:00" if i < 3 else "2024-02-01 10:00:00"))
        vecs.append(v[i])
    for i in range(6):
        rows.append((f"{CORE}/OutfitB/{i}.jpg", "2024-01-01 10:00:00"))
        vecs.append(v[6 + i])
    cfg, cat, emb = _library(rows)
    emb = EmbeddingSet(np.asarray(vecs, np.float32), emb.paths, emb.ok, {})
    return cfg, cat, emb


def test_owner_must_link_keeps_one_folder_together_across_days():
    cfg, cat, emb = _must_link_library()
    cfg.cluster.max_day_gap = 2
    cc = get_clusterer(cfg, "graph")
    for k, val in {"device": "numpy", "knn": 5, "min_similarity": 0.5,
                   "min_cluster": 3, "owner_must_link": True}.items():
        setattr(cfg.cluster, k, val)
    cl = cc.fit(emb, cat)
    a_ids = {cl.assign[f"{CORE}/OutfitA/{i}.jpg"] for i in range(6)}
    assert len(a_ids) == 1 and a_ids.pop() >= 0        # one owner folder = one set
    assert cl.meta["owner_must_link"] is True
    assert cl.meta["owner_units"] == 12

    # without the must-link the day gate cuts the two shoots apart
    cfg.cluster.owner_must_link = False
    cl2 = get_clusterer(cfg, "graph").fit(emb, cat)
    a_ids2 = {cl2.assign[f"{CORE}/OutfitA/{i}.jpg"] for i in range(6)} - {-1}
    assert len(a_ids2) >= 2


def test_holdout_moves_images_out_of_the_owner_exemption():
    from shashin.cluster.constraints import holdout_split

    cfg, cat, emb = _must_link_library()
    cc = get_clusterer(cfg, "graph")
    for k, val in {"device": "numpy", "knn": 5, "min_similarity": 0.5,
                   "min_cluster": 3, "owner_must_link": True,
                   "holdout": 0.25, "holdout_seed": 0}.items():
        setattr(cfg.cluster, k, val)
    units = cc.make_units(emb, cat)
    assert units.meta["holdout_images"] == 4            # round(.25*6) * 2 folders
    assert units.meta["owner_units"] == 8               # the 4 held-out units are ordinary
    folders = {f"{CORE}/OutfitA": [f"{CORE}/OutfitA/{i}.jpg" for i in range(6)],
               f"{CORE}/OutfitB": [f"{CORE}/OutfitB/{i}.jpg" for i in range(6)]}
    held = holdout_split(folders, 0.25, 0)
    held_all = {r for rels in held.values() for r in rels}
    assert units.meta["holdout_images"] == len(held_all)
    assert units.owner is not None
    for u, ms in enumerate(units.members):
        rels = [units.rels[j] for j in ms]
        is_held = any(r in held_all for r in rels)
        assert (units.owner[u] < 0) == is_held          # held-out units are not owner units


def _owner_leaf_case(tmp_path):
    rows = []
    for i in range(3):
        rows.append((f"{CORE}/OutfitA/{i}.jpg", "2024-01-01 10:00:00"))
        rows.append((f"{CORE}/Multi/{i}.jpg", "2024-01-01 10:00:00"))
    rows.append((f"{CORE}/Char2/top.jpg", "2024-01-01 10:00:00"))
    for i in range(3):
        rows.append((f"{CORE}/Char2/OutfitB/{i}.jpg", "2024-01-01 10:00:00"))
    cfg = Config()
    cfg.workdir = str(tmp_path / "work")
    os.makedirs(cfg.workdir, exist_ok=True)
    with open(os.path.join(cfg.workdir, "multi_set_dirs.txt"), "w", encoding="utf-8") as f:
        f.write(f"{CORE}/Multi")
    cat = Catalog(MediaFile(rel=r, kind="image", taken=t) for r, t in rows)
    return cfg, cat


def test_owner_leaf_folders_and_holdout_split(tmp_path):
    from shashin.cluster.constraints import holdout_split, owner_leaf_folders
    cfg, cat = _owner_leaf_case(tmp_path)
    folders = owner_leaf_folders(cfg, cat)
    # multi-set folder and the parent with a media-holding subfolder are not one set
    assert set(folders) == {f"{CORE}/OutfitA", f"{CORE}/Char2/OutfitB"}
    assert len(folders[f"{CORE}/OutfitA"]) == 3

    folders = {"a/x": [f"a/x/{i}.jpg" for i in range(10)],
               "b/y": [f"b/y/{i}.jpg" for i in range(5)]}
    split = holdout_split(folders, 0.2, seed=3)
    assert len(split["a/x"]) == 2 and len(split["b/y"]) == 1   # round(0.2*n)
    assert split == holdout_split(folders, 0.2, seed=3)        # deterministic
    assert split == holdout_split(folders, 0.2, seed=3)        # and folder-local
    subset = holdout_split({"a/x": folders["a/x"]}, 0.2, seed=3)
    assert subset["a/x"] == split["a/x"]


def test_owner_unit_with_a_scattered_copy_is_still_an_owner_unit():
    """A unit that holds a U photograph *and* its D/C copy belongs to the owner folder."""
    rows = [(f"{CORE}/OutfitA/{i}.jpg", "2024-01-01 10:00:00") for i in range(3)]
    rows += [(f"{CORE}/DL1 [30P]/0.jpg", "2024-01-01 10:00:00")]
    cfg, cat, emb = _library(rows)
    cfg.cluster.owner_must_link = True
    cfg.cluster.holdout = 0.0
    cc = get_clusterer(cfg, "graph")
    groups = {f"{CORE}/OutfitA/0.jpg": "g1", f"{CORE}/DL1 [30P]/0.jpg": "g1"}
    units = cc.make_units(emb, cat, groups)
    u = next(u for u, ms in enumerate(units.members)
             if any(units.rels[j].startswith(f"{CORE}/DL1") for j in ms))
    assert len(units.members[u]) == 2 and units.owner[u] >= 0
    assert units.photo_group[u] >= 0


def test_split_by_owner_joins_by_identity_then_topk_cosine_and_noise():
    from shashin.cluster.constraints import Units, split_by_owner
    # parts A (units 0,1), B (units 2,3); non-owner 4 looks like A, 5 is an identity
    # copy of A/0 but looks like B, 6 looks like neither part
    raw = np.array([[1, 0, 0], [1, 0.05, 0], [0, 1, 0], [0.05, 1, 0],
                    [0.95, 0.05, 0], [0.05, 0.95, 0], [0, 0, 1]], np.float32)
    v = raw / np.linalg.norm(raw, axis=1, keepdims=True)
    units = Units(
        rels=[f"r{i}" for i in range(7)], members=[[i] for i in range(7)],
        vectors=v, day=np.zeros(7, np.int64), folder=np.arange(7, dtype=np.int64),
        folder_sets=[frozenset({i}) for i in range(7)],
        folder_names=[f"f{i}" for i in range(7)],
        owner=np.array([0, 0, 1, 1, -1, -1, -1], np.int64),
        photo_group=np.array([5, -1, -1, -1, -1, 5, -1], np.int64))
    labels = split_by_owner(units, np.zeros(7, np.int64), min_similarity=0.5,
                            margin=0.01, k=10)
    assert labels[0] == 0 and labels[1] == 0
    assert labels[4] == 0                  # cosine picks part A
    assert labels[5] == 0                  # identity partner wins over cosine (part B)
    assert labels[2] == labels[3] != 0     # part B keeps its own id
    assert labels[6] == -1                 # low mean and no margin -> noise
    loose = split_by_owner(units, np.zeros(7, np.int64), min_similarity=0.0,
                           margin=0.01, k=10)
    assert loose[6] == 0                   # without the p25 floor it joins the best part


# --------------------------------------------------------------- CLI wiring
def test_cli_registers_cluster_and_evaluate(tmp_path, capsys):
    from shashin.cli import build_parser, main
    ap = build_parser()
    subs = [a for a in ap._actions if isinstance(a, argparse._SubParsersAction)][0]
    assert "cluster" in subs.choices and "evaluate" in subs.choices
    assert main(["cluster", "--list"]) == 0
    out = capsys.readouterr().out
    assert "graph" in out and "hdbscan" in out and "agglo" in out

    # end-to-end through the real command line on a temporary work directory
    rows, vecs, _ = _blob_library()
    cfg, cat, emb = _library(rows, workdir=tmp_path / "work")
    cat.save(Catalog.default_path(cfg))
    blob_emb = EmbeddingSet(np.asarray(vecs, np.float32), emb.paths, emb.ok, {})
    blob_emb.save(EmbeddingSet.dir_for(cfg, "bench"))
    toml = tmp_path / "shashin.toml"
    toml.write_text(f'library = "{tmp_path}/lib"\nworkdir = "{tmp_path}/work"\n', encoding="utf-8")
    assert main(["--config", str(toml), "cluster", "--embeddings", "bench", "--algo", "graph",
                 "--set", "device=numpy", "--set", "knn=5", "--set", "min_similarity=0.5"]) == 0
    folder = Clustering.dir_for(cfg, "bench-graph")
    cl = Clustering.load(folder)
    assert len(cl.clusters) == 3
    assert main(["--config", str(toml), "evaluate", "--clustering", "bench-graph"]) == 0
    report = tmp_path / "work" / "eval" / "bench-graph"
    assert (report / "metrics.json").is_file()
    assert json.loads((report / "metrics.json").read_text(encoding="utf-8"))["items"] == 24
    # the fresh-run and sweep path
    assert main(["--config", str(toml), "evaluate", "--embeddings", "bench", "--algo", "graph",
                 "--set", "device=numpy", "--set", "knn=5",
                 "--sweep", "min_similarity=0.4,0.5"]) == 0
    sweep = tmp_path / "work" / "eval" / "bench-graph" / "sweep.csv"
    assert sweep.is_file()
    assert len(list(csv.DictReader(sweep.open(encoding="utf-8")))) == 2
    # fused sets: --fuse builds the set and clusters it; identical components keep the
    # cosine structure, so the fused run finds the same three groups
    emb2 = EmbeddingSet(blob_emb.vectors.copy(), blob_emb.paths, blob_emb.ok, {})
    emb2.save(EmbeddingSet.dir_for(cfg, "bench-b"))
    assert main(["--config", str(toml), "cluster", "--fuse", "bench,bench-b",
                 "--fused-name", "fused-x", "--algo", "graph",
                 "--set", "device=numpy", "--set", "knn=5", "--set", "min_similarity=0.5"]) == 0
    assert (tmp_path / "work" / "embeddings" / "fused-x" / "vectors.npy").is_file()
    fused_cl = Clustering.load(Clustering.dir_for(cfg, "fused-x-graph"))
    assert len(fused_cl.clusters) == 3
    # owner must-link + holdout through the command line; clusters.json records its inputs
    assert main(["--config", str(toml), "cluster", "--embeddings", "bench", "--algo", "graph",
                 "--name", "must", "--owner-must-link", "--holdout", "0.2",
                 "--set", "device=numpy", "--set", "knn=5", "--set", "min_similarity=0.5"]) == 0
    meta = json.loads(open(os.path.join(Clustering.dir_for(cfg, "must"), "clusters.json"),
                           encoding="utf-8").read())["meta"]
    assert meta["owner_must_link"] is True
    assert meta["holdout"] == 0.2
    assert meta["inputs"]["embeddings"]["name"] == "bench"
    assert meta["inputs"]["catalog"]["mtime"] is not None
    assert len(meta["inputs"]["catalog"]["path"]) > 0
    assert main(["--config", str(toml), "evaluate", "--clustering", "must",
                 "--holdout", "0.2"]) == 0
    report = tmp_path / "work" / "eval" / "must"
    assert (report / "holdout.csv").is_file()
    assert "holdout" in (report / "summary.txt").read_text(encoding="utf-8")
