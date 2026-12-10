"""Tests for photograph identity: verification, quality, grouping, keeper ranking.

All images are synthetic scenes generated into a temporary directory; nothing here
touches a real library.
"""
import csv
import os
from collections import Counter

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFilter

from shashin.catalog import Catalog, MediaFile
from shashin.config import Config
from shashin.embed.base import EmbeddingSet
from shashin.photos.base import PhotoGroups
from shashin.photos.candidates import candidate_pairs
from shashin.photos.groups import build_groups, crop_differs
from shashin.photos.legacy_import import load_legacy_verdicts
from shashin.photos.quality import fill_quality, measure
from shashin.photos.verify import Verdict, verify_pair


# --------------------------------------------------------------- synthetic scenes
def _scene(seed: int, w: int = 1200, h: int = 800) -> Image.Image:
    """A textured synthetic scene: ORB has many corners and the detail is real."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w]
    bg = np.stack([
        120 + 60 * np.sin(xx / 90.0 + seed),
        120 + 60 * np.cos(yy / 70.0 - seed),
        140 + 50 * np.sin((xx + yy) / 110.0),
    ], axis=-1).clip(0, 255).astype(np.uint8)
    im = Image.fromarray(bg, "RGB").filter(ImageFilter.GaussianBlur(1.5))
    d = ImageDraw.Draw(im)
    for _ in range(180):
        x0, y0 = int(rng.integers(0, w - 40)), int(rng.integers(0, h - 40))
        x1, y1 = x0 + int(rng.integers(20, 260)), y0 + int(rng.integers(20, 260))
        col = tuple(int(c) for c in rng.integers(0, 256, 3))
        if rng.random() < 0.5:
            d.ellipse([x0, y0, x1, y1], fill=col, outline=(0, 0, 0), width=2)
        else:
            d.rectangle([x0, y0, x1, y1], fill=col, outline=(255, 255, 255), width=2)
    for _ in range(250):
        x0, y0 = int(rng.integers(0, w)), int(rng.integers(0, h))
        x1, y1 = int(rng.integers(0, w)), int(rng.integers(0, h))
        d.line([x0, y0, x1, y1],
               fill=tuple(int(c) for c in rng.integers(0, 256, 3)), width=2)
    a = np.asarray(im).astype(np.int16)
    a = (a + rng.normal(0, 6, a.shape)).clip(0, 255).astype(np.uint8)
    return Image.fromarray(a, "RGB")


@pytest.fixture(scope="session")
def images(tmp_path_factory) -> dict:
    """Original + variants of one synthetic scene, and two unrelated scenes."""
    td = tmp_path_factory.mktemp("photos-synth")
    base = _scene(7)
    w, h = base.size
    out = {}

    def save(img, name, **kw):
        p = str(td / name)
        img.save(p, **kw)
        out[name] = p

    save(base, "base.png")
    save(base, "reenc95.jpg", quality=95)
    save(base, "reenc60.jpg", quality=60)
    # half resolution: same photograph, but the working images get different scales
    save(base.resize((w // 2, h // 2), Image.LANCZOS), "half.jpg", quality=95)
    # 85% centre crop: the full frame clearly shows more of the scene
    save(base.crop((int(w * 0.075), int(h * 0.075), int(w * 0.925), int(h * 0.925))),
         "crop85.jpg", quality=95)
    save(base.resize((w * 2, h * 2), Image.LANCZOS), "upscaled2x.jpg", quality=90)
    edited = base.copy()
    ImageDraw.Draw(edited).rectangle(
        [int(w * 0.3), int(h * 0.3), int(w * 0.75), int(h * 0.8)], fill=(30, 30, 30))
    save(edited, "edit.jpg", quality=95)
    save(_scene(99), "other.jpg", quality=95)
    return out


# --------------------------------------------------------------- verify_pair
def test_verify_same_reencode(images):
    v = verify_pair(images["base.png"], images["reenc95.jpg"])
    assert isinstance(v, Verdict)
    assert v.relation == "same"
    assert v.extent == "equal"
    assert v.detail_corr > 0.9 and abs(v.scale - 1.0) < 0.02


def test_verify_same_downscale(images):
    v = verify_pair(images["base.png"], images["half.jpg"])
    assert v.relation == "same"
    assert v.scale > 1.2                       # b covers fewer pixels of the same scene


def test_verify_crop_extent_both_directions(images):
    full, crop = images["base.png"], images["crop85.jpg"]
    v = verify_pair(full, crop)            # a shows more of the scene
    assert v.relation == "same"
    assert v.extent == "a"
    assert v.overlap_a < 0.97 and v.overlap_b >= 0.97
    back = verify_pair(crop, full)         # b shows more of the scene
    assert back.relation == "same"
    assert back.extent == "b"


def test_verify_edit(images):
    v = verify_pair(images["base.png"], images["edit.jpg"])
    assert v.relation == "edit"
    assert v.good_cells >= 0.25 and v.p75_cell >= 0.85
    assert v.diff_area > 0.0


def test_verify_different(images):
    v = verify_pair(images["base.png"], images["other.jpg"])
    assert v.relation == "different"


def test_verify_unreadable_file_is_error(tmp_path):
    v = verify_pair(str(tmp_path / "missing.jpg"), str(tmp_path / "nope.jpg"))
    assert v.relation == "error" and v.error


def test_crop_differs_helper():
    assert crop_differs(Verdict(extent="a"))
    assert crop_differs(Verdict(extent="b"))
    assert crop_differs(Verdict(extent="equal", scale=1.5))
    assert not crop_differs(Verdict(extent="equal", scale=1.01))


# --------------------------------------------------------------- quality
def test_measure_upscaled_has_less_real_detail(images):
    orig, up = measure(images["base.png"]), measure(images["upscaled2x.jpg"])
    assert orig["error"] == "" and up["error"] == ""
    assert up["width"] == 2 * orig["width"]
    assert up["resid1"] < orig["resid1"]                 # upscaled has no top-octave detail
    assert up["real_scale"] < 1.0                        # enlargement detected
    for k in ("resid1", "resid2", "bpp", "real_scale", "jpeg_q", "blockiness", "hf_ratio"):
        assert k in orig


def test_fill_quality(images):
    root = os.path.dirname(images["base.png"])
    cfg = Config(library=root, workdir=os.path.join(root, "work"))
    cat = Catalog([MediaFile(rel="base.png", kind="image"),
                   MediaFile(rel="upscaled2x.jpg", kind="image"),
                   MediaFile(rel="other.jpg", kind="image")])
    stats = fill_quality(cfg, cat, ["base.png", "upscaled2x.jpg", "missing.png"])
    assert stats["filled"] == 2 and stats["missing"] == 1
    assert cat["base.png"].extra["quality"]["resid1"]
    assert cat["upscaled2x.jpg"].extra["quality"]["real_scale"] < 1.0
    assert cat["base.png"].width == 1200 and cat["base.png"].height == 800
    before = len(cat["base.png"].extra["quality"])
    again = fill_quality(cfg, cat, ["base.png"])
    assert again["already"] == 1 and len(cat["base.png"].extra["quality"]) == before


# --------------------------------------------------------------- candidates
def _emb(paths, vecs):
    v = np.asarray(vecs, dtype=np.float32)
    v = v / np.linalg.norm(v, axis=1, keepdims=True)
    return EmbeddingSet(v, list(paths), np.ones(len(paths), bool), {})


def test_candidate_pairs_threshold_and_exclusion():
    # 0~1 and 2~3 are similar pairs in different folders
    emb = _emb(["S/a.jpg", "S/b.jpg", "AI/c.jpg", "AI/d.jpg"],
               [[1.0, 0.0], [0.95, 0.31], [0.0, 1.0], [0.31, 0.95]])
    pairs = candidate_pairs(emb, threshold=0.85, k=10, device="numpy")
    assert {tuple(sorted((a, b))) for a, b, _c in pairs} == {("S/a.jpg", "S/b.jpg"),
                                                             ("AI/c.jpg", "AI/d.jpg")}
    kept = candidate_pairs(emb, threshold=0.85, k=10, exclude=["AI"], device="numpy")
    assert len(kept) == 1
    assert tuple(sorted(kept[0][:2])) == ("S/a.jpg", "S/b.jpg")
    assert kept[0][2] == pytest.approx(0.95, abs=0.01)


def test_candidate_pairs_threshold_drops_weak():
    emb = _emb(["a.jpg", "b.jpg"], [[1.0, 0.0], [0.5, 0.866]])
    assert candidate_pairs(emb, threshold=0.9, k=5, device="numpy") == []


# --------------------------------------------------------------- groups
def _mf(rel, w=1000, h=1000, size=0, hash_=None, resid1=None, bpp=None):
    f = MediaFile(rel=rel, kind="image", width=w, height=h, size=size or w * h)
    if hash_ is not None:
        f.hash = hash_
    q = {}
    if resid1 is not None:
        q["resid1"] = resid1
    if bpp is not None:
        q["bpp"] = bpp
    if q:
        f.extra["quality"] = q
    return f


def _cat(files):
    return Catalog(files)


def test_groups_union_and_deterministic_ids():
    cat = _cat([_mf("S/a.jpg"), _mf("S/b.jpg"), _mf("S/c.jpg"), _mf("S/d.jpg")])
    verdicts = [("S/a.jpg", "S/b.jpg", Verdict(relation="same", extent="equal", scale=1.0)),
                ("S/b.jpg", "S/c.jpg", Verdict(relation="same", extent="equal", scale=1.0))]
    stats = Counter()
    pg = build_groups(Config(), cat, verdicts, stats=stats)
    assert pg.group_of["S/a.jpg"] == pg.group_of["S/b.jpg"] == pg.group_of["S/c.jpg"]
    assert pg.group_of["S/d.jpg"] != pg.group_of["S/a.jpg"]
    assert stats["same_edges"] == 2 and stats["multi_groups"] == 1
    pg2 = build_groups(Config(), cat, verdicts)
    assert pg2.group_of == pg.group_of


def test_groups_rescale_only_pair_merges():
    # same framing, different sampling scale: a version, not a crop
    cat = _cat([_mf("S/a.jpg", 1200, 800), _mf("S/half.jpg", 600, 400)])
    v = Verdict(relation="same", extent="equal", scale=1.5)
    stats = Counter()
    pg = build_groups(Config(), cat, [("S/a.jpg", "S/half.jpg", v)], stats=stats)
    assert pg.group_of["S/a.jpg"] == pg.group_of["S/half.jpg"]
    assert stats["crop_kept_apart"] == 0
    assert pg.keeper[pg.group_of["S/a.jpg"]] == "S/a.jpg"


def test_groups_crop_rule_fuller_side_kept():
    cat = _cat([_mf("S/full.jpg", 1000, 1000), _mf("S/crop.jpg", 800, 800)])
    v = Verdict(relation="same", extent="a", scale=0.8, overlap_a=0.64, overlap_b=0.99)
    stats = Counter()
    pg = build_groups(Config(), cat, [("S/full.jpg", "S/crop.jpg", v)], stats=stats)
    assert pg.group_of["S/full.jpg"] == pg.group_of["S/crop.jpg"]
    assert pg.keeper[pg.group_of["S/full.jpg"]] == "S/full.jpg"
    assert stats["crop_kept_apart"] == 0


def test_groups_crop_rule_tighter_crop_with_more_pixels_kept_apart():
    # the fuller frame has fewer pixels: the tighter crop may be its own composition
    cat = _cat([_mf("S/full.jpg", 1000, 1000), _mf("S/tight.jpg", 2000, 2000)])
    v = Verdict(relation="same", extent="a", scale=0.8)
    stats = Counter()
    pg = build_groups(Config(), cat, [("S/full.jpg", "S/tight.jpg", v)], stats=stats)
    assert pg.group_of["S/full.jpg"] != pg.group_of["S/tight.jpg"]
    assert stats["crop_kept_apart"] == 1
    row = pg.kept_apart[0]
    assert row["relation"] == "same" and "crop" in row["why"]
    # reversed extent gives the same decision
    v2 = Verdict(relation="same", extent="b", scale=0.8)
    stats2 = Counter()
    pg2 = build_groups(Config(), cat, [("S/tight.jpg", "S/full.jpg", v2)], stats=stats2)
    assert pg2.group_of["S/full.jpg"] != pg2.group_of["S/tight.jpg"]
    assert stats2["crop_kept_apart"] == 1


def test_groups_exact_hash_merge():
    cat = _cat([_mf("S/a.jpg", hash_="abc"), _mf("S/b.jpg", hash_="abc"),
                _mf("S/c.jpg", hash_="def")])
    stats = Counter()
    pg = build_groups(Config(), cat, [], stats=stats)
    assert pg.group_of["S/a.jpg"] == pg.group_of["S/b.jpg"]
    assert pg.group_of["S/c.jpg"] != pg.group_of["S/a.jpg"]
    assert stats["exact_groups"] == 1


def test_groups_edit_and_different_kept_apart():
    cat = _cat([_mf("S/a.jpg"), _mf("S/edit.jpg"), _mf("S/frame.jpg")])
    verdicts = [("S/a.jpg", "S/edit.jpg", Verdict(relation="edit", detail_corr=0.8)),
                ("S/a.jpg", "S/frame.jpg", Verdict(relation="different", inliers=2))]
    stats = Counter()
    pg = build_groups(Config(), cat, verdicts, stats=stats)
    assert len({pg.group_of[r] for r in ("S/a.jpg", "S/edit.jpg", "S/frame.jpg")}) == 3
    by_rel = {row["relation"]: row for row in pg.kept_apart}
    assert by_rel["edit"]["a"] == "S/a.jpg" and "detail_corr" in by_rel["edit"]["why"]
    assert by_rel["different"]["b"] == "S/frame.jpg"
    assert stats["edit_kept_apart"] == 1 and stats["different_kept_apart"] == 1


def test_groups_excluded_folders_are_skipped():
    cat = _cat([_mf("AI/x.jpg"), _mf("S/a.jpg"), _mf("S/b.jpg")])
    v = Verdict(relation="same", extent="equal")
    stats = Counter()
    pg = build_groups(Config(exclude=["AI"]), cat,
                      [("AI/x.jpg", "S/a.jpg", v), ("S/a.jpg", "S/b.jpg", v)], stats=stats)
    assert "AI/x.jpg" not in pg.group_of
    assert pg.group_of["S/a.jpg"] == pg.group_of["S/b.jpg"]
    assert stats["excluded_pairs"] == 1


def test_groups_keeper_ranking_order():
    cat = _cat([
        _mf("S/a.jpg", 1000, 1000, resid1=0.60, bpp=2.0),
        _mf("S/b.jpg", 2000, 2000, resid1=0.55, bpp=1.0),   # more pixels, detail fine
        _mf("S/c.jpg", 1000, 1000, resid1=0.62, bpp=1.0),   # same pixels as a, lower bpp
        _mf("S/up.jpg", 4000, 4000, resid1=0.18, bpp=3.0),  # upscaled: degraded
        _mf("S/crop.jpg", 900, 900, resid1=0.62, bpp=1.0),
    ])
    v = Verdict(relation="same", extent="equal", scale=1.0)
    crop = Verdict(relation="same", extent="a", scale=0.9)
    verdicts = [("S/a.jpg", "S/b.jpg", v), ("S/a.jpg", "S/c.jpg", v),
                ("S/b.jpg", "S/up.jpg", v), ("S/a.jpg", "S/crop.jpg", crop)]
    pg = build_groups(Config(), cat, verdicts)
    g = pg.group_of["S/a.jpg"]
    assert pg.keeper[g] == "S/b.jpg"           # best: many pixels, detail fine
    assert pg.rank["S/b.jpg"] == 0
    assert pg.rank["S/a.jpg"] < pg.rank["S/c.jpg"]      # pixels equal, bpp decides
    assert pg.rank["S/c.jpg"] < pg.rank["S/up.jpg"]     # upscaled demoted
    assert pg.rank["S/up.jpg"] < pg.rank["S/crop.jpg"]  # cropped copy cannot win
    assert pg.rank["S/crop.jpg"] == 4


def test_groups_singletons_get_their_own_group():
    cat = _cat([_mf("S/a.jpg"), _mf("S/b.jpg")])
    pg = build_groups(Config(), cat, [])
    assert set(pg.group_of) == {"S/a.jpg", "S/b.jpg"}
    assert pg.group_of["S/a.jpg"] != pg.group_of["S/b.jpg"]
    assert pg.multi() == {}


def test_photo_groups_save_load_roundtrip(tmp_path):
    cat = _cat([_mf("S/a.jpg"), _mf("S/b.jpg")])
    v = Verdict(relation="same", extent="equal")
    pg = build_groups(Config(), cat, [("S/a.jpg", "S/b.jpg", v)])
    pg.save(str(tmp_path))
    back = PhotoGroups.load(str(tmp_path))
    assert back.group_of == pg.group_of and back.keeper == pg.keeper
    assert back.rank == pg.rank


# --------------------------------------------------------------- legacy import
_LEGACY_HEADER = ["cluster", "a", "b", "relation", "inliers", "detail_corr", "struct_corr",
                  "diff_area", "good_cells", "p75_cell", "n_cells", "overlap_a",
                  "overlap_b", "scale", "extent", "error"]


def _write_legacy(base, rows):
    d = os.path.join(str(base), "out", "pairs")
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "pairs_out.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(_LEGACY_HEADER)
        for c, a, b, rel in rows:
            w.writerow([c, a, b, rel, 42, 0.97, 0.99, 0.01, 1.0, 0.99, 64,
                        1.0, 0.99, 1.0, "equal", ""])


def test_legacy_import_parses_and_filters(tmp_path):
    _write_legacy(tmp_path, [
        ("1", "CoserA\\Set\\1.jpg", "CoserA\\Set\\2.jpg", "same"),
        ("1", "CoserA\\Set\\1.jpg", "AI\\Fake\\x.jpg", "edit"),
        ("2", "C:\\lib\\CoserA\\Set\\3.jpg", "CoserA\\Set\\1.jpg", "edit"),
    ])
    cfg = Config(library="C:\\lib", exclude=["AI"])
    stats = Counter()
    got = load_legacy_verdicts(cfg, str(tmp_path), stats=stats)
    assert stats["rows"] == 3
    assert stats["excluded_pairs"] == 1
    assert len(got) == 2
    rels = {(a, b) for a, b, _v in got}
    assert ("CoserA/Set/1.jpg", "CoserA/Set/2.jpg") in rels
    assert ("CoserA/Set/3.jpg", "CoserA/Set/1.jpg") in rels       # absolute Windows path
    v = got[0][2]
    assert v.relation == "same" and v.inliers == 42 and v.extent == "equal"
    assert v.scale == 1.0 and v.detail_corr == 0.97


def test_legacy_import_missing_file(tmp_path):
    assert load_legacy_verdicts(Config(), str(tmp_path)) == []
    assert load_legacy_verdicts(Config()) == []


# --------------------------------------------------------------- command
def test_command_photos_from_legacy(tmp_path, images, capsys):
    from shashin.cli import main

    lib = tmp_path / "lib"
    work = tmp_path / "work"
    legacy = tmp_path / "legacy"
    (lib / "Set" / "AI").mkdir(parents=True)
    for src, dst in ((images["base.png"], lib / "Set" / "a.png"),
                     (images["reenc95.jpg"], lib / "Set" / "b.jpg")):
        with open(src, "rb") as fi, open(dst, "wb") as fo:
            fo.write(fi.read())
    (lib / "Set" / "AI" / "x.jpg").write_bytes(b"not read")
    cfg_toml = tmp_path / "shashin.toml"
    cfg_toml.write_text(
        f'library = "{lib.as_posix()}"\n'
        f'quarantine = "{(tmp_path / "quar").as_posix()}"\n'
        f'workdir = "{work.as_posix()}"\n'
        f'legacy_dir = "{legacy.as_posix()}"\n'
        f'exclude = ["Set/AI"]\n', encoding="utf-8")
    work.mkdir()
    Catalog([
        MediaFile(rel="Set/a.png", kind="image", size=os.path.getsize(lib / "Set" / "a.png")),
        MediaFile(rel="Set/b.jpg", kind="image", size=os.path.getsize(lib / "Set" / "b.jpg")),
        MediaFile(rel="Set/AI/x.jpg", kind="image"),
    ]).save(str(work / "catalog.jsonl"))
    _write_legacy(legacy, [
        ("1", "Set\\a.png", "Set\\b.jpg", "same"),
        ("1", "Set\\a.png", "Set\\AI\\x.jpg", "edit"),
    ])

    assert main(["--config", str(cfg_toml), "photos", "--from-legacy", "--quality"]) == 0
    out = capsys.readouterr().out
    assert "1 in excluded folders dropped" in out
    assert "1 with >= 2 files" in out
    groups = work / "photos" / "groups.csv"
    assert groups.exists() and (work / "photos" / "kept_apart.csv").exists()
    rows = list(csv.DictReader(open(groups, encoding="utf-8")))
    assert {r["rel"] for r in rows} == {"Set/a.png", "Set/b.jpg"}
    assert len({r["group"] for r in rows}) == 1
    assert sum(1 for r in rows if r["keeper"] == "1") == 1
    # --quality filled the missing metrics and saved the catalog
    cat = Catalog.load(str(work / "catalog.jsonl"))
    assert cat["Set/a.png"].extra.get("quality", {}).get("resid1")


def test_command_photos_refuses_without_catalog(tmp_path, capsys):
    from shashin.cli import main
    cfg_toml = tmp_path / "c.toml"
    cfg_toml.write_text(f'library = "{(tmp_path / "lib").as_posix()}"\n'
                        f'workdir = "{(tmp_path / "work").as_posix()}"\n', encoding="utf-8")
    assert main(["--config", str(cfg_toml), "photos", "--from-legacy"]) == 2
    assert "no catalog" in capsys.readouterr().out


def test_verify_many_relative_paths(tmp_path, images):
    from shashin.photos.verify import verify_many
    root = tmp_path / "lib"
    (root / "S").mkdir(parents=True)
    for name in ("base.png", "reenc95.jpg"):
        with open(images[name], "rb") as fi, open(root / "S" / name, "wb") as fo:
            fo.write(fi.read())
    cfg = Config(library=str(root), workdir=str(tmp_path / "work"))
    got = verify_many(cfg, [("S/base.png", "S/reenc95.jpg")], workers=1)
    assert len(got) == 1
    a, b, v = got[0]
    assert (a, b) == ("S/base.png", "S/reenc95.jpg") and v.relation == "same"
