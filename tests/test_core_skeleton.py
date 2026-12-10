"""Skeleton tests: paths, config, catalog, tiers, plan model, CLI wiring."""
import json
import os

import pytest

from shashin import paths as P
from shashin.catalog import Catalog, MediaFile
from shashin.config import Config
from shashin.plan import Action, Op, Plan
from shashin.tiers import C, D, TierContext, Tiers, U, X


def test_rel_and_key():
    assert P.rel("a\\b//c/") == "a/b/c"
    assert P.key("A/Ｂ") == P.key("a/Ｂ")
    assert P.parent("a/b/c.jpg") == "a/b" and P.name("a/b/c.jpg") == "c.jpg"
    assert P.stem("x/IMG.1.JPG") == "IMG.1" and P.suffix("x/IMG.1.JPG") == ".jpg"
    assert P.ancestors("a/b/c") == ["a", "a/b"]
    assert P.is_under("a/b/c", "A/b") and not P.is_under("a/bc", "a/b")


def test_root_roundtrip(tmp_path):
    r = P.Root(str(tmp_path))
    a = r.abs("x/y.jpg")
    assert r.to_rel(a) == "x/y.jpg"
    assert r.to_rel(str(tmp_path.parent)) is None


def test_native_windows_form():
    if os.name == "nt":
        assert P.native("/mnt/c/x/y") == "C:\\x\\y"
    else:
        assert P.native("C:\\x\\y") == "/mnt/c/x/y"


def test_config_toml_merge(tmp_path):
    t = tmp_path / "c.toml"
    t.write_text('library = "L"\nquarantine = "Q"\nexclude = ["a/b"]\n[embed]\nbatch = 8\n', encoding="utf-8")
    cfg = Config.load(str(t))
    assert cfg.library == "L" and cfg.embed.batch == 8 and cfg.exclude == ["a/b"]
    bad = tmp_path / "bad.toml"
    bad.write_text("nope = 1\n", encoding="utf-8")
    with pytest.raises(KeyError):
        Config.load(str(bad))


def test_kind_of():
    cfg = Config()
    assert cfg.kind_of("a/b.JPG") == "image" and cfg.kind_of("a/b.mov") == "video"
    assert cfg.kind_of("a/b.xmp") == "sidecar" and cfg.kind_of("a/b") == "other"


def _cat(rels):
    cfg = Config()
    return Catalog(MediaFile(rel=r, kind=cfg.kind_of(r)) for r in rels)


def test_catalog_views_and_sidecar(tmp_path):
    cat = _cat(["A/s1/1.jpg", "A/s1/1.xmp", "A/s1/2.jpg", "A/s2/x.mp4"])
    assert [f.name for f in cat.images("A/s1")] == ["1.jpg", "2.jpg"]
    assert cat.sidecar_of("A/s1/1.jpg").name == "1.xmp"
    assert cat.sidecar_of("A/s1/2.jpg") is None
    assert cat.folders() == ["A", "A/s1", "A/s2"]
    assert cat.lookup("a/S1/1.JPG").rel == "A/s1/1.jpg"
    p = tmp_path / "cat.jsonl"
    cat.save(str(p))
    assert len(Catalog.load(str(p))) == 4


def test_tiers():
    cfg = Config(exclude=["Coser/AI stuff"])
    cat = _cat(["Coser/Char_Work/093 outfit/1.jpg", "Coser/Big collection/set/1.jpg",
                "Coser/Set name [30P-120MB]/1.jpg", "Coser - stray shoot/1.jpg",
                "Coser/AI stuff/1.jpg", "CoserX/plain/1.jpg"])
    t = Tiers(cfg, TierContext.from_catalog(cat))
    assert t.of("Coser") == U
    assert t.of("Coser/Char_Work") == U
    assert t.of("Coser/Char_Work/093 outfit") == U         # weak marker inside a user folder
    assert t.of("Coser/Big collection") == C and t.of("Coser/Big collection/set") == C
    assert t.of("Coser/Set name [30P-120MB]") == D
    assert t.of("Coser - stray shoot") == D
    assert t.of("Coser - stray set") == C          # '\bset$' marks a dump such as 'X Set'
    assert t.of("Coser/AI stuff") == X


def test_plan_roundtrip(tmp_path):
    pl = Plan()
    pl.actions.append(Action(id="m1", kind="set-merge", reason="r",
                             ops=[Op("move", "a/1.jpg", "b/001_1.jpg")]))
    pl.actions.append(Action(id="d1", kind="dup-exact", reason="r",
                             ops=[Op("move", "a/2.jpg", "a/2.jpg", dst_area="quar", keeper="b/2.jpg")]))
    pl.sort()
    assert [a.id for a in pl] == ["d1", "m1"]
    pl.save(str(tmp_path))
    back = Plan.load(str(tmp_path))
    assert [a.id for a in back] == ["d1", "m1"] and back.actions[0].ops[0].dst_area == "quar"
    meta = json.loads((tmp_path / "plan_meta.json").read_text(encoding="utf-8"))
    assert meta["ops_by_kind"] == {"dup-exact": 1, "set-merge": 1}
    with pytest.raises(ValueError):
        Op("rename", "a/1.jpg", "b/1.jpg").validate_shape()
    with pytest.raises(ValueError):
        Action(id="x", kind="nope", reason="")


def test_cli_help_and_config(capsys):
    from shashin.cli import main
    assert main(["config"]) == 0
    out = capsys.readouterr().out
    assert '"embed"' in out
