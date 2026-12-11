"""Core safety guards: plan paths stay inside their roots, config types, excludes."""
import os

import pytest

from shashin import paths as P
from shashin.catalog import Catalog, MediaFile
from shashin.config import Config
from shashin.plan.model import Op
from shashin.tiers import missing_excludes, require_excludes


@pytest.mark.parametrize("bad", [
    "../x.jpg", "a/../../x.jpg", "a/./b.jpg", "/abs/x.jpg", "C:/x.jpg", "C:x.jpg",
    "a/1.jpg:stream", "", "a/\x00.jpg",
])
def test_check_rel_rejects_escapes_always(bad):
    with pytest.raises(P.UnsafePath):
        P.check_rel(bad, strict=False)


@pytest.mark.parametrize("bad", ["a/CON.jpg", "a/nul", "a/1.jpg.", "a/1.jpg ", "a/x?.jpg", "a /1.jpg"])
def test_check_rel_strict_rejects_names_ntfs_cannot_store(bad):
    with pytest.raises(P.UnsafePath):
        P.check_rel(bad, strict=True)
    P.check_rel(bad, strict=False)          # an existing source may still be addressed


def test_check_rel_accepts_normal_names():
    assert P.check_rel("CoserA\\Char_Work/001_a.jpg") == "CoserA/Char_Work/001_a.jpg"
    assert P.check_rel("a/b.shashin-tmp.jpg") == "a/b.shashin-tmp.jpg"
    assert P.check_rel("a/console.jpg") == "a/console.jpg"


def test_root_abs_never_leaves_the_root(tmp_path):
    root = P.Root(str(tmp_path / "lib"))
    assert root.abs("a/b.jpg").startswith(root.native)
    assert root.abs("") == root.native
    for bad in ("../outside/x.jpg", "a/../../x.jpg", "/etc/passwd", "a/b:c"):
        with pytest.raises(P.UnsafePath):
            root.abs(bad)


@pytest.mark.parametrize("op", [
    Op("move", "a/1.jpg", "../../etc/1.jpg"),
    Op("move", "a/1.jpg", "a/1.jpg:stream"),
    Op("move", "a/1.jpg", "a/CON.jpg"),
    Op("move", "a/1.jpg", "a/1.jpg. "),
    Op("move", "../x.jpg", "a/1.jpg"),
    Op("move", "a/1.jpg", "a/1.jpg", dst_area="quar", why="because"),
])
def test_op_shape_rejects_unsafe_paths_and_reasons(op):
    with pytest.raises(ValueError):
        op.validate_shape()


def test_op_shape_accepts_a_quarantine_with_reason():
    Op("move", "a/1.jpg", "a/1.jpg", dst_area="quar", keeper="b/1.jpg", why="version", size=10).validate_shape()


def test_config_rejects_wrong_types(tmp_path):
    t = tmp_path / "s.toml"
    t.write_text('exclude = "Coser/AI stuff"\n', encoding="utf-8")
    with pytest.raises(TypeError):
        Config.load(str(t))
    t.write_text('[cluster]\nknn = "30"\n', encoding="utf-8")
    with pytest.raises(TypeError):
        Config.load(str(t))
    t.write_text('[cluster]\nmin_similarity = 1\nresolution = 2.5\n', encoding="utf-8")
    cfg = Config.load(str(t))                 # int for float is fine; None-default keys accept values
    assert cfg.cluster.min_similarity == 1 and cfg.cluster.resolution == 2.5


def test_exclude_entries_must_name_a_folder():
    cat = Catalog([MediaFile(rel="CoserA/AI stuff/1.jpg", kind="image"),
                   MediaFile(rel="CoserA/Set/1.jpg", kind="image")])
    assert missing_excludes(Config(exclude=["coserA/ai STUFF"]), cat) == []
    assert missing_excludes(Config(exclude=["CoserA/AI  stuff"]), cat) == ["CoserA/AI  stuff"]
    with pytest.raises(ValueError):
        require_excludes(Config(exclude=["CoserA/AI  stuff"]), cat)


def test_cluster_options_default_to_none_and_fall_back():
    from shashin.cluster.constraints import cluster_opt
    cfg = Config()
    assert cfg.cluster.resolution is None
    assert cluster_opt(cfg, "resolution", 1.0) == 1.0
    cfg.cluster.resolution = 4.0
    assert cluster_opt(cfg, "resolution", 1.0) == 4.0
    assert cluster_opt(cfg, "not_a_key", 7) == 7


def test_root_abs_on_windows_style_root_under_posix():
    if os.name == "nt":
        pytest.skip("posix mapping only")
    root = P.Root("C:\\Lib")
    assert root.abs("a/b.jpg") == "/mnt/c/Lib/a/b.jpg"


def test_user_marker_keeps_an_owner_folder_with_download_tags_a_user_folder():
    from shashin.tiers import D, U, TierContext, Tiers
    rels = ["CoserA/CoserA -004- Swimsuit [22P 208M]/1.jpg",
            "CoserA/CoserA -005- Bunny/1.jpg",
            "CoserA/Bunny [30P 149M]/1.jpg",
            "CoserB - Set [20P]/1.jpg"]
    cat = Catalog([MediaFile(rel=r, kind="image") for r in rels])
    plain = Tiers(Config(), TierContext.from_catalog(cat))
    assert plain.of("CoserA/CoserA -004- Swimsuit [22P 208M]") == D
    cfg = Config()
    cfg.tiers.user_marker = r" -\d{3}- "
    t = Tiers(cfg, TierContext.from_catalog(cat))
    assert t.of("CoserA/CoserA -004- Swimsuit [22P 208M]") == U
    assert t.of("CoserA/CoserA -005- Bunny") == U
    assert t.of("CoserA/Bunny [30P 149M]") == D          # no marker: unchanged
    assert t.of("CoserB - Set [20P]") == D                # top level: marker not used
