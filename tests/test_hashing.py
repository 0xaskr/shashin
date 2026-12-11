"""Full-content hashing of duplicate candidates on a tmp library."""
from shashin.catalog import scan
from shashin.config import Config
from shashin.hashing import blake, candidates, fill_hashes, identical_groups


def _lib(tmp_path):
    lib = tmp_path / "lib"
    (lib / "CoserA" / "Set1").mkdir(parents=True)
    (lib / "CoserA" / "Set2").mkdir(parents=True)
    (lib / "CoserA" / "Set1" / "1.jpg").write_bytes(b"A" * 100)
    (lib / "CoserA" / "Set2" / "1.jpg").write_bytes(b"A" * 100)       # identical twin
    (lib / "CoserA" / "Set2" / "2.jpg").write_bytes(b"A" * 99 + b"B")  # same size, different
    (lib / "CoserA" / "Set2" / "3.jpg").write_bytes(b"C" * 50)         # unique size
    (lib / "CoserA" / "Set2" / "1.xmp").write_bytes(b"A" * 100)        # sidecar: not hashed
    cfg = Config(library=str(lib), workdir=str(tmp_path / "work"))
    return cfg, scan(cfg)


def test_candidates_are_same_kind_same_size(tmp_path):
    cfg, cat = _lib(tmp_path)
    assert candidates(cat) == ["CoserA/Set1/1.jpg", "CoserA/Set2/1.jpg", "CoserA/Set2/2.jpg"]


def test_fill_and_group(tmp_path):
    cfg, cat = _lib(tmp_path)
    n = fill_hashes(cfg, cat, workers=2)
    assert n == {"hashed": 3, "reused": 0, "errors": 0}
    assert cat["CoserA/Set1/1.jpg"].hash == blake(cfg.lib.abs("CoserA/Set1/1.jpg"))
    assert cat["CoserA/Set2/3.jpg"].hash == ""
    assert identical_groups(cat) == [["CoserA/Set1/1.jpg", "CoserA/Set2/1.jpg"]]
    # a second run reuses fresh hashes
    assert fill_hashes(cfg, cat, workers=2) == {"hashed": 0, "reused": 3, "errors": 0}


def test_stale_hash_is_recomputed(tmp_path):
    cfg, cat = _lib(tmp_path)
    fill_hashes(cfg, cat)
    f = cat["CoserA/Set2/2.jpg"]
    f.mtime += 10
    assert fill_hashes(cfg, cat)["hashed"] == 1


def test_unreadable_file_is_an_error_not_a_hash(tmp_path):
    cfg, cat = _lib(tmp_path)
    (tmp_path / "lib" / "CoserA" / "Set2" / "2.jpg").unlink()
    n = fill_hashes(cfg, cat)
    assert n["errors"] == 1 and cat["CoserA/Set2/2.jpg"].hash == ""


def test_hash_command_keeps_other_catalog_facts(tmp_path, capsys):
    import argparse

    from shashin.catalog import Catalog
    from shashin.commands.hash import run
    cfg, cat = _lib(tmp_path)
    cat["CoserA/Set1/1.jpg"].extra["quality"] = {"resid1": "0.5"}
    path = str(tmp_path / "work" / "catalog.jsonl")
    cat.save(path)
    rc = run(cfg, argparse.Namespace(catalog=path, workers=2, force=False))
    assert rc == 0
    again = Catalog.load(path)
    assert again["CoserA/Set1/1.jpg"].hash == again["CoserA/Set2/1.jpg"].hash != ""
    assert again["CoserA/Set1/1.jpg"].extra["quality"] == {"resid1": "0.5"}
    assert "1 identical groups, 1 extra copies" in capsys.readouterr().out
