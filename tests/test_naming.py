"""Synthetic unit tests for labels, safe names and mojibake repair.

No real library names: coser/character/set names are "CoserA"/"Alpha", and the
mojibake samples are generated at test time by re-encoding generic clothing
words through the wrong code pages.
"""
from shashin.catalog import Catalog, MediaFile
from shashin.config import Config, NamingCfg
from shashin.naming import (Ctx, ascii_folder_name, base_family, best_decode,
                            char_marker, clean_label, descriptive, english_label,
                            n_strong, n_weak, path_too_long, publisher_index, safe_name,
                            scan_names, sfm_fix, tokens, utf8_probe)


def _moji_big5_cp437() -> str:
    """'內衣' Big5 bytes read as cp437: the classic box-drawing garbage."""
    return "內衣".encode("big5").decode("cp437")


def _moji_gbk_big5() -> str:
    """'內衣' Big5 bytes read as GBK (the gbk>big5 recovery case)."""
    return "內衣".encode("big5").decode("gbk")


def _moji_utf8_gbk() -> str:
    """'制服' UTF-8 bytes read as GBK (UTF-8 read with a legacy code page)."""
    return "制服".encode("utf-8").decode("gbk")


# ====================================================================== labels
def test_base_family():
    cases = {"b_self_cr": "b", "b_1": "b", "Outfit_self": "Outfit", "b_self": "b",
             "b_自拍": "b", "b_11": "b_11", "b_21": "b_21", "Outfit": "Outfit"}
    for fam, want in cases.items():
        assert base_family(fam) == want


def test_tokens():
    assert tokens("AlphaBeta") == {"alpha", "beta"}
    assert tokens("Alpha_Beta_HD_12") == {"alpha", "beta"}
    assert tokens("Cosplay") == set()
    assert tokens(None) == set()
    assert tokens("Beta_Alpha") == {"alpha", "beta"}


def test_english_label():
    assert english_label(["0012_CoserA_Alpha_Beta_12.jpg"], "CoserA") == "Alpha Beta"
    assert english_label(["0424_CoserA_Outfit_1_v2.jpg"], "CoserA") == "Outfit"
    assert english_label(["CoserA - Alpha Beta (12).jpg"], "CoserA") == "Alpha Beta"
    assert english_label(["CoserB_Alpha_Beta_05.jpg"], "CoserB") == "Alpha Beta"
    assert english_label(["IMG_0001.jpg", "0003_CoserA_Outfit_3.jpg"], "CoserA") == "Outfit"


def test_english_label_rejects_unusable_names():
    for name in ("IMG_1234.jpg", "self_01.jpg", "Selfie_3.jpg", "DSC_0042.jpg",
                 "a_1.jpg", "A_1_05.jpg", "b_12.jpg", "角色_01.jpg",
                 "0003_主角_内衣_3.jpg"):
        assert english_label([name], "CoserA") is None


def test_publisher_index():
    assert publisher_index("0424_CoserA_Outfit_1.jpg") == 1
    assert publisher_index("Alpha_14_v1.jpg") == 14
    assert publisher_index("cover.jpg") is None


def test_clean_label_and_descriptive():
    assert clean_label("a<b>:c") == "a b c"
    assert clean_label(" ... ") == "set"
    assert descriptive("Alpha Dress") is True
    assert descriptive("JK") is True
    for bad in ("a", "A 1", "000", "2023 5 1", ""):
        assert descriptive(bad) is False


# ====================================================================== safe names
def test_safe_name_removes_illegal_characters():
    out = safe_name('a<b>:c?d*e|f"g')
    assert not any(ch in '<>:"/\\|?*' for ch in out)
    assert out.startswith("a")
    assert safe_name("normal name.jpg") == "normal name.jpg"
    assert safe_name("  spaced  name  ") == "spaced name"


def test_safe_name_trailing_dots_and_spaces():
    assert safe_name("name. ") == "name"
    assert safe_name("name...") == "name"
    assert safe_name("name.txt ") == "name.txt"


def test_safe_name_reserved_device_names():
    for reserved in ("CON", "con", "PRN", "AUX", "NUL", "COM1", "LPT9", "con.txt"):
        out = safe_name(reserved)
        assert out.startswith("_") and out.lower() != reserved.lower()
    assert safe_name("console.txt") == "console.txt"


def test_safe_name_uses_config_illegal_pattern():
    cfg = Config(naming=NamingCfg(illegal=r"[#]"))
    assert safe_name("a#b", cfg) == "a_b"
    assert safe_name("a<b", cfg) == "a<b"


def test_ascii_folder_name():
    assert ascii_folder_name("café セット") == "cafe"
    assert ascii_folder_name("Alpha Dress") == "Alpha Dress"
    assert ascii_folder_name("水着") == "set"
    assert ascii_folder_name("") == "set"
    assert all(ord(c) < 128 for c in ascii_folder_name("CoserA – Alpha"))


def test_path_too_long():
    assert path_too_long("a/b.jpg", 20) is False
    assert path_too_long("x" * 300, 20) is True
    assert path_too_long("x" * 40, 20, max_path=50) is True
    assert path_too_long("a" * 10, 20, max_path=240) is False


# ====================================================================== mojibake
def test_char_markers():
    assert char_marker("─") == ("strong", "box-drawing")
    assert char_marker("ñ") == ("weak", "cp437/latin-1-glyph")
    assert char_marker("A") == (None, None)
    assert n_strong("ab─") == 1
    assert n_weak("ñª") == 2


def test_decode_cp437_big5():
    moji = _moji_big5_cp437()
    r = best_decode(moji, Ctx([], {}, set()), moji, "dir")
    assert r["decoded"] == "內衣"
    assert r["confidence"] in ("high", "medium")


def test_decode_gbk_big5():
    moji = _moji_gbk_big5()
    r = best_decode(moji, Ctx([], {}, set()), moji, "dir")
    assert r["decoded"] == "內衣"
    assert "big5" in r["method"]


def test_decode_utf8_read_as_legacy():
    moji = _moji_utf8_gbk()
    assert utf8_probe(moji)
    r = best_decode(moji, Ctx([], {}, set()), moji, "dir")
    assert r["decoded"] == "制服"
    assert "utf-8" in r["method"]


def test_legitimate_cjk_is_not_flagged():
    assert not utf8_probe("內衣")
    assert n_strong("內衣") == 0
    assert n_weak("內衣") == 0


def test_sfm_private_use_mapping():
    from shashin.naming import sfm_fix
    assert sfm_fix("Shoot A\uf028") == "Shoot A"
    assert sfm_fix("a\uf022b") == "a：b"
    r = best_decode("Shoot A\uf028", Ctx([], {}, set()), "Shoot A\uf028", "dir")
    assert r["decoded"] == "Shoot A" and r["confidence"] == "high"


# ====================================================================== catalog scan
def _synthetic_catalog():
    moji1, moji2, moji3 = _moji_big5_cp437(), _moji_gbk_big5(), _moji_utf8_gbk()
    files = [
        MediaFile(rel=f"CoserA/Shoot_{moji1}/001.jpg", kind="image", size=10),
        MediaFile(rel=f"CoserA/Shoot_{moji2}/001.jpg", kind="image", size=10),
        MediaFile(rel="CoserA/衣装/001.jpg", kind="image", size=10),   # legitimate CJK
        MediaFile(rel=f"CoserA/衣装/001_{moji3}.jpg", kind="image", size=10),
        MediaFile(rel="CoserA/AI stuff/ok.jpg", kind="image", size=10),
    ]
    return Catalog(files)


def test_scan_names_finds_and_decodes():
    cat = _synthetic_catalog()
    stats = {}
    rows = scan_names(Config(), cat, stats)
    paths = {r.path for r in rows}
    assert "CoserA/衣装" not in paths                       # legit CJK left alone
    by_component = {r.component: r for r in rows}
    assert by_component[f"Shoot_{_moji_big5_cp437()}"].decoded == "Shoot_內衣"
    assert by_component[f"Shoot_{_moji_gbk_big5()}"].decoded == "Shoot_內衣"
    utf8row = by_component[f"001_{_moji_utf8_gbk()}.jpg"]
    assert utf8row.kind == "file" and utf8row.decoded == "001_制服.jpg"
    assert utf8row.decoded_path == "CoserA/衣装/001_制服.jpg"
    # both malformed siblings decode to the same name
    assert "same decoded name as flagged sibling" in by_component[f"Shoot_{_moji_big5_cp437()}"].sibling_conflict
    assert stats["conflicts"] >= 2
    assert stats["flagged"] == len(rows)


def test_scan_names_honours_excluded_folders():
    cat = _synthetic_catalog()
    stats = {}
    rows = scan_names(Config(exclude=["CoserA/AI stuff"]), cat, stats)
    assert all(not r.path.startswith("CoserA/AI stuff") for r in rows)
    assert stats["excluded"] == 2                          # the folder and its file


def test_scan_names_empty_catalog():
    assert scan_names(Config(), Catalog()) == []


def test_namefix_fields_present():
    cat = _synthetic_catalog()
    rows = scan_names(Config(), cat)
    fields = {"kind", "path", "component", "decoded", "method", "confidence",
              "sibling_conflict", "decoded_path", "fragments", "markers",
              "detected_by", "evidence", "alternatives"}
    for r in rows:
        assert fields <= set(vars(r))
        assert r.detected_by in ("strong-marker", "weak-markers", "utf8-probe")
