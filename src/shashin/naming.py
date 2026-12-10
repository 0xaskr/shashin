"""Set labels, mojibake repair and safe file names.

Three deterministic jobs live here because they all decide how a name should
read, and all of them are better verified by tests than by inspection:

* **labels** - readable English set labels from a set's own file names
  (``english_label``), the publisher's trailing number (``publisher_index``)
  and a folder-name content gate (``descriptive``);
* **safe names** - Windows filesystem limits: illegal characters, trailing dots
  and spaces, reserved device names, ASCII-only new folder names and the path
  length budget;
* **mojibake** - names that were written in one code page and read in another.
  ``scan_names`` walks the catalog, flags suspicious names, recovers the
  original text by re-encoding with the code page that produced the garbage and
  decoding with the one that should have been used, and corroborates the result
  against sibling, ancestor and library names.

Detection is generic: strong markers (box drawing, private-use, Hebrew, Arabic,
Cyrillic, Greek, CJK compatibility or vertical forms, U+FFFD, control
characters, the Services-for-Macintosh private-use range), weak markers (two or
more cp437/Latin-1 upper-half glyphs or halfwidth katakana), and a UTF-8 probe
for text read with a legacy code page. Legitimate kana, kanji and accented Latin
names carry none of these and are left alone. Nothing here touches the
filesystem; ``scan_names`` works from a :class:`~shashin.catalog.Catalog`.

Confidence follows the validated ``v3_name_fix`` script: ``high`` when the decode
is clean, mostly common characters and every decoded CJK word of two or more
characters is corroborated; ``medium`` when clean but not corroborated; ``low``
for a partial decode; ``none`` when nothing decodes it. Weak-only candidates are
kept only when their decode is high confidence (accented Latin names stay
untouched).
"""
from __future__ import annotations

import collections
import difflib
import itertools
import re
import unicodedata
from dataclasses import dataclass

from . import paths as P

# ================================================================ constants
# Windows forbids these characters in a name; the default matches NamingCfg.
ILLEGAL_RX = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
ILLEGAL = set('<>:"/\\|?*')
RESERVED = {"CON", "PRN", "AUX", "NUL"} | {f"COM{i}" for i in range(1, 10)} \
    | {f"LPT{i}" for i in range(1, 10)}
MAX_PATH_DEFAULT = 240          # NamingCfg.max_path default (Windows MAX_PATH headroom)
LABEL_MAX = 70                  # clean_label truncation length

# Generic English words that say nothing about a set; never a label.
STOP = {"cosplay", "the", "of", "no", "hd", "min", "set", "gif", "cover",
        "self", "selfie", "jpg", "png"}

# Generic clothing words used only as a last-resort corroboration of a decoded
# CJK word; real library names never appear in code.
KNOWN_WORDS = {"內衣", "内衣", "泳装", "泳裝", "女仆", "女僕", "制服", "睡衣"}

# ---- mojibake machinery (ported from v3_name_fix) ---------------------------
ENCODERS = ["cp437", "cp850", "cp866", "cp1251", "cp1252", "cp1255", "latin-1",
            "cp932", "gbk", "big5", "utf-8"]
DECODERS = ["big5", "cp950", "big5hkscs", "gbk", "gb18030", "cp932", "shift_jis", "utf-8"]
FAMILY = {"gbk": "gb", "gb18030": "gb", "big5": "b5", "cp950": "b5", "big5hkscs": "b5",
          "cp932": "sj", "shift_jis": "sj"}
PREFERRED = ["cp437>big5", "gbk>big5", "utf-8>gbk", "cp437>gbk", "gbk>utf-8", "cp932>utf-8",
             "big5>utf-8", "cp1252>utf-8", "latin-1>utf-8", "cp932>gbk", "cp932>big5",
             "gbk>cp932", "big5>gbk", "big5>cp932", "utf-8>big5", "utf-8>cp932"]
METHODS = PREFERRED + [f"{e}>{d}" for e in ENCODERS for d in DECODERS
                       if e != d and FAMILY.get(e, e) != FAMILY.get(d, d)
                       and f"{e}>{d}" not in PREFERRED]
STRATS = ("whole", "enc-runs", "nonascii-runs", "marker-runs")

CP437_HIGH = set(bytes(range(0x80, 0x100)).decode("cp437"))
STRONG = [
    (0xF001, 0xF029, "sfm-private-use"),
    (0x2500, 0x259F, "box-drawing"),
    (0xE000, 0xF8FF, "private-use"),
    (0xF0000, 0x10FFFF, "private-use"),
    (0x0590, 0x05FF, "hebrew"),
    (0x0600, 0x06FF, "arabic"),
    (0x0400, 0x052F, "cyrillic"),
    (0x0370, 0x03FF, "greek"),
    (0x0250, 0x02AF, "ipa"),
    (0xFE10, 0xFE1F, "vertical-form"),
    (0xFE30, 0xFE4F, "cjk-compat-form"),
    (0xFFFD, 0xFFFD, "replacement-char"),
    (0x0000, 0x001F, "control"),
    (0x007F, 0x009F, "control"),
]
NOT_WEAK = set("·×°\u00a0")
WEAK = (CP437_HIGH | {chr(c) for c in range(0xA1, 0x100)}
        | {chr(c) for c in range(0xFF61, 0xFFA0)}) - NOT_WEAK
SFM_CHARS = '"*:<>?\\|'                      # U+F020 .. U+F027
FULLWIDTH = {c: chr(ord(c) + 0xFEE0) for c in SFM_CHARS}
EA = "\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff"
EA_RUN = re.compile(f"[{EA}]{{2,}}")


# ================================================================ labels
def publisher_index(name: str):
    """The number the publisher gave this file, or None.

    A bulk rename may have put a running prefix in front ("0424_..."), so that
    prefix is stripped before reading the trailing number. Version markers
    ("_v1", "_min") are not indices.
    """
    stem = re.sub(r"^\d{2,5}[_\-\s.]+", "", P.stem(name) or name)
    stem = re.sub(r"[_\-\s]+(v\d{1,2}|min)$", "", stem, flags=re.I)
    m = re.search(r"(\d{1,4})\)?$", stem)
    return int(m.group(1)) if m else None


def clean_label(s: str) -> str:
    """A folder-label form: illegal characters become spaces, tidy and short."""
    s = ILLEGAL_RX.sub("_", str(s or "")).replace("_", " ").strip(" ._-")
    s = re.sub(r"\s+", " ", s)
    return s[:LABEL_MAX] or "set"


def descriptive(label: str) -> bool:
    """Is this label fit to become a folder name under the coser/character scheme?

    The folder must say what the set is: "Yelan Dress", "Sakamata Chloe" and
    "JK" do; "a", "A 1", "000" and "2023 5 1" are internal codes from the
    publisher's filenames and would produce meaningless folders. Those sets are
    real, so the caller reports them for the user to name instead.
    """
    core = re.sub(r"[\s_\-]+", "", str(label or ""))
    letters = [ch for ch in core if ch.isalpha()]
    if len(letters) < 2:
        return False
    if re.fullmatch(r"[A-Za-z]\d+", core):       # a single leading letter + digits = code
        return False
    return True


def tokens(s: str) -> set:
    """Lower-case word tokens of a label, minus stop words and numbers."""
    s = re.sub(r"([a-z])([A-Z])", r"\1 \2", s or "")
    ts = {t for t in re.split(r"[^0-9a-zA-Z]+", s.lower()) if t and not t.isdigit()}
    return ts - STOP


def base_family(fam: str) -> str:
    """'b_self_cr' and 'b_1' are the main and selfie halves of one set."""
    f = re.sub(r"[_\-\s]*(self([_\-\s]+[a-z]{1,3})?|自拍)$", "", fam, flags=re.I)
    f = re.sub(r"_1$", "", f)
    return f or fam


def english_label(names, coser: str):
    """A readable English set label from the set's own file names, or None."""
    for n in list(names)[:6]:
        stem = P.stem(n) or n
        stem = re.sub(r"^\d{2,5}[_\-\s.]+", "", stem)
        stem = re.sub(r"[_\-\s]+(v\d{1,2}|min)$", "", stem, flags=re.I)
        stem = re.sub(r"[_\-\s(（]*\d{1,4}\)?$", "", stem)
        if coser:
            stem = re.sub(re.escape(coser), "", stem, flags=re.I)
        lab = " ".join(w for w in re.split(r"[_\s]+", stem) if w).strip(" -_.")
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9 '&.\-]{2,60}", lab):
            continue
        if sum(ch.isalpha() for ch in lab) < 3 or re.fullmatch(r"[A-Za-z]( \w{1,2})?", lab):
            continue
        if re.fullmatch(r"(self|selfie|img|dsc|sm)( \w+)?", lab, re.I):
            continue
        return lab
    return None


# ================================================================ safe names
def safe_name(s: str, cfg=None) -> str:
    """Make ``s`` a legal single Windows path component.

    Illegal characters (``cfg.naming.illegal``, the default is the Windows set)
    become underscores, trailing dots and spaces are dropped, and reserved
    device names (CON, PRN, AUX, NUL, COM1.., LPT1..) are prefixed with an
    underscore. Returns '' when nothing legal remains; callers pick a fallback.
    """
    naming = getattr(cfg, "naming", None)
    pattern = getattr(naming, "illegal", "") or ILLEGAL_RX.pattern
    s = unicodedata.normalize("NFC", str(s or ""))
    s = re.sub(pattern, "_", s)
    s = re.sub(r"\s+", " ", s).strip()
    s = s.rstrip(" .")
    if not s:
        return ""
    if s.split(".", 1)[0].strip().upper() in RESERVED:
        s = "_" + s
    return s


def ascii_folder_name(label: str) -> str:
    """An ASCII-only folder name from a label (new folders stay ASCII).

    Diacritics are decomposed away ("cafe"), other non-ASCII characters are
    dropped rather than transliterated, and the result is passed through
    :func:`safe_name`; an empty result becomes "set".
    """
    s = unicodedata.normalize("NFKD", str(label or ""))
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = s.encode("ascii", "ignore").decode("ascii")
    s = re.sub(r"[^A-Za-z0-9 _.-]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip(" ._-")
    return safe_name(s[:LABEL_MAX]) or "set"


def path_too_long(rel: str, root_len: int, max_path: int | None = None) -> bool:
    """Would ``root_len + '/rel'`` exceed the Windows path budget?

    Callers pass ``cfg.naming.max_path`` (default 240 = MAX_PATH minus headroom).
    """
    limit = int(max_path) if max_path else MAX_PATH_DEFAULT
    r = str(rel or "").replace("\\", "/").strip("/")
    return int(root_len) + 1 + len(r) > limit


# ================================================================ mojibake
def char_marker(ch: str):
    """Classify one character as ('strong'|'weak', category) or (None, None)."""
    o = ord(ch)
    for lo, hi, cat in STRONG:
        if lo <= o <= hi:
            return "strong", cat
    if ch in WEAK:
        return "weak", "halfwidth-kana" if o >= 0xFF61 else "cp437/latin-1-glyph"
    return None, None


def cjk(ch: str) -> bool:
    o = ord(ch)
    return (0x3400 <= o <= 0x4DBF or 0x4E00 <= o <= 0x9FFF or 0xF900 <= o <= 0xFAFF
            or 0x20000 <= o <= 0x3FFFF)


def east_asian(ch: str) -> bool:
    o = ord(ch)
    return cjk(ch) or 0x3040 <= o <= 0x30FF or 0x31F0 <= o <= 0x31FF or 0xAC00 <= o <= 0xD7AF


def clean_char(ch: str) -> bool:
    """Is this character acceptable in a decoded name (no suspicious glyphs)?"""
    o = ord(ch)
    if 0x20 <= o < 0x7F:
        return ch not in ILLEGAL
    if east_asian(ch) or 0x3000 <= o <= 0x303F or 0xFF01 <= o <= 0xFF5E:
        return True
    if 0x2010 <= o <= 0x2027 or 0x2030 <= o <= 0x205E or 0x2160 <= o <= 0x217F:
        return True
    if 0x2460 <= o <= 0x24FF or 0x2600 <= o <= 0x27BF:
        return True
    return ch in "·×～￥"


def is_common(ch: str) -> bool:
    """A CJK character in GB2312 or in Big5 level 1.

    Garbage decodes lean on rare characters; real names mostly do not.
    """
    if not cjk(ch):
        return True
    try:
        ch.encode("gb2312")
        return True
    except UnicodeError:
        pass
    try:
        b = ch.encode("big5")
    except UnicodeError:
        return False
    return len(b) == 2 and 0xA440 <= (b[0] << 8 | b[1]) <= 0xC67E


def marker_counts(name: str) -> collections.Counter:
    c: collections.Counter = collections.Counter()
    for ch in name:
        lvl, cat = char_marker(ch)
        if lvl:
            c[(lvl, cat)] += 1
    return c


def n_strong(name: str) -> int:
    return sum(1 for ch in name if char_marker(ch)[0] == "strong")


def n_weak(name: str) -> int:
    return sum(1 for ch in name if char_marker(ch)[0] == "weak")


# Windows cp936 user-defined areas -> private use (first code point, lead byte
# range, trail byte ranges); Python's gbk codec lacks this mapping.
UDA = [(0xE000, 0xAA, 0xAF, [(0xA1, 0xFE)]),
       (0xE234, 0xF8, 0xFE, [(0xA1, 0xFE)]),
       (0xE4C6, 0xA1, 0xA7, [(0x40, 0x7E), (0x80, 0xA0)])]


def _uda_bytes(o: int):
    for base, lo, hi, trails in UDA:
        per = sum(b - a + 1 for a, b in trails)
        if base <= o < base + (hi - lo + 1) * per:
            k = o - base
            lead, t = lo + k // per, k % per
            for a, b in trails:
                if t <= b - a:
                    return bytes([lead, a + t])
                t -= b - a + 1
    return None


def encode(s: str, enc: str) -> bytes:
    """Encode with ``enc``, adding the Windows cp936 user-defined-area mapping."""
    if enc != "gbk":
        return s.encode(enc)
    out = bytearray()
    for ch in s:
        try:
            out += ch.encode("gbk")
        except UnicodeEncodeError:
            b = _uda_bytes(ord(ch))
            if b is None:
                raise
            out += b
    return bytes(out)


_ENC_OK: dict[tuple[str, str], bool] = {}


def can_enc(ch: str, enc: str) -> bool:
    k = (ch, enc)
    if k not in _ENC_OK:
        try:
            encode(ch, enc)
            _ENC_OK[k] = True
        except UnicodeError:
            _ENC_OK[k] = False
    return _ENC_OK[k]


def pieces(name: str, enc: str, strategy: str):
    """Cover the name with (text, decode?) pieces for one of four segmentations."""
    if strategy == "whole":
        return [(name, True)]
    if strategy == "enc-runs":
        flag = lambda ch: can_enc(ch, enc)  # noqa: E731
    else:
        flag = lambda ch: ord(ch) > 0x7F  # noqa: E731
    out = [("".join(g), k) for k, g in itertools.groupby(name, key=flag)]
    if strategy == "enc-runs":
        out = [(t, f and any(ord(c) > 0x7F for c in t)) for t, f in out]
    elif strategy == "marker-runs":
        out = [(t, f and any(char_marker(c)[0] for c in t)) for t, f in out]
    return out


def decode_variant(name: str, method: str, strategy: str):
    """Try one (wrong code page > right code page) pair; None when it is a no-op."""
    enc, dec = method.split(">")
    res, changed = [], []
    for text, flag in pieces(name, enc, strategy):
        if not flag:
            res.append(text)
            continue
        try:
            new = encode(text, enc).decode(dec)
        except (UnicodeError, LookupError):
            return None
        res.append(new)
        if new != text:
            changed.append((text, new))
    out = "".join(res)
    if out == name or not changed:
        return None
    return out, changed


def cheap_eval(out: str, changed) -> dict:
    """Score one decoded candidate: cleanness, remaining markers, commonness."""
    new_text = "".join(n for _, n in changed)
    ea = [c for c in new_text if east_asian(c)]
    strong_left, weak_left = n_strong(out), n_weak(out)
    illegal = any(c in ILLEGAL or ord(c) < 0x20 for c in out) or out != out.rstrip(" .")
    clean = bool(ea) and all(clean_char(c) for c in new_text) and strong_left == 0 and not illegal
    common = sum(map(is_common, ea)) / len(ea) if ea else 0.0
    return {"clean": clean, "strong_left": strong_left, "weak_left": weak_left,
            "common": common, "change": sum(len(o) for o, _ in changed)}


def sfm_fix(name: str) -> str:
    """Replace Services-for-Macintosh private-use characters by their intent."""
    out = []
    for ch in name:
        o = ord(ch)
        if o == 0xF028:
            out.append(" ")
        elif o == 0xF029:
            out.append(".")
        elif 0xF020 <= o <= 0xF027:
            out.append(FULLWIDTH[SFM_CHARS[o - 0xF020]])
        elif 0xF001 <= o <= 0xF01F:
            out.append("")
        else:
            out.append(ch)
    return "".join(out).rstrip(" .")


def sfm_note(name: str) -> str:
    parts = []
    for ch in sorted({c for c in name if 0xF001 <= ord(c) <= 0xF029}):
        o = ord(ch)
        what = ("trailing space" if o == 0xF028 else "trailing period" if o == 0xF029
                else repr(SFM_CHARS[o - 0xF020]) if o >= 0xF020 else f"control 0x{o - 0xF000:02X}")
        parts.append(f"U+{o:04X} = {what}")
    return ("Services-for-Macintosh private-use mapping of a character NTFS cannot store ("
            + ", ".join(parts) + ")")


def fragments(a: str, b: str) -> str:
    """Compact diff of a mojibake name and its decode: 'a→b; c→d'."""
    ops = difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes()
    return "; ".join(f"{a[i1:i2]!s}→{b[j1:j2]!s}" for t, i1, i2, j1, j2 in ops if t != "equal")


# ---------------------------------------------------------------- corroboration
def leaf(rel: str) -> str:
    return rel.rsplit("/", 1)[-1]


def parent_of(rel: str) -> str:
    return rel.rsplit("/", 1)[0] if "/" in rel else ""


class Ctx:
    """Library-wide name context used to corroborate a decoded word."""

    def __init__(self, entries, children, flagged):
        self.children = children
        self.flagged = flagged
        self.first: dict[str, str] = {}
        for _, rel in entries:
            self.first.setdefault(leaf(rel), rel)
        self.vocab = [n for n in self.first if n not in flagged]
        self.bigrams: set[str] = set()
        for n in self.vocab:
            for run in EA_RUN.findall(n):
                self.bigrams.update(run[i:i + 2] for i in range(len(run) - 1))
        self.cache: dict[str, str | None] = {}

    def library(self, w: str):
        """The first unflagged library name that contains ``w`` (bigram prefilter)."""
        if w not in self.cache:
            hit = None
            if all(w[i:i + 2] in self.bigrams for i in range(len(w) - 1)):
                hit = next((self.first[n] for n in self.vocab if w in n), None)
            self.cache[w] = hit
        return self.cache[w]

    def corroborate(self, w: str, rel: str, kind: str) -> list[str]:
        """Evidence that a decoded word exists in a related name."""
        ev = []
        for n, _ in self.children.get(parent_of(rel), []):
            if n not in self.flagged and w in n:
                ev.append(f"sibling '{n}'")
                break
        if not ev:
            for c in reversed(rel.split("/")[:-1]):
                if c not in self.flagged and w in c:
                    ev.append(f"ancestor '{c}'")
                    break
        if not ev and kind == "dir":
            for n, _ in self.children.get(rel, []):
                if n not in self.flagged and w in n:
                    ev.append(f"child '{n}'")
                    break
        if w in KNOWN_WORDS:
            ev.append("known word")
        if len(ev) < 2:
            lib = self.library(w)
            if lib:
                ev.append(f"library '{lib}'")
        return ev


def best_decode(name: str, ctx: Ctx, rel: str, kind: str) -> dict:
    """Decode one suspicious name and grade the result."""
    pre, base, notes = "", name, []
    if any(0xF001 <= ord(c) <= 0xF029 for c in name):
        base, pre = sfm_fix(name), "sfm-private-use"
        notes.append(sfm_note(name))
        if n_strong(base) == 0 and n_weak(base) < 2:
            return {"decoded": base, "method": pre, "confidence": "high",
                    "evidence": notes[0], "alternatives": ""}
    variants: dict[str, dict] = {}
    for mi, method in enumerate(METHODS):
        for strat in STRATS:
            v = decode_variant(base, method, strat)
            if v is None:
                continue
            out, changed = v
            ce = cheap_eval(out, changed)
            key = (ce["clean"], -ce["strong_left"], round(ce["common"], 1), -ce["weak_left"],
                   -ce["change"], -mi)
            if out not in variants or key > variants[out]["key"]:
                variants[out] = dict(ce, key=key, method=method, changed=changed, out=out)
    clean = [v for v in variants.values() if v["clean"]]
    for v in clean:
        words = [w for _, n in v["changed"] for w in EA_RUN.findall(n)]
        v["words"] = [(w, ctx.corroborate(w, rel, kind)) for w in words]
        n_corr = sum(1 for _, e in v["words"] if e)
        n_unc = len(v["words"]) - n_corr
        v["all_corr"] = bool(v["words"]) and n_unc == 0
        v["rank"] = (v["all_corr"], n_corr, -n_unc, round(v["common"], 1), -v["weak_left"],
                     -v["change"], v["key"][-1])
    method_of = lambda v: "+".join(x for x in (pre, v["method"]) if x)  # noqa: E731
    if clean:
        clean.sort(key=lambda v: v["rank"], reverse=True)
        b = clean[0]
        conf = "high" if b["all_corr"] and b["common"] >= 0.6 else "medium"
        evid = "; ".join(f"{w}: {', '.join(e) if e else 'not found'}" for w, e in b["words"])
        evid = evid or "no decoded CJK word of 2+ characters to check"
        if b["common"] < 0.6:
            evid += f"; only {b['common']:.0%} common characters"
        alts = " | ".join(f"{method_of(v)}: {v['out']}" for v in clean[1:4])
        return {"decoded": b["out"], "method": method_of(b), "confidence": conf,
                "evidence": "; ".join(notes + [evid]), "alternatives": alts}
    s0 = n_strong(base)
    part = [v for v in variants.values() if v["strong_left"] < s0]
    if part:
        b = max(part, key=lambda v: v["key"])
        return {"decoded": b["out"], "method": method_of(b), "confidence": "low",
                "evidence": "; ".join(notes + [f"{b['strong_left']} suspicious characters remain"]),
                "alternatives": ""}
    if pre:
        return {"decoded": base, "method": pre, "confidence": "low",
                "evidence": "; ".join(notes + ["other suspicious characters remain"]),
                "alternatives": ""}
    return {"decoded": "", "method": "", "confidence": "none",
            "evidence": "no code-page pair gives a cleaner name", "alternatives": ""}


def utf8_probe(name: str) -> bool:
    """Is this name UTF-8 text that was read through a legacy code page?"""
    if all(ord(c) < 0x80 for c in name):
        return False
    for enc in ("gbk", "cp932", "big5"):
        v = decode_variant(name, f"{enc}>utf-8", "nonascii-runs")
        if v and cheap_eval(*v)["clean"]:
            return True
    return False


# ================================================================ catalog scan
@dataclass
class NameFix:
    """One flagged name and the recovery attempt."""

    kind: str                       # 'dir' | 'file'
    path: str                       # library-relative path, '/'-separated
    component: str                  # the flagged name itself
    decoded: str = ""
    method: str = ""
    confidence: str = "none"
    sibling_conflict: str = ""
    decoded_path: str = ""
    fragments: str = ""
    markers: str = ""
    detected_by: str = ""
    evidence: str = ""
    alternatives: str = ""


def _excluded(rel: str, prefixes) -> bool:
    return any(P.is_under(rel, p) for p in prefixes)


def catalog_entries(cfg, cat):
    """Build the ``(entries, children, excluded)`` view of a catalog for the scan."""
    prefixes = [P.rel(p) for p in (getattr(cfg, "exclude", None) or []) if P.rel(p)]
    entries, children = [], collections.defaultdict(list)
    excluded = 0
    for d in cat.folders():
        if _excluded(d, prefixes):
            excluded += 1
            continue
        entries.append(("dir", d))
        children[parent_of(d)].append((leaf(d), "dir"))
    for f in cat.files.values():
        if _excluded(f.rel, prefixes):
            excluded += 1
            continue
        entries.append(("file", f.rel))
        children[f.folder].append((getattr(f, "name", leaf(f.rel)), "file"))
    entries.sort(key=lambda e: (e[0], e[1]))
    return entries, children, excluded


def _decode_path(rel: str, dec: dict[str, str]) -> str:
    """Apply flagged component decodes along a path (outermost first)."""
    parts, out = rel.split("/"), []
    for i, p in enumerate(parts):
        out.append(dec.get("/".join(parts[:i + 1]), p))
    return "/".join(out)


def _content_hash(cfg, f, cache: dict) -> str:
    """Content hash of a catalogued file, read on demand (only for compared dirs)."""
    h = getattr(f, "hash", "") or ""
    if h or cfg is None:
        return h
    rel = getattr(f, "rel", "")
    if rel not in cache:
        try:
            import hashlib
            d = hashlib.blake2b(digest_size=20)
            with open(cfg.lib.abs(rel), "rb") as fh:
                while True:
                    b = fh.read(1 << 22)
                    if not b:
                        break
                    d.update(b)
            cache[rel] = d.hexdigest()
        except (OSError, ValueError):
            cache[rel] = ""
    return cache[rel]


def _contents(cfg, cat, decoded_dir: str, dec: dict[str, str],
              cache: dict) -> dict[str, tuple[int, str]]:
    """Decoded relative contents of a folder: inner path -> (size, content hash)."""
    prefix = decoded_dir + "/"
    res: dict[str, tuple[int, str]] = {}
    for f in cat.files.values():
        dp = _decode_path(f.rel, dec)
        if dp.startswith(prefix):
            res[dp[len(prefix):].lower()] = (f.size, _content_hash(cfg, f, cache))
    return res


def _compare_contents(cfg, cat, a: str, b: str, dec: dict[str, str], cache: dict) -> str:
    A = _contents(cfg, cat, _decode_path(a, dec), dec, cache)
    B = _contents(cfg, cat, _decode_path(b, dec), dec, cache)
    same = set(A) & set(B)
    size_eq = sum(1 for k in same if A[k][0] == B[k][0])
    hash_eq = sum(1 for k in same if A[k][1] and A[k][1] == B[k][1])
    hashed = sum(1 for k in same if A[k][1] and B[k][1])
    extra = (f", {hash_eq} of {hashed} hashed media byte-identical" if hashed
             else ", no content hashes available")
    return (f"contents {len(A)} vs {len(B)} files: {len(same)} same decoded names, "
            f"{size_eq} same size{extra}")


def scan_names(cfg, cat, stats: dict | None = None) -> list[NameFix]:
    """Find and decode suspicious names in a catalog.

    Returns one :class:`NameFix` per flagged name (also the dropped weak/UTF-8
    candidates are excluded exactly as in the validated script: weak-only names
    need a high-confidence decode, UTF-8-probe names at least medium). ``stats``,
    when a dict is passed, is filled with counts for the CLI report.
    """
    st = stats if stats is not None else {}
    entries, children, excluded = catalog_entries(cfg, cat)
    st["excluded"] = excluded
    st["dirs"] = sum(1 for k, _ in entries if k == "dir")
    st["files"] = sum(1 for k, _ in entries if k == "file")

    # 1. candidates
    cand: dict[str, tuple[str, str, str]] = {}
    nfd = []
    for kind, rel in entries:
        name = leaf(rel)
        if unicodedata.normalize("NFC", name) != name:
            nfd.append(rel)
        if n_strong(name):
            how = "strong-marker"
        elif n_weak(name) >= 2:
            how = "weak-markers"
        elif utf8_probe(name):
            how = "utf8-probe"
        else:
            continue
        cand[rel] = (kind, name, how)
    flagged = {c[1] for c in cand.values()}
    st["nfd"] = len(nfd)
    ctx = Ctx(entries, children, flagged)

    # 2. decode
    rows: list[NameFix] = []
    dropped = []
    for rel, (kind, name, how) in sorted(cand.items()):
        r = best_decode(name, ctx, rel, kind)
        if how == "weak-markers" and r["confidence"] != "high":
            dropped.append((rel, r["decoded"], r["confidence"]))
            continue
        if how == "utf8-probe" and r["confidence"] not in ("high", "medium"):
            dropped.append((rel, r["decoded"], r["confidence"]))
            continue
        mk = marker_counts(name)
        rows.append(NameFix(
            kind=kind, path=rel, component=name, decoded=r["decoded"],
            method=r["method"], confidence=r["confidence"],
            fragments=fragments(name, r["decoded"]) if r["decoded"] else "",
            markers=", ".join(f"{categ}×{n}" for (_, categ), n in sorted(mk.items())),
            detected_by=how, evidence=r["evidence"], alternatives=r["alternatives"]))
    st["flagged"] = len(cand)
    st["dropped"] = len(dropped)

    # 3. decoded paths
    dec = {r.path: r.decoded for r in rows if r.decoded}
    for r in rows:
        r.decoded_path = _decode_path(r.path, dec) if r.decoded else ""

    # 4. sibling conflicts (case-insensitive, as on NTFS)
    hcache: dict[str, str] = {}
    by_parent: dict[str, list[NameFix]] = collections.defaultdict(list)
    for r in rows:
        by_parent[parent_of(r.path)].append(r)
    for par, rs in by_parent.items():
        flagged_here = {r.component for r in rs}
        for r in rs:
            if not r.decoded:
                continue
            want = r.decoded.lower()
            notes = []
            for n, k in children.get(par, []):
                if n in flagged_here or n.lower() != want:
                    continue
                note = f"exists: {k} '{n}'"
                if k == "dir" and r.kind == "dir":
                    note += "; " + _compare_contents(
                        cfg, cat, r.path, (par + "/" if par else "") + n, dec, hcache)
                notes.append(note)
            for o in rs:
                if o is r or not o.decoded or o.decoded.lower() != want:
                    continue
                note = f"same decoded name as flagged sibling '{o.component}'"
                if o.kind == "dir" and r.kind == "dir":
                    note += "; " + _compare_contents(cfg, cat, r.path, o.path, dec, hcache)
                notes.append(note)
            r.sibling_conflict = " | ".join(notes)

    st["by_confidence"] = dict(collections.Counter(r.confidence for r in rows))
    st["by_kind"] = dict(collections.Counter((r.kind, r.confidence) for r in rows))
    st["by_method"] = dict(collections.Counter(r.method for r in rows))
    st["by_detection"] = dict(collections.Counter(r.detected_by for r in rows))
    st["conflicts"] = sum(1 for r in rows if r.sibling_conflict)
    rows.sort(key=lambda r: (r.kind, r.path))
    return rows
