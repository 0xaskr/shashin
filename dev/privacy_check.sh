#!/usr/bin/env bash
# Fail when a tracked or to-be-committed file contains a private string.
#
# The strings live outside the repository, one fixed string per line, in
#   ${SHASHIN_PRIVATE:-~/.config/shashin/private_patterns.txt}
# Matching ignores case. Every file in DIR is scanned, including binary files
# (embedded text such as a PNG tEXt chunk) and UTF-16 text; file and directory
# names are scanned too. Patterns and text are compared in NFC and NFD spelling,
# and a JSON/JavaScript \uXXXX escape of a pattern counts as a match.
#
# A missing or empty pattern file is an error (exit 2), because a check that
# cannot run must not report success: set SHASHIN_PRIVACY_SKIP=1 to skip it
# deliberately (e.g. a contributor without the local pattern list).
#
# Exit codes: 0 clean or deliberately skipped, 1 private string found, 2 no
# pattern file, 3 no python3.
#
# Usage: dev/privacy_check.sh [DIR]   (default: the repository root)
set -uo pipefail
DIR="${1:-$(cd "$(dirname "$0")/.." && pwd)}"
PAT="${SHASHIN_PRIVATE:-$HOME/.config/shashin/private_patterns.txt}"
if ! command -v python3 >/dev/null 2>&1; then
  echo "privacy: python3 is required"
  exit 3
fi
exec python3 - "$DIR" "$PAT" <<'PY'
import os
import sys
import unicodedata

ROOT, PAT = sys.argv[1], sys.argv[2]
SKIP_DIRS = {".git", "__pycache__", ".pytest_cache"}
SKIP_FILES = {"shashin.toml"}
MAX_HITS = 300


def nfc(s):
    return unicodedata.normalize("NFC", s)


def nfd(s):
    return unicodedata.normalize("NFD", s)


def escaped(s):
    r"""The literal \uXXXX spelling of s's non-ASCII characters (JSON style)."""
    return "".join(f"\\u{ord(c):04x}" if ord(c) > 127 else c for c in s)


def needles(pattern):
    """Every spelling of one pattern that must be searched for (case-folded)."""
    forms = {nfc(pattern), nfd(pattern), escaped(nfc(pattern))}
    return [nfc(f).casefold() for f in forms if f]


def read_patterns(path):
    if not os.path.isfile(path) or os.path.getsize(path) == 0:
        return None
    with open(path, encoding="utf-8-sig", errors="replace") as fh:
        pats = [line.strip("\r\n").strip() for line in fh]
    pats = [p for p in pats if p]
    return pats or None


def text_views(raw):
    """Decoded text of one file, one view per plausible encoding.

    Latin-1 is the fallback that also reveals plain ASCII embedded in a binary
    file; UTF-16 is detected by BOM or by the NUL pattern of its ASCII run.
    """
    views = []
    if raw.startswith(b"\xef\xbb\xbf"):
        try:
            views.append(raw.decode("utf-8-sig"))
        except UnicodeDecodeError:
            pass
    elif raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        try:
            views.append(raw.decode("utf-16"))
        except UnicodeDecodeError:
            pass
    else:
        if b"\x00" in raw[:4096] and raw.count(b"\x00") > len(raw) // 8:
            for enc in ("utf-16-le", "utf-16-be"):
                try:
                    views.append(raw.decode(enc))
                    break
                except UnicodeDecodeError:
                    continue
        try:
            views.append(raw.decode("utf-8"))
        except UnicodeDecodeError:
            pass
        views.append(raw.decode("latin-1"))
    return views


def line_of(text, pos):
    return text.count("\n", 0, pos) + 1


def main():
    pats = read_patterns(PAT)
    if pats is None:
        if os.environ.get("SHASHIN_PRIVACY_SKIP") == "1":
            print(f"privacy: skipped, no pattern file at {PAT} (SHASHIN_PRIVACY_SKIP=1)")
            return 0
        print(f"privacy: no pattern file at {PAT} (set SHASHIN_PRIVACY_SKIP=1 to skip)")
        return 2
    needles_by_pattern = [(i + 1, needles(p)) for i, p in enumerate(pats)]
    pattern_real = os.path.realpath(PAT)

    hits = set()         # formatted hit lines (one per file/kind/line/pattern)
    files_with_hits = set()
    for dp, dn, fn in os.walk(ROOT):
        dn[:] = sorted(d for d in dn if d not in SKIP_DIRS)
        for name in sorted(fn):
            full = os.path.join(dp, name)
            if name in SKIP_FILES or os.path.realpath(full) == pattern_real:
                continue
            rel = os.path.relpath(full, ROOT).replace(os.sep, "/")
            names = [nfc(rel).casefold(), nfd(rel).casefold()]
            for idx, forms in needles_by_pattern:
                name_hit = any(needle in variant
                               for variant in names for needle in forms)
                if name_hit:
                    hits.add(f"{rel}: name: pattern #{idx}")
                    files_with_hits.add(rel)
                    break
            try:
                with open(full, "rb") as fh:
                    raw = fh.read()
            except OSError:
                continue
            for text in text_views(raw):
                folded = [nfc(text).casefold(), nfd(text).casefold()]
                for idx, forms in needles_by_pattern:
                    found = None
                    for variant in folded:
                        for needle in forms:
                            pos = variant.find(needle)
                            if pos >= 0:
                                found = (text, pos)
                                break
                        if found:
                            break
                    if found:
                        hits.add(f"{rel}:{line_of(*found)}: pattern #{idx}")
                        files_with_hits.add(rel)
    if not hits:
        print("privacy: ok")
        return 0
    ordered = sorted(hits)
    print(f"privacy: FAILED, {len(hits)} hit(s) in {len(files_with_hits)} file(s):")
    for line in ordered[:MAX_HITS]:
        print(line)
    if len(ordered) > MAX_HITS:
        print(f"... {len(ordered) - MAX_HITS} more hit(s) not shown")
    return 1


if __name__ == "__main__":
    sys.exit(main())
PY
