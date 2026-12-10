#!/usr/bin/env bash
# Fail when a tracked or to-be-committed file contains a private string.
# The strings live outside the repository, one fixed string per line, in
#   ${SHASHIN_PRIVATE:-~/.config/shashin/private_patterns.txt}
# Matching ignores case: real names appear in several spellings.
# Usage: dev/privacy_check.sh [DIR]   (default: the repository root)
set -uo pipefail
DIR="${1:-$(cd "$(dirname "$0")/.." && pwd)}"
PAT="${SHASHIN_PRIVATE:-$HOME/.config/shashin/private_patterns.txt}"
if [ ! -s "$PAT" ]; then echo "privacy: no pattern file at $PAT (skipped)"; exit 0; fi
hits=$(grep -rnIiF -f <(grep -v '^\s*$' "$PAT" | tr -d '\r') "$DIR" \
  --exclude-dir=.git --exclude-dir=__pycache__ --exclude-dir=.pytest_cache \
  --exclude=shashin.toml 2>/dev/null)
if [ -n "$hits" ]; then
  echo "privacy: FAILED, private strings found:"
  echo "$hits" | cut -c1-200
  exit 1
fi
echo "privacy: ok"
