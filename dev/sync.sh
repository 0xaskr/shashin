#!/usr/bin/env bash
# Mirror a working copy into the git checkout (one way, no .git).
#   SHASHIN_WC    working copy, e.g. a Windows folder seen from WSL (/mnt/c/...)
#   SHASHIN_REPO  git checkout (default ~/projects/shashin)
set -euo pipefail
SRC="${SHASHIN_WC:?set SHASHIN_WC to the working copy}"
SRC="${SRC%/}/"
DST="${SHASHIN_REPO:-$HOME/projects/shashin}"
DST="${DST%/}/"
mkdir -p "$DST"
rsync -a --delete --checksum \
  --exclude '.git/' --exclude '__pycache__/' --exclude '.pytest_cache/' --exclude '*.egg-info/' \
  --exclude 'shashin.toml' \
  "$SRC" "$DST"
# files written from Windows may carry CRLF; normalise text files
find "$DST" -path "$DST.git" -prune -o -type f \( -name '*.py' -o -name '*.md' -o -name '*.toml' \
  -o -name '*.sh' -o -name '*.txt' -o -name '*.cfg' -o -name '.git*' \) -print0 | xargs -0 sed -i 's/\r$//'
chmod +x "$DST"dev/*.sh 2>/dev/null || true
echo "synced $SRC -> $DST"
