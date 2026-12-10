#!/usr/bin/env bash
# Mirror the Windows working copy into the WSL git checkout (one way, no .git).
#   SRC  Windows working copy as seen from WSL   (default below)
#   DST  WSL checkout                            (default ~/projects/shashin)
set -euo pipefail
SRC="${SRC:-/mnt/c/Users/mail/Documents/deepseek-harness/default-workspace/shashin-proj/}"
DST="${DST:-$HOME/projects/shashin/}"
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
