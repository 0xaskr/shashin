#!/usr/bin/env bash
# Run the test suite and a CLI smoke test with the GPU venv (or $PY).
set -uo pipefail
cd "$(dirname "$0")/.."
PY="${PY:-$HOME/shashin-env/venv/bin/python}"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
"$PY" -m pytest -q -p no:cacheprovider "$@"
rc=$?
"$PY" -m shashin --help >/dev/null && echo "cli: ok" || { echo "cli: FAILED"; rc=1; }
exit $rc
