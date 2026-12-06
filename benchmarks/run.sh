#!/usr/bin/env bash
# Run the TPFA/MPFA benchmark cases, one process per case, and write
# [{"name", "times", "peak_mb"}, ...] to the JSON file given as argument.
# Requires the `_mpxa*.so` of a Release build in src/mpxa.
set -euo pipefail
out=${1:?usage: run.sh OUTPUT.json}
here=$(cd "$(dirname "$0")" && pwd)
root=$(dirname "$here")
export PYTHONPATH="$root/src${PYTHONPATH:+:$PYTHONPATH}"
cases=$(python "$here/bench_case.py" --list)
tmp=$(mktemp)
for c in $cases; do
  python "$here/bench_case.py" "$c" >> "$tmp"
done
python - "$tmp" "$out" <<'PY'
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
json.dump(rows, open(sys.argv[2], "w"), indent=1)
PY
rm -f "$tmp"
