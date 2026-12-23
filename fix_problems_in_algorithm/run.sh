#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/environment.sh"
cd "$root"
# Each run replaces the experiment's own files. Prevent concurrent writers.
exec 9>"$here/private/run.lock"
flock -n 9 || { echo "Another experiment is writing these results" >&2; exit 1; }
"$py" -m unittest discover -s "$here" -v
"$py" -u "$here/experiment.py" --workers "${WORKERS:-6}"
"$py" -u "$here/physics_checks.py"
"$py" -u "$here/summarize.py"
"$py" "$here/plot_results.py"
