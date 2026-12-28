#!/usr/bin/env bash
# Invoke from the repository root or inside this directory. The lab inputs stay local.
set -eo pipefail
cd "$(dirname "$0")/../../../.."
source Claude_try/new_pipline/env.sh
set -u
export PYTHONPATH="$new/01b_body:$new/12_followup/paper_figures:$new/13_comparisons:$new/12_followup:$PYTHONPATH"
export CUDA_VISIBLE_DEVICES=""
cd 13_comparisons/reviewer_checks
log=../private/reviewer_checks
mkdir -p "$log"
exec 9>"$log/run.lock"
flock -n 9
workers=${WORKERS:-12}
item=${1:-all}
case "$item" in
    all|3|4|5|6|7|8|check) ;;
    *) echo "Select all, 3, 4, 5, 6, 7, 8, or check" >&2; exit 2 ;;
esac

run_item() {
    local number=$1 interpreter=$2 script=$3
    shift 3
    if [[ "$item" == all || "$item" == "$number" ]]; then
        "$interpreter" -u "$script.py" "$@" 2>&1 | tee "$log/$script.log"
    fi
}

run_item 3 "$py" limits
run_item 4 "$py" subgroups
run_item 5 "$py" offsets --workers "$workers"
run_item 5 "$gp" mounts --workers "$workers"
run_item 5 "$py" mount_scores --workers "$workers"
run_item 5 "$py" sensitivity_figure
run_item 6 "$py" clinical_fdr --workers "$workers"
run_item 7 "$py" failures
run_item 8 "$py" coverage
run_item check "$py" verify "$gp"
