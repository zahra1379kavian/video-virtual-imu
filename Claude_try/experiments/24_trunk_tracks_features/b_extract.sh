#!/usr/bin/env bash
# 24b. The project's own feature extractor on each signal set of 24a (same path as experiments 11 and 19):
#   build_inputs.py   signals into copies of the study's exported virtual-IMU files
#   run_fall.py       stage "prepare" only: signals -> features (no fall labels are read)
# Output: private/fall/<set>/local/subject_features.csv and feature_catalog.csv
# Run from anywhere: bash Claude_try/experiments/24_trunk_tracks_features/b_extract.sh [set ...]
set -euo pipefail
cd "$(dirname "$0")/../../.."
old=Claude_try/experiments/11_fall_classification
logs=Claude_try/private/logs
sets="${*:-t24_body t24_ctrl t24_cand t24_keep t24_all}"
python="$HOME/fall_project/.venv/bin/python"
( source Claude_try/env.sh
  for s in $sets; do $py $old/build_inputs.py --set "$s"; done )
export TMPDIR="$PWD/Claude_try/private/tmp" CLAUDE_TRY_PRIVATE="$PWD/Claude_try/private"
gpu=0
for s in $sets; do
    ( $python $old/run_fall.py --set "$s" --stage prepare --device "cuda:$gpu" --workers 10 > "$logs/t24_${s}_prepare.log" 2>&1 && echo "finished $s" || echo "FAILED $s" ) &
    gpu=$(( (gpu + 1) % 2 ))
    if (( gpu == 0 )); then wait; fi
done
wait
echo T24_EXTRACT_DONE
