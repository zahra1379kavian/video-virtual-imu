#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
out=stage_9/results
mkdir -p "$out"
exec 9>"$out/pipeline.lock"
flock -n 9
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
py=/Data/zkavian/reconstruct_sensors_by_camera/envs/gvhmr/bin/python
workers=${WORKERS:-6}
"$py" -u -m stage_9.tracking --device cuda:0 >"$out/gpu0.log" 2>&1 &
first=$!
"$py" -u -m stage_9.tracking --device cuda:1 --reverse >"$out/gpu1.log" 2>&1 &
second=$!
wait "$first"
wait "$second"
"$py" -u -m stage_9.experiment prepare --cohort development --workers "$workers"
"$py" -u -m stage_9.experiment fit
"$py" -u -m stage_9.experiment prepare --cohort evaluation --workers "$workers"
"$py" -u -m stage_9.experiment export --workers "$workers"
"$py" -u -m stage_9.score moving --workers "$workers"
"$py" -u -m stage_9.score sway --workers "$workers"
for method in comparison anthrotap tapnextpp score; do
    "$py" -u -m stage_9.pilot "$method" --device cuda:0
done
"$py" -u -m stage_9.evaluate
"$py" -u -m stage_9.audit
"$py" -u -m stage_9.figure
