#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
run_dir=results
python_path=/Data/zkavian/reconstruct_sensors_by_camera/envs/gvhmr/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$run_dir"
exec 9>"$run_dir/pipeline.lock"
flock -n 9
if [[ "${1:-}" != "--use-tracks" ]]; then
    "$python_path" -u -m stage_0.tracking --workers "${TRACK_WORKERS:-20}" >"$run_dir/tracking.log" 2>&1
fi
if [[ ! -s "$run_dir/baseline_features.csv" || ! -s "$run_dir/feature_ceiling.csv" ]]; then
    "$python_path" -u -m stage_0.evaluation --workers 5 >"$run_dir/baseline.log" 2>&1
fi
"$python_path" -u run.py --workers 10 >"$run_dir/model.log" 2>&1
"$python_path" -u sway_model.py --workers 6 >"$run_dir/bending.log" 2>&1
"$python_path" -u downstream.py --workers 6 >"$run_dir/downstream.log" 2>&1
"$python_path" -u report.py >"$run_dir/report.log" 2>&1
