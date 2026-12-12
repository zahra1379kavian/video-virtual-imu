#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
python_bin=/Data/zkavian/reconstruct_sensors_by_camera/envs/gvhmr/bin/python
for script in inputs recover_motion walking turning standing_extra chair alternate_views recover_motion; do
    "$python_bin" "$script.py"
done
"$python_bin" chair.py --alternate
"$python_bin" chair_roi.py
"$python_bin" chair_validation.py
"$python_bin" recorder.py
"$python_bin" report.py
