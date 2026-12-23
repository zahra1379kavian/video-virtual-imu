#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
here="$PWD/GPT/RAY-FLOWHMR"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export VIRTUAL_IMU_WORK="$here/work"
export VIRTUAL_IMU_STUDY_STORE="${VIRTUAL_IMU_STUDY_STORE:-/Data/zkavian/reconstruct_sensors_by_camera}"
export VIRTUAL_IMU_PAPER_OUTPUT="${VIRTUAL_IMU_PAPER_OUTPUT:-$VIRTUAL_IMU_STUDY_STORE/outputs/paper_alltracker}"
export VIRTUAL_IMU_FUSION_ARCHIVE="${VIRTUAL_IMU_FUSION_ARCHIVE:-$HOME/fall_project/reconstruct_sensors_by_camera/stupid idea}"
export VIRTUAL_IMU_TRACKING_CACHE="${VIRTUAL_IMU_TRACKING_CACHE:-$VIRTUAL_IMU_FUSION_ARCHIVE/extension}"
export VIRTUAL_IMU_FUSION_CACHE="${VIRTUAL_IMU_FUSION_CACHE:-$VIRTUAL_IMU_FUSION_ARCHIVE/extension_corrected/method1_fixed}"
python_bin="${PYTHON_BIN:-$HOME/fall_project/.venv/bin/python}"
"$python_bin" -m unittest discover -v -s "$here"
if [[ "${1:-}" == "--fixed-strides" ]]; then
    shift
    exec "$python_bin" -u "$here/fixed_strides.py" "$@"
fi
"$python_bin" -u "$here/smoke.py" "$@"
