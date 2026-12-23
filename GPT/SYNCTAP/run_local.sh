#!/usr/bin/env bash
# Existing lab caches are read-only inputs. All experiment outputs stay here.
set -euo pipefail
cd "$(dirname "$0")/../.."
here=GPT/SYNCTAP
export PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export VIRTUAL_IMU_WORK="$PWD/$here/work"
export VIRTUAL_IMU_STUDY_STORE="${VIRTUAL_IMU_STUDY_STORE:-/Data/zkavian/reconstruct_sensors_by_camera}"
export VIRTUAL_IMU_PAPER_OUTPUT="${VIRTUAL_IMU_PAPER_OUTPUT:-$VIRTUAL_IMU_STUDY_STORE/outputs/paper_alltracker}"
export VIRTUAL_IMU_FUSION_ARCHIVE="${VIRTUAL_IMU_FUSION_ARCHIVE:-$HOME/fall_project/reconstruct_sensors_by_camera/stupid idea}"
export VIRTUAL_IMU_TRACKING_CACHE="${VIRTUAL_IMU_TRACKING_CACHE:-$VIRTUAL_IMU_FUSION_ARCHIVE/extension}"
export VIRTUAL_IMU_FUSION_CACHE="${VIRTUAL_IMU_FUSION_CACHE:-$VIRTUAL_IMU_FUSION_ARCHIVE/extension_corrected/method1_fixed}"
python_bin="${PYTHON_BIN:-$HOME/fall_project/.venv/bin/python}"
"$python_bin" -B -m unittest discover -s "$here" -v
"$python_bin" -B -u "$here/smoke.py" "$@"
