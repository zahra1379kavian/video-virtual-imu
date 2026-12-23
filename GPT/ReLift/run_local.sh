#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
here="$PWD/GPT/ReLift"
export PYTHONPATH="$here:$PWD/sensor_reconstruction/track_fusion/experiments/reconstruction/study:$PWD"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export VIRTUAL_IMU_WORK="$here/work"
export VIRTUAL_IMU_STUDY_STORE="${VIRTUAL_IMU_STUDY_STORE:-/Data/zkavian/reconstruct_sensors_by_camera}"
export VIRTUAL_IMU_PAPER_OUTPUT="${VIRTUAL_IMU_PAPER_OUTPUT:-$VIRTUAL_IMU_STUDY_STORE/outputs/paper_alltracker}"
export VIRTUAL_IMU_FUSION_ARCHIVE="${VIRTUAL_IMU_FUSION_ARCHIVE:-$HOME/fall_project/reconstruct_sensors_by_camera/stupid idea}"
export VIRTUAL_IMU_TRACKING_CACHE="${VIRTUAL_IMU_TRACKING_CACHE:-$VIRTUAL_IMU_FUSION_ARCHIVE/extension}"
export VIRTUAL_IMU_FUSION_CACHE="${VIRTUAL_IMU_FUSION_CACHE:-$VIRTUAL_IMU_FUSION_ARCHIVE/extension_corrected/method1_fixed}"
analysis="${PYTHON_BIN:-$HOME/fall_project/.venv/bin/python}"
tracker="${TRACKER_BIN:-$VIRTUAL_IMU_STUDY_STORE/envs/gvhmr/bin/python}"
umask 077
mkdir -p "$VIRTUAL_IMU_WORK"
if [[ "${BASH_SOURCE[0]}" != "$0" ]]; then return; fi
"$analysis" -m unittest discover -s "$here" -v
read -ra devices <<< "${DEVICES:-cuda:0 cuda:1 cuda:0 cuda:1 cuda:0 cuda:1}"
scratch=${SCRATCH_DIR:-$(mktemp -d "$VIRTUAL_IMU_WORK/experiment.XXXXXX")}
mkdir -p "$scratch"
if [[ -z "${SCRATCH_DIR:-}" ]]; then
    trap 'rm -rf -- "$scratch"' EXIT
fi
pids=()
for i in "${!devices[@]}"; do
    "$tracker" -u "$here/capture.py" "$scratch/raw" --worker "$i" --workers "${#devices[@]}" --device "${devices[i]}" &
    pids+=("$!")
done
"$analysis" -u "$here/train.py" "$scratch" &
pids+=("$!")
"$analysis" -u "$here/moving.py" &
pids+=("$!")
status=0
for pid in "${pids[@]}"; do
    wait "$pid" || status=1
done
if (( status )); then exit "$status"; fi
"$analysis" -u "$here/smoke.py" "$scratch"
MPLBACKEND=Agg "$analysis" "$here/plot.py"
