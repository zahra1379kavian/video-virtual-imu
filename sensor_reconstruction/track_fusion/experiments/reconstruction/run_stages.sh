#!/usr/bin/env bash
# Run the reconstruction comparisons against prepared study inputs.
set -euo pipefail
code="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repository="$(cd "$code/../../../.." && pwd)"
export PYTHONPATH="$repository${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"

python_executable="${PYTHON:-python}"
"$python_executable" "$code/evaluate_fusion_methods.py" --workers "${WORKERS:-8}"
scripts=(
    noise_calibration/estimate_tracking_noise.py
    trunk_rotation/estimate_trunk_rotation.py
    standing_features/evaluate_standing_features.py
    camera_timing/estimate_clock_offsets.py
    view_registration/register_camera_views.py
    motion_fusion/fuse_body_and_tracks.py
    motion_fusion/gate.py
    tilt_calibration/evaluate_pendulum_tilt.py
    tilt_calibration/extract_candidate_features.py
    tilt_calibration/calibrate.py
    noise_weighted_fusion/evaluate_noise_weighted_fusion.py
    task_selection/evaluate_task_selection.py
)
for script in "${scripts[@]}"; do
    "$python_executable" "$code/$script"
done
