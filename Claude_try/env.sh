# Source from bash: read-only lab inputs plus this folder's library on PYTHONPATH.
# Usage: source Claude_try/env.sh ; $py Claude_try/lib/build_cache.py
ct=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
root=$(dirname "$ct")
code="$root/sensor_reconstruction/track_fusion/experiments/reconstruction"
export PYTHONPATH="$ct/lib:$root:$code/study:$code/sway_analysis:$root/movement_features/main_code"
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CLAUDE_TRY="$ct"
export CLAUDE_TRY_PRIVATE="${CLAUDE_TRY_PRIVATE:-$ct/private}"
export VIRTUAL_IMU_WORK="$ct/private/work"
export VIRTUAL_IMU_FIGURE_OUTPUT="$ct/private/work/figures"
export VIRTUAL_IMU_STUDY_STORE="${VIRTUAL_IMU_STUDY_STORE:-/Data/zkavian/reconstruct_sensors_by_camera}"
export VIRTUAL_IMU_PAPER_OUTPUT="${VIRTUAL_IMU_PAPER_OUTPUT:-$VIRTUAL_IMU_STUDY_STORE/outputs/paper_alltracker}"
export VIRTUAL_IMU_FUSION_ARCHIVE="${VIRTUAL_IMU_FUSION_ARCHIVE:-$HOME/fall_project/reconstruct_sensors_by_camera/stupid idea}"
export VIRTUAL_IMU_TRACKING_CACHE="${VIRTUAL_IMU_TRACKING_CACHE:-$VIRTUAL_IMU_FUSION_ARCHIVE/extension}"
export VIRTUAL_IMU_FUSION_CACHE="${VIRTUAL_IMU_FUSION_CACHE:-$VIRTUAL_IMU_FUSION_ARCHIVE/extension_corrected/method1_fixed}"
export SWAY_WORK="${SWAY_WORK:-$HOME/fall_project/tmp/sway_control_dec12}"
export TMPDIR="$ct/private/tmp"
mkdir -p -m 700 "$ct/private" "$TMPDIR" "$ct/private/work"
py="${PYTHON_BIN:-$HOME/fall_project/.venv/bin/python}"
