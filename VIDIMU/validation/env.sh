# Source this file from bash to use the project's frozen environments.
export HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export ROOT=$(cd "$HERE/../.." && pwd)
export P="$ROOT/Claude_try/new_pipline"
export VIRTUAL_IMU_STUDY_STORE=/Data/zkavian/reconstruct_sensors_by_camera
export VIRTUAL_IMU_VENDOR="$HOME/fall_project/reconstruct_sensors_by_camera/vendor"
export VIDIMU_DATA="${VIDIMU_DATA:-/mnt/TeamShare/Data_Masterfile/H20-00572_All-Dressed/Zahra-Thesis-Data/fall_datasets/VIDIMU}"
export VIDIMU_WORK="${VIDIMU_WORK:-/Data/zkavian/VIDIMU}"
export PYTHONPATH="$HERE:$ROOT:$P:$ROOT/Claude_try/lib:$ROOT/preprocessing:$P/12_followup:$P/11_evaluation:$ROOT/Claude_try/literature_features:$ROOT/sensor_reconstruction/track_fusion/experiments/reconstruction/study:$ROOT/sensor_reconstruction/track_fusion/experiments/reconstruction/sway_analysis:$ROOT/movement_features/main_code:$VIRTUAL_IMU_VENDOR/WIMUSim"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
export TMPDIR="$VIDIMU_WORK/tmp"
export GP="$VIRTUAL_IMU_STUDY_STORE/envs/gvhmr/bin/python"
export PP="$HOME/fall_project/.venv/bin/python"
export AP="$ROOT/.venv/bin/python"
umask 077
cd "$HERE"
mkdir -p "$TMPDIR" logs
export VIRTUAL_IMU_PAPER_OUTPUT="$VIDIMU_WORK"
export VIRTUAL_IMU_TRACKING_CACHE="$VIDIMU_WORK/cache"
export CLAUDE_TRY_PRIVATE="$VIDIMU_WORK/private"
export PYTHONPATH="$PYTHONPATH:$ROOT/sensor_reconstruction/track_fusion/tracking"
export CLAUDE_TRY="$ROOT/Claude_try"
