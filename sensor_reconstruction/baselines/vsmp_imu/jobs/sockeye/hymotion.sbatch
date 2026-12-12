#!/bin/bash
# Sockeye job: Method A step A7 (HY-Motion, 5 seeds per piece) with the unchanged project code.
# Input: text prompts only (no video). One array task = one shard on one V100 with 32 GB (the text encoder alone
# needs 16 GB, so the 16 GB cards of the interactive partition are too small).
#   sbatch --array=0-3 --export=ALL,SCOPE=eval,SHARDS=4 jobs/sockeye/hymotion.sbatch
#SBATCH --job-name=hymotion
#SBATCH --account=st-mmckeown-1-gpu
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --gpus=1
#SBATCH --constraint=gpu_mem_32
#SBATCH --time=03:00:00
#SBATCH --output=/scratch/st-mmckeown-1/zkavian/vsmp_imu/logs/%x_%A_%a.log
W=/scratch/st-mmckeown-1/zkavian/vsmp_imu
SCOPE=${SCOPE:-eval}; SHARDS=${SHARDS:-4}; TASK=${SLURM_ARRAY_TASK_ID:-0}
cd $W/VSMP_IMU
export VSMP_REMOTE_STORAGE=$W/storage HF_HOME=$W/storage/hf_home HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export XDG_CACHE_HOME=$W/cache/xdg TORCH_HOME=$W/cache/torch MPLCONFIGDIR=$W/cache/mpl PYTHONUNBUFFERED=1
echo "node $(hostname), $(date)"; nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
# The Python environment is one tar file on scratch (scratch is slow for many small files): unpack it on this node.
ENVDIR=${TMPDIR:-/tmp}/zkavian_vsmp_${SLURM_JOB_ID:-$$}
mkdir -p $ENVDIR && tar xf $W/env/vsmp_env.tar -C $ENVDIR || { echo "could not unpack the environment in $ENVDIR"; df -h $ENVDIR; exit 2; }
PY=$(ls -d $ENVDIR/cpython-3.10.12-*/bin/python3.10)
# the home folder is read-only on compute nodes; some libraries keep caches there (for example ~/.triton)
export HOME=$ENVDIR/home TRITON_CACHE_DIR=$ENVDIR/cache/triton TORCHINDUCTOR_CACHE_DIR=$ENVDIR/cache/inductor; mkdir -p $HOME
echo "environment unpacked in $ENVDIR, $(date)"
$PY jobs/sockeye/remote_launch.py method_a.run_motion --scope $SCOPE --route A --shard $TASK/$SHARDS $EXTRA
STATUS=$?
rm -rf $ENVDIR
echo "exit $STATUS $(date)"
exit $STATUS
