#!/bin/bash
# Sockeye job: Method B step B4 (Kimodo motions) with the unchanged project and upstream code.
# Input: window sentences, keyframes and 3D pose (no video). One array task = one seed and one shard of clips on
# one V100 with 32 GB: first the upstream 5 s windows, then the joined version of the same clips.
#   sbatch --array=0-11 --export=ALL,SCOPE=eval,SHARDS=3,SEEDS=20261111_20261112_20261113_20261114 jobs/sockeye/kimodo.sbatch
#SBATCH --job-name=kimodo
#SBATCH --account=st-mmckeown-1-gpu
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --gpus=1
#SBATCH --constraint=gpu_mem_32
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/st-mmckeown-1/zkavian/vsmp_imu/logs/%x_%A_%a.log
W=/scratch/st-mmckeown-1/zkavian/vsmp_imu
SCOPE=${SCOPE:-eval}; SHARDS=${SHARDS:-3}; TASK=${SLURM_ARRAY_TASK_ID:-0}
IFS=_ read -r -a SEED_LIST <<< "${SEEDS:-20261111_20261112_20261113_20261114}"
SEED=${SEED_LIST[$((TASK / SHARDS))]}; SHARD=$((TASK % SHARDS))
cd $W/VSMP_IMU
export VSMP_REMOTE_STORAGE=$W/storage HF_HOME=$W/storage/hf_home HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export XDG_CACHE_HOME=$W/cache/xdg TORCH_HOME=$W/cache/torch MPLCONFIGDIR=$W/cache/mpl PYTHONUNBUFFERED=1
echo "node $(hostname), $(date), seed $SEED, shard $SHARD/$SHARDS"; nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
# The Python environment is one tar file on scratch (scratch is slow for many small files): unpack it on this node.
ENVDIR=${TMPDIR:-/tmp}/zkavian_kimodo_${SLURM_JOB_ID:-$$}
mkdir -p $ENVDIR && tar xf $W/env/kimodo_env.tar -C $ENVDIR || { echo "could not unpack the environment in $ENVDIR"; df -h $ENVDIR; exit 2; }
PY=$(ls -d $ENVDIR/cpython-3.10.12-*/bin/python3.10)
# the home folder is read-only on compute nodes; some libraries keep caches there (for example ~/.triton)
export HOME=$ENVDIR/home TRITON_CACHE_DIR=$ENVDIR/cache/triton TORCHINDUCTOR_CACHE_DIR=$ENVDIR/cache/inductor; mkdir -p $HOME
echo "environment unpacked in $ENVDIR, $(date)"
# The model files are copied to this node too: the loader of the text encoder reads them in many small pieces,
# which took 2 MB/s from scratch (20 min and more per job); one sequential copy takes about a minute.
export HF_HOME=$ENVDIR/hf_home
mkdir -p $HF_HOME/hub
for M in models--meta-llama--Meta-Llama-3-8B-Instruct models--McGill-NLP--LLM2Vec-Meta-Llama-3-8B-Instruct-mntp \
         models--McGill-NLP--LLM2Vec-Meta-Llama-3-8B-Instruct-mntp-supervised models--nvidia--Kimodo-SMPLX-RP-v1; do
  cp -r $W/storage/hf_home/hub/$M $HF_HOME/hub/ || { echo "could not copy $M to $HF_HOME"; df -h $ENVDIR; exit 2; }
done
echo "models copied to $HF_HOME, $(date); $(df -h $ENVDIR | tail -1)"
$PY jobs/sockeye/remote_launch.py POSE2IMU.b34_generate --scope $SCOPE --shard $SHARD/$SHARDS --seeds $SEED $EXTRA
STATUS=$?
echo "windows exit $STATUS $(date)"
if [ "$STATUS" = 0 ] && [ "$STEPS" != windows ]; then
  $PY jobs/sockeye/remote_launch.py POSE2IMU.b4_joined --scope $SCOPE --shard $SHARD/$SHARDS --seeds $SEED $EXTRA
  STATUS=$?
  echo "joined exit $STATUS $(date)"
fi
rm -rf $ENVDIR
echo "exit $STATUS $(date)"
exit $STATUS
