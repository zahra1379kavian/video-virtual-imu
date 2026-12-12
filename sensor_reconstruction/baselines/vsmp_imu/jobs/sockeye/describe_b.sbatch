#!/bin/bash
# Sockeye job: Method B step B2 (one sentence per 5 s window, Qwen3-VL-8B) with the unchanged project and
# upstream code. One array task = every SHARDS-th clip of the pose manifest, on two V100 cards (the model is
# split over two cards exactly as on the lab server: at most 10 GiB of weights per card).
#   sbatch --array=0-7 --export=ALL,SCOPE=eval,SHARDS=8 jobs/sockeye/describe_b.sbatch
#SBATCH --job-name=describe_b
#SBATCH --account=st-mmckeown-1-gpu
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gpus=2
#SBATCH --constraint=gpu_mem_32
#SBATCH --time=03:00:00
#SBATCH --output=/scratch/st-mmckeown-1/zkavian/vsmp_imu/logs/%x_%A_%a.log
W=/scratch/st-mmckeown-1/zkavian/vsmp_imu
SCOPE=${SCOPE:-eval}; SHARDS=${SHARDS:-8}; TASK=${SLURM_ARRAY_TASK_ID:-0}
R=outputs/routes_20261110
cd $W/VSMP_IMU
echo "node $(hostname), $(date), shard $TASK/$SHARDS"; nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
# The Python environment is one tar file on scratch (scratch is slow for many small files): unpack it on this node.
ENVDIR=${TMPDIR:-/tmp}/zkavian_describe_${SLURM_JOB_ID:-$$}
mkdir -p $ENVDIR && tar xf $W/env/kimodo_env.tar -C $ENVDIR || { echo "could not unpack the environment in $ENVDIR"; df -h $ENVDIR; exit 2; }
PY=$(ls -d $ENVDIR/cpython-3.10.12-*/bin/python3.10)
# the home folder is read-only on compute nodes; some libraries keep caches there (for example ~/.triton)
export HOME=$ENVDIR/home TRITON_CACHE_DIR=$ENVDIR/cache/triton TORCHINDUCTOR_CACHE_DIR=$ENVDIR/cache/inductor; mkdir -p $HOME
# A storage view for this task on the node: the model as a local copy (its loader is very slow from scratch), the
# manifest cut down to this task's clips, everything else as links to scratch. The code reads and writes as usual.
VIEW=$ENVDIR/view
mkdir -p $VIEW/hf_home/hub $VIEW/$R/B/$SCOPE
cp -r $W/storage/hf_home/hub/models--Qwen--Qwen3-VL-8B-Instruct $VIEW/hf_home/hub/ || { echo "could not copy the model to $VIEW"; df -h $ENVDIR; exit 2; }
ln -s $W/storage/upstream $VIEW/upstream
ln -s $W/storage/$R/inputs $VIEW/$R/inputs
ln -s $W/storage/$R/B/$SCOPE/qwen $VIEW/$R/B/$SCOPE/qwen
ln -s $W/storage/$R/B/$SCOPE/pose $VIEW/$R/B/$SCOPE/pose
awk -v n=$SHARDS -v k=$TASK '(NR - 1) % n == k' $W/storage/$R/B/$SCOPE/pose3d_manifest.jsonl > $VIEW/$R/B/$SCOPE/pose3d_manifest.jsonl
echo "environment and model ready in $ENVDIR, $(date); $(wc -l < $VIEW/$R/B/$SCOPE/pose3d_manifest.jsonl) clips for this task"
export VSMP_REMOTE_STORAGE=$VIEW HF_HOME=$VIEW/hf_home HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
export XDG_CACHE_HOME=$ENVDIR/cache/xdg TORCH_HOME=$ENVDIR/cache/torch MPLCONFIGDIR=$ENVDIR/cache/mpl
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
$PY jobs/sockeye/remote_launch.py POSE2IMU.b2_describe --scope $SCOPE $EXTRA
STATUS=$?
rm -rf $ENVDIR
echo "exit $STATUS $(date)"
exit $STATUS
