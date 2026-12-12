#!/bin/bash
# Sockeye job: Method A steps A1-A2 (5 sampled answers per piece, Qwen3-VL-8B) with the unchanged project code,
# for the pieces from index START on (the lab server describes the ones before). One array task = every SHARDS-th
# of those pieces, on two V100 cards (weights split over two cards as on the lab server, at most 11 GiB per card).
# Every piece has its own fixed seed, derived from its id, so the result does not depend on the order.
#   sbatch --array=0-7 --export=ALL,SCOPE=eval,SHARDS=8,START=330 jobs/sockeye/describe_a.sbatch
#SBATCH --job-name=describe_a
#SBATCH --account=st-mmckeown-1-gpu
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gpus=2
#SBATCH --constraint=gpu_mem_32
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/st-mmckeown-1/zkavian/vsmp_imu/logs/%x_%A_%a.log
W=/scratch/st-mmckeown-1/zkavian/vsmp_imu
SCOPE=${SCOPE:-eval}; SHARDS=${SHARDS:-8}; START=${START:-0}; TASK=${SLURM_ARRAY_TASK_ID:-0}
R=outputs/routes_20261110
cd $W/VSMP_IMU
echo "node $(hostname), $(date), shard $TASK/$SHARDS from piece $START"; nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
ENVDIR=${TMPDIR:-/tmp}/zkavian_describe_${SLURM_JOB_ID:-$$}
mkdir -p $ENVDIR && tar xf $W/env/kimodo_env.tar -C $ENVDIR || { echo "could not unpack the environment in $ENVDIR"; df -h $ENVDIR; exit 2; }
PY=$(ls -d $ENVDIR/cpython-3.10.12-*/bin/python3.10)
# the home folder is read-only on compute nodes; some libraries keep caches there (for example ~/.triton)
export HOME=$ENVDIR/home TRITON_CACHE_DIR=$ENVDIR/cache/triton TORCHINDUCTOR_CACHE_DIR=$ENVDIR/cache/inductor; mkdir -p $HOME
# storage view on this node: the model as a local copy, the rest as links to scratch (see describe_b.sbatch)
VIEW=$ENVDIR/view
mkdir -p $VIEW/hf_home/hub $VIEW/$R/A/$SCOPE
cp -r $W/storage/hf_home/hub/models--Qwen--Qwen3-VL-8B-Instruct $VIEW/hf_home/hub/ || { echo "could not copy the model to $VIEW"; df -h $ENVDIR; exit 2; }
ln -s $W/storage/upstream $VIEW/upstream
ln -s $W/storage/$R/inputs $VIEW/$R/inputs
ln -s $W/storage/$R/A/$SCOPE/smp $VIEW/$R/A/$SCOPE/smp
# this task's pieces: rows of the scope in file order, from START on, every SHARDS-th (part_id is column 8);
# the task with index SHARDS only repeats the check pieces (already described on the lab server) for a comparison
awk -F, -v s=$SCOPE -v n=$SHARDS -v k=$TASK -v a=$START '$1 == s { if (i >= a && (i - a) % n == k) print $8; i++ }' results/manifest/a_pieces.csv > $ENVDIR/parts.txt
[ "$TASK" = "$SHARDS" ] && [ -n "$EXTRA_PARTS" ] && echo "$EXTRA_PARTS" | tr '+' '\n' >> $ENVDIR/parts.txt
echo "environment and model ready in $ENVDIR, $(date); $(wc -l < $ENVDIR/parts.txt) pieces for this task"
export VSMP_REMOTE_STORAGE=$VIEW HF_HOME=$VIEW/hf_home HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
export XDG_CACHE_HOME=$ENVDIR/cache/xdg TORCH_HOME=$ENVDIR/cache/torch MPLCONFIGDIR=$ENVDIR/cache/mpl
export VSMP_ONLY_PARTS=$ENVDIR/parts.txt
$PY jobs/sockeye/remote_launch.py method_a.run_describe --scope $SCOPE
STATUS=$?
rm -rf $ENVDIR
echo "exit $STATUS $(date)"
exit $STATUS
