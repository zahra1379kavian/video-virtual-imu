#!/usr/bin/env bash
# Job chain, Method B on the development set, after the window descriptions (B2) are finished:
#   pin the Kimodo environment to Kimodo's own lock file versions -> B3 anchors -> B4 Kimodo windows (5 seeds)
#   -> B4 joined version -> B5 raw virtual IMU -> B5/B6 variants (B, B-camera, B-folds).
cd "$(dirname "$(readlink -f "$0")")/../../VSMP_IMU"
S="${VIRTUAL_IMU_STUDY_STORE:-/Data/zkavian/reconstruct_sensors_by_camera}"
K=$S/envs/kimodo/bin/python
L=jobs/logs
rm -f $L/b_dev_chain.done
until [ -f $L/b2_describe_dev.done ]; do sleep 20; done
# Kimodo's docker_requirements.txt pins these; the first install had taken newer releases.
PIP_CACHE_DIR=$S/pip-cache TMPDIR=$S/tmp $S/envs/kimodo/bin/pip install --quiet "peft==0.18.1" "accelerate==1.13.0" "huggingface-hub==1.6.0" "safetensors==0.7.0" > $L/b_env_pin.log 2>&1
$S/envs/kimodo/bin/pip freeze > $S/envs/kimodo.lock.txt
$K -m POSE2IMU.b34_generate --scope dev --anchors > $L/b3_anchors_dev.log 2>&1
CUDA_VISIBLE_DEVICES=0 $K -m POSE2IMU.b34_generate --scope dev --shard 0/2 > $L/b4_kimodo_dev_0.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 $K -m POSE2IMU.b34_generate --scope dev --shard 1/2 > $L/b4_kimodo_dev_1.log 2>&1 &
wait
CUDA_VISIBLE_DEVICES=0 $K -m POSE2IMU.b4_joined --scope dev --shard 0/2 > $L/b4_joined_dev_0.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 $K -m POSE2IMU.b4_joined --scope dev --shard 1/2 > $L/b4_joined_dev_1.log 2>&1 &
wait
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
$K -m POSE2IMU.b5_imu --scope dev --stage raw --kinds windows clips --workers 24 > $L/b5_raw_dev.log 2>&1
$K -m POSE2IMU.b5_imu --scope dev --stage apply --kinds windows clips --workers 24 > $L/b5_apply_dev.log 2>&1
echo "exit $?" > $L/b_dev_chain.done
