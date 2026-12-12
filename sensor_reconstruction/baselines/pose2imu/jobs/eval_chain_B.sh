#!/usr/bin/env bash
# Evaluation run, Method B (34 participants, 237 clips): starts when Method A's GPU steps are finished.
#   B1 pose (one process per GPU) + second pass for wrongly tracked clips -> B2 window sentences (both GPUs)
#   -> B3 anchors -> B4 Kimodo windows (5 seeds) -> B4 joined version -> B5 raw IMU and variants -> extraction.
cd "$(dirname "$(readlink -f "$0")")/../../VSMP_IMU"
S="${VIRTUAL_IMU_STUDY_STORE:-/Data/zkavian/reconstruct_sensors_by_camera}"
K=$S/envs/kimodo/bin/python; G=$S/envs/gvhmr/bin/python
L=jobs/logs
rm -f $L/eval_chain_B.done
until [ -f $L/eval_A_gpu.done ]; do sleep 30; done
$G -m sensor_reconstruction.evaluation.route_comparison.lock check > $L/eval_B_lock_check.log 2>&1
CUDA_VISIBLE_DEVICES=0 $K -m POSE2IMU.b1_pose --scope eval --shard 0/2 > $L/b1_pose_eval_0.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 $K -m POSE2IMU.b1_pose --scope eval --shard 1/2 > $L/b1_pose_eval_1.log 2>&1 &
wait
CUDA_VISIBLE_DEVICES=0 $K -m POSE2IMU.b1_pose --scope eval --fix-wrong-person > $L/b1_pose_eval_fix.log 2>&1
bash jobs/b2_describe.sh eval
$K -m POSE2IMU.b34_generate --scope eval --anchors > $L/b3_anchors_eval.log 2>&1
CUDA_VISIBLE_DEVICES=0 $K -m POSE2IMU.b34_generate --scope eval --shard 0/2 > $L/b4_kimodo_eval_0.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 $K -m POSE2IMU.b34_generate --scope eval --shard 1/2 > $L/b4_kimodo_eval_1.log 2>&1 &
wait
CUDA_VISIBLE_DEVICES=0 $K -m POSE2IMU.b4_joined --scope eval --shard 0/2 > $L/b4_joined_eval_0.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 $K -m POSE2IMU.b4_joined --scope eval --shard 1/2 > $L/b4_joined_eval_1.log 2>&1 &
wait
echo "exit 0" > $L/eval_B_gpu.done
(export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
 $K -m POSE2IMU.b5_imu --scope eval --stage raw --kinds windows clips --workers 24 > $L/b5_raw_eval.log 2>&1
 $K -m POSE2IMU.b5_imu --scope eval --stage apply --kinds windows clips --workers 24 > $L/b5_apply_eval.log 2>&1)
bash jobs/b_extract.sh eval
echo "exit $?" > $L/eval_chain_B.done
