#!/usr/bin/env bash
# Job chain (development set): wait for A-text motions -> B1 pose (one process per GPU) -> A describe (both GPUs).
cd "$(dirname "$0")/.."
K=/Data/zkavian/reconstruct_sensors_by_camera/envs/kimodo/bin/python
until [ -f jobs/logs/a_text_motion_dev.done ]; do sleep 15; done
CUDA_VISIBLE_DEVICES=0 $K -m POSE2IMU.b1_pose --scope dev --shard 0/2 > jobs/logs/b1_pose_dev_0.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 $K -m POSE2IMU.b1_pose --scope dev --shard 1/2 > jobs/logs/b1_pose_dev_1.log 2>&1 &
wait
$K -c "from POSE2IMU import b1_pose; b1_pose.write_manifest('dev')" > jobs/logs/b1_pose_dev_manifest.log 2>&1
echo "exit 0" > jobs/logs/b1_pose_dev.done
$K -m method_a.run_describe --scope dev > jobs/logs/a_describe_dev.log 2>&1
echo "exit $?" >> jobs/logs/a_describe_dev.log
