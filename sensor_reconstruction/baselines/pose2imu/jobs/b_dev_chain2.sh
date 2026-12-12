#!/usr/bin/env bash
# Job chain, Method B development set, second part: joined version (both GPUs) -> raw virtual IMU -> variants.
cd "$(dirname "$(readlink -f "$0")")/../../VSMP_IMU"
K=/Data/zkavian/reconstruct_sensors_by_camera/envs/kimodo/bin/python
L=jobs/logs
rm -f $L/b_dev_chain2.done
find outputs/B/dev/kimodo_joined -name error_trace.txt -delete 2>/dev/null
CUDA_VISIBLE_DEVICES=0 $K -m POSE2IMU.b4_joined --scope dev --shard 0/2 > $L/b4_joined_dev_0.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 $K -m POSE2IMU.b4_joined --scope dev --shard 1/2 > $L/b4_joined_dev_1.log 2>&1 &
wait
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
$K -m POSE2IMU.b5_imu --scope dev --stage raw --kinds windows clips --workers 24 > $L/b5_raw_dev.log 2>&1
$K -m POSE2IMU.b5_imu --scope dev --stage apply --kinds windows clips --workers 24 > $L/b5_apply_dev.log 2>&1
echo "exit $?" > $L/b_dev_chain2.done
