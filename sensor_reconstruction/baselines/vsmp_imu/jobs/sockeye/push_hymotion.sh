#!/usr/bin/env bash
# Copy what HY-Motion needs to Sockeye scratch: our code, upstream code, pinned model snapshots. No video, no IMU.
cd "$(dirname "$0")/../.."
S=/Data/zkavian/reconstruct_sensors_by_camera; W=/scratch/st-mmckeown-1/zkavian/vsmp_imu
R="rsync -rlt --partial -e 'ssh -o BatchMode=yes'"
eval $R --exclude __pycache__ --exclude '*.pyc' method_a route_comparison POSE2IMU sockeye:$W/VSMP_IMU/
eval $R --exclude __pycache__ jobs/sockeye sockeye:$W/VSMP_IMU/jobs/
eval $R --relative results/manifest sockeye:$W/VSMP_IMU/
eval $R --exclude .git $S/upstream/HY-Motion-1.0 sockeye:$W/storage/upstream/
# model files: the local cache keeps them behind two levels of links, so the pinned snapshot folders are copied
# with the links resolved (-L); the folder names stay the ones the code expects
for M in models--openai--clip-vit-large-patch14/snapshots/32bd64288804d66eefd0ccbe215aa642df71cc41 \
         models--tencent--HY-Motion-1.0/snapshots/620dd559f8d964aac2f82f1204fe6a35ad8ad14d \
         models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218; do
  ssh -o BatchMode=yes sockeye "mkdir -p $W/storage/hf_home/hub/$M"
  eval $R -L $S/hf_home/hub/$M/ sockeye:$W/storage/hf_home/hub/$M/
  echo "pushed $M $(date +%H:%M:%S)"
done
echo PUSH_HYMOTION_DONE
