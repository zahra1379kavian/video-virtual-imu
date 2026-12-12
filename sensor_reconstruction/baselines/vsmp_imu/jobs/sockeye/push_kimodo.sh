#!/usr/bin/env bash
# Copy what Kimodo needs to Sockeye scratch: upstream POSE2IMU code (without pose checkpoints), pinned model
# snapshots (links resolved), the project code. No video, no recorded IMU.
cd "$(dirname "$0")/../.."
S=/Data/zkavian/reconstruct_sensors_by_camera; W=/scratch/st-mmckeown-1/zkavian/vsmp_imu
R="rsync -rlt --partial -e 'ssh -o BatchMode=yes'"
eval $R --exclude __pycache__ --exclude "'*.pyc'" method_a route_comparison POSE2IMU sockeye:$W/VSMP_IMU/
eval $R --exclude __pycache__ jobs/sockeye sockeye:$W/VSMP_IMU/jobs/
eval $R --exclude .git --exclude __pycache__ --exclude "'pose_module/checkpoints'" --exclude "'*.pth'" --exclude "'*.egg-info'" --exclude "'*.so'" --exclude plots --exclude docs --exclude evaluation --exclude imusim $S/upstream/POSE2IMU-Framework sockeye:$W/storage/upstream/
echo "pushed upstream $(date +%H:%M:%S)"
for M in models--nvidia--Kimodo-SMPLX-RP-v1 models--McGill-NLP--LLM2Vec-Meta-Llama-3-8B-Instruct-mntp models--McGill-NLP--LLM2Vec-Meta-Llama-3-8B-Instruct-mntp-supervised models--meta-llama--Meta-Llama-3-8B-Instruct; do
  ssh -o BatchMode=yes sockeye "mkdir -p $W/storage/hf_home/hub/$M/snapshots $W/storage/hf_home/hub/$M/refs"
  eval $R $S/hf_home/hub/$M/refs/ sockeye:$W/storage/hf_home/hub/$M/refs/
  eval $R -L $S/hf_home/hub/$M/snapshots/ sockeye:$W/storage/hf_home/hub/$M/snapshots/
  echo "pushed $M $(date +%H:%M:%S)"
done
echo PUSH_KIMODO_DONE
