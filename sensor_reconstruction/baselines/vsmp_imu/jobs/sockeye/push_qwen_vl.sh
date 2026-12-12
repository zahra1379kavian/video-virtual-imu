#!/usr/bin/env bash
# Copy the pinned Qwen3-VL-8B snapshot to Sockeye scratch (links resolved), for the description steps.
S=/Data/zkavian/reconstruct_sensors_by_camera; W=/scratch/st-mmckeown-1/zkavian/vsmp_imu; M=models--Qwen--Qwen3-VL-8B-Instruct
ssh -o BatchMode=yes sockeye "mkdir -p $W/storage/hf_home/hub/$M/snapshots $W/storage/hf_home/hub/$M/refs"
rsync -rlt --partial -e 'ssh -o BatchMode=yes' $S/hf_home/hub/$M/refs/ sockeye:$W/storage/hf_home/hub/$M/refs/
rsync -rLt --partial -e 'ssh -o BatchMode=yes' $S/hf_home/hub/$M/snapshots/ sockeye:$W/storage/hf_home/hub/$M/snapshots/
echo "PUSH_QWEN_VL_DONE $(date +%H:%M:%S)"
