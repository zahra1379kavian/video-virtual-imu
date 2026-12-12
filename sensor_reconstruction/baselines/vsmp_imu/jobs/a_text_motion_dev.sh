#!/usr/bin/env bash
# Job: A-text diagnostic, HY-Motion on the development set (72 pieces, 5 seeds each), one process per GPU.
cd "$(dirname "$0")/.."
PY=/Data/zkavian/reconstruct_sensors_by_camera/envs/vsmp/bin/python
CUDA_VISIBLE_DEVICES=0 $PY -m method_a.run_motion --scope dev --route A-text --shard 0/2 > jobs/logs/a_text_motion_dev_0.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 $PY -m method_a.run_motion --scope dev --route A-text --shard 1/2 > jobs/logs/a_text_motion_dev_1.log 2>&1 &
wait
echo "exit $?" > jobs/logs/a_text_motion_dev.done
