#!/usr/bin/env bash
# Job: Method A, steps A1-A2 on the development set (72 pieces, about 2 minutes each, both GPUs).
cd "$(dirname "$0")/.."
PY=/Data/zkavian/reconstruct_sensors_by_camera/envs/kimodo/bin/python
$PY -m method_a.run_describe --scope dev > jobs/logs/a_describe_dev.log 2>&1
echo "exit $?" >> jobs/logs/a_describe_dev.log
