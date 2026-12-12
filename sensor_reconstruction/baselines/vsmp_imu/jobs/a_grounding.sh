#!/usr/bin/env bash
# Job: Method A steps A9-A10 (CPU): per-fold real-IMU grounding, then the quality filter.   usage: a_grounding.sh <dev|eval> [route]
cd "$(dirname "$0")/.."
SCOPE=$1; ROUTE=${2:-A}
# low CPU priority: on the evaluation run these CPU steps overlap with Method B's pose step, which is on the critical path
PY="nice -n 10 /Data/zkavian/reconstruct_sensors_by_camera/envs/vsmp/bin/python"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
rm -f jobs/logs/a_grounding_${ROUTE}_${SCOPE}.done
$PY -m method_a.run_grounding --scope $SCOPE --route $ROUTE --workers 24 > jobs/logs/a_grounding_${ROUTE}_${SCOPE}.log 2>&1
$PY -m method_a.quality_filter --scope $SCOPE --route $ROUTE > jobs/logs/a_filter_${ROUTE}_${SCOPE}.log 2>&1
# labelled variant with the known axis convention (same motions, same other steps)
$PY -m method_a.run_grounding --scope $SCOPE --route $ROUTE --known-convention --workers 24 > jobs/logs/a_grounding_${ROUTE}-known_${SCOPE}.log 2>&1
$PY -m method_a.quality_filter --scope $SCOPE --route ${ROUTE}-known > jobs/logs/a_filter_${ROUTE}-known_${SCOPE}.log 2>&1
echo "exit $?" > jobs/logs/a_grounding_${ROUTE}_${SCOPE}.done
