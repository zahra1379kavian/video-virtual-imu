#!/usr/bin/env bash
# Job: export Method B's virtual IMU to extractor units and run the frozen extraction.  usage: b_extract.sh <dev|eval>
# Routes: B-camera (no recorded IMU), B (as published, own-IMU alignment), B-folds (fold transforms).
cd "$(dirname "$(readlink -f "$0")")/../../VSMP_IMU"
SCOPE=$1
PY=/Data/zkavian/reconstruct_sensors_by_camera/envs/gvhmr/bin/python
L=jobs/logs
rm -f $L/b_extract_${SCOPE}.done
$PY -m sensor_reconstruction.evaluation.route_comparison.units --route B-camera --scope $SCOPE --source imu --kinds clips windows --workers 26 > $L/b_extract_B-camera_${SCOPE}.log 2>&1
for ROUTE in B B-folds; do
  : > $L/b_extract_${ROUTE}_${SCOPE}.log
  for FOLD in 1 2 3 4 5; do
    $PY -m sensor_reconstruction.evaluation.route_comparison.units --route $ROUTE --scope $SCOPE --source fitted/fold_$FOLD --tag fold_$FOLD --kinds clips windows --workers 26 >> $L/b_extract_${ROUTE}_${SCOPE}.log 2>&1
  done
done
echo "exit $?" > $L/b_extract_${SCOPE}.done
