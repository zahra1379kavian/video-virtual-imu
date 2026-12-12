#!/usr/bin/env bash
# Job: export Method A's virtual IMU to extractor units and run the frozen extraction.  usage: a_extract.sh <dev|eval>
# Routes: A-text (no video), A-camera (no recorded IMU), A (as planned), A-known (known axis convention).
cd "$(dirname "$0")/.."
SCOPE=$1
# low CPU priority (see jobs/a_grounding.sh)
PY="nice -n 10 /Data/zkavian/reconstruct_sensors_by_camera/envs/gvhmr/bin/python"
L=jobs/logs
rm -f $L/a_extract_${SCOPE}.done
[ -d outputs/A-text/$SCOPE/imu ] && $PY -m sensor_reconstruction.evaluation.route_comparison.units --route A-text --scope $SCOPE --source imu --kinds clips pieces --workers 26 > $L/a_extract_A-text_${SCOPE}.log 2>&1
$PY -m sensor_reconstruction.evaluation.route_comparison.units --route A-camera --scope $SCOPE --source ../../A/$SCOPE/imu --kinds clips pieces --workers 26 > $L/a_extract_A-camera_${SCOPE}.log 2>&1
for ROUTE in A A-known; do
  : > $L/a_extract_${ROUTE}_${SCOPE}.log
  for FOLD in 1 2 3 4 5; do
    $PY -m sensor_reconstruction.evaluation.route_comparison.units --route $ROUTE --scope $SCOPE --source grounded/fold_$FOLD --tag fold_$FOLD --kinds clips pieces --workers 26 >> $L/a_extract_${ROUTE}_${SCOPE}.log 2>&1
  done
done
echo "exit $?" > $L/a_extract_${SCOPE}.done
