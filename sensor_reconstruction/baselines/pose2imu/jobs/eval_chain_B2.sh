#!/usr/bin/env bash
# Evaluation run, Method B, faster ordering (replaces eval_chain_B.sh on 12 Nov). Same programs and settings;
# only when and where each step runs changes:
#   B1 pose        4 processes per GPU (little GPU memory needed); diagnostic P1 right after it on the CPU
#   B2 sentences   both GPUs, as soon as Method A's GPU steps end
#   B3 anchors, B4 Kimodo windows (jobs/b4_windows.sh)
#   B5 + extraction of the WINDOWS on the CPU while the GPUs make the joined version (jobs/b4_joined.sh)
#   B5 + extraction of the CLIPS at the end; finished units are reused, so the receipts are complete
cd "$(dirname "$(readlink -f "$0")")/../../VSMP_IMU"
S="${VIRTUAL_IMU_STUDY_STORE:-/Data/zkavian/reconstruct_sensors_by_camera}"
K=$S/envs/kimodo/bin/python; G=$S/envs/gvhmr/bin/python
L=jobs/logs
R=results/POSE2IMU
rm -f $L/eval_chain_B.done $L/eval_B_gpu.done $L/eval_B_pose.done $L/eval_P1.done $L/eval_gpu_free_for_A_motion $L/eval_A_motion_deferred
# start when the GPUs are free: after Method A's motions, or right after its descriptions when the motions are
# generated on Sockeye (flag eval_A_motion_deferred, written by jobs/a_motion.sh)
gpus_free() { [ -f $L/eval_A_gpu.done ] || [ -f $L/eval_A_motion_deferred ]; }
until gpus_free; do sleep 30; done
$G -m sensor_reconstruction.evaluation.route_comparison.lock check > $L/eval_B_lock_check.log 2>&1

# B1 pose: the pose models need under 1 GB of GPU memory and are mostly CPU-bound, so 4 processes share each GPU
# (the development run used 1 per GPU). Running it beside Method A's describe job was tried and dropped: it slowed
# that job from about 100 to 175 s per piece. Finished clips are skipped.
PIDS=""
for i in 0 1 2 3 4 5 6 7; do
  CUDA_VISIBLE_DEVICES=$((i % 2)) OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 $K -m POSE2IMU.b1_pose --scope eval --shard $i/8 > $L/b1_pose_eval_$i.log 2>&1 &
  PIDS="$PIDS $!"
done
wait $PIDS
# second pass for clips in which upstream tracked another person, then the manifest of all clips
CUDA_VISIBLE_DEVICES=0 $K -m POSE2IMU.b1_pose --scope eval --fix-wrong-person > $L/b1_pose_eval_fix.log 2>&1
echo "exit $?" > $L/eval_B_pose.done
# diagnostic P1 (pose -> IMU, no generator) needs only the pose: on the CPU now instead of at report time
(
  (export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
   $K -m POSE2IMU.p1_imu --scope eval --workers 16 > $L/p1_eval.log 2>&1)
  $G -m sensor_reconstruction.evaluation.route_comparison.units --route P1 --scope eval --source imu --kinds clips --workers 16 > $L/p1_extract_eval.log 2>&1
  echo "exit $?" > $L/eval_P1.done
) &

bash jobs/b2_describe.sh eval
$K -m POSE2IMU.b34_generate --scope eval --anchors > $L/b3_anchors_eval.log 2>&1
# Sockeye case: hand the GPUs to Method A's motions that are still missing, and wait until they are all there
touch $L/eval_gpu_free_for_A_motion
until [ -f $L/a_motion_A_eval.done ]; do sleep 30; done
bash jobs/b4_windows.sh eval

# windows on the CPU (raw IMU, variants, extraction) while the GPUs generate the joined version
(
  (export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
   $K -m POSE2IMU.b5_imu --scope eval --stage raw --kinds windows --workers 22 > $L/b5_raw_eval_windows.log 2>&1
   cp $R/eval_b5_raw.json $R/eval_b5_raw_windows.json
   $K -m POSE2IMU.b5_imu --scope eval --stage apply --kinds windows --workers 22 > $L/b5_apply_eval_windows.log 2>&1
   cp $R/eval_b5_apply.json $R/eval_b5_apply_windows.json)
  $G -m sensor_reconstruction.evaluation.route_comparison.units --route B-camera --scope eval --source imu --kinds windows --workers 24 > $L/b_extract_windows_B-camera_eval.log 2>&1
  for ROUTE in B B-folds; do
    : > $L/b_extract_windows_${ROUTE}_eval.log
    for FOLD in 1 2 3 4 5; do
      $G -m sensor_reconstruction.evaluation.route_comparison.units --route $ROUTE --scope eval --source fitted/fold_$FOLD --tag fold_$FOLD --kinds windows --workers 24 >> $L/b_extract_windows_${ROUTE}_eval.log 2>&1
    done
  done
) &
WINDOWS=$!
bash jobs/b4_joined.sh eval
echo "exit 0" > $L/eval_B_gpu.done
wait $WINDOWS

# clips (joined version): raw IMU and variants; the two step reports are merged so that windows and clips are both listed
(export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
 $K -m POSE2IMU.b5_imu --scope eval --stage raw --kinds clips --workers 26 > $L/b5_raw_eval.log 2>&1
 $K -m POSE2IMU.b5_imu --scope eval --stage apply --kinds clips --workers 26 > $L/b5_apply_eval.log 2>&1)
$G - <<'EOF' > $L/b5_merge_eval.log 2>&1
import json
from pathlib import Path
base = Path('results/POSE2IMU')
for stage in ['raw', 'apply']:
    merged = {}
    for name in [f'eval_b5_{stage}_windows.json', f'eval_b5_{stage}.json']:
        if (base / name).is_file():
            merged.update(json.loads((base / name).read_text()))
    (base / f'eval_b5_{stage}.json').write_text(json.dumps(merged, indent=2) + '\n')
    print(stage, sorted(merged))
EOF
# all units of all B routes: the windows are reused, the clips are extracted, the receipts list everything
bash jobs/b_extract.sh eval
echo "exit $?" > $L/eval_chain_B.done
