#!/usr/bin/env bash
# Job: Method A step A7, HY-Motion (5 seeds per piece), one process per GPU.   usage: a_motion.sh <dev|eval> [route]
# Pieces whose motion file already exists are skipped (also files generated on Sockeye and copied back).
#
# Evaluation run only (added 12 Nov, no change to what is computed):
#   1. safety net: if the describe job stopped before all pieces were described, it is resumed first;
#   2. flag jobs/logs/eval_A_describe.done tells the Method B chain that the descriptions are finished;
#   3. if jobs/logs/sockeye_hymotion.enabled exists, the motions are being generated on Sockeye: the local GPUs
#      go to Method B's sentences first (flag eval_A_motion_deferred), and this job waits until every motion file is there or until the
#      Method B chain hands the GPUs back (jobs/logs/eval_gpu_free_for_A_motion), then generates what is missing.
cd "$(dirname "$0")/.."
SCOPE=$1; ROUTE=${2:-A}
S="${VIRTUAL_IMU_STUDY_STORE:-/Data/zkavian/reconstruct_sensors_by_camera}"
PY=$S/envs/vsmp/bin/python; K=$S/envs/kimodo/bin/python; G=$S/envs/gvhmr/bin/python
L=jobs/logs
rm -f $L/a_motion_${ROUTE}_${SCOPE}.done

missing_motions() {   # prompts without a motion file
  local n=0
  for f in outputs/$ROUTE/$SCOPE/smp_final/*.json; do
    [ -e "$f" ] || continue
    [ -f "outputs/$ROUTE/$SCOPE/motion/$(basename "$f" .json).npz" ] || n=$((n + 1))
  done
  echo $n
}

if [ "$SCOPE" = eval ] && [ "$ROUTE" = A ]; then
  PIECES=$(grep -c "^eval," results/manifest/a_pieces.csv)
  for TRY in 1 2 3; do
    DESCRIBED=$(ls outputs/A/eval/smp/*.json 2>/dev/null | wc -l)
    [ "$DESCRIBED" -ge "$PIECES" ] && break
    echo "$(date) describe stopped at $DESCRIBED/$PIECES, resuming (try $TRY)" >> $L/a_describe_eval_resume.log
    sleep 60
    $K -m method_a.run_describe --scope eval >> $L/a_describe_eval_resume.log 2>&1
    $G -m method_a.build_smp --scope eval > $L/a_build_smp_eval.log 2>&1
  done
  echo "exit 0 $(date)" > $L/eval_A_describe.done
  if [ -f $L/sockeye_hymotion.enabled ]; then
    # the decision is taken once, here; the Method B chain starts its GPU steps on this flag
    echo "motions deferred to Sockeye $(date)" > $L/eval_A_motion_deferred
    until [ "$(missing_motions)" = 0 ] || [ -f $L/eval_gpu_free_for_A_motion ]; do sleep 30; done
  fi
fi

if [ "$(missing_motions)" != 0 ]; then
  CUDA_VISIBLE_DEVICES=0 $PY -m method_a.run_motion --scope $SCOPE --route $ROUTE --shard 0/2 > $L/a_motion_${ROUTE}_${SCOPE}_0.log 2>&1 &
  P0=$!
  CUDA_VISIBLE_DEVICES=1 $PY -m method_a.run_motion --scope $SCOPE --route $ROUTE --shard 1/2 > $L/a_motion_${ROUTE}_${SCOPE}_1.log 2>&1 &
  P1=$!
  wait $P0 $P1
fi
echo "exit $? missing $(missing_motions) $(date)" > $L/a_motion_${ROUTE}_${SCOPE}.done
