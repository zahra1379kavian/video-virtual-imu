#!/usr/bin/env bash
# Job: Method B step B4, Kimodo motion per upstream window (5 seeds), one process per GPU.   usage: b4_windows.sh <dev|eval>
# Clip folders that are complete are skipped (also folders generated on Sockeye and copied back).
#
# Evaluation run with jobs/logs/sockeye_kimodo.enabled (added 12 Nov; nothing that is computed changes):
# this server generates the first seed while Sockeye generates the other four (jobs/sockeye/kimodo_orchestrate.sh).
# Then it waits until those have arrived, or Sockeye has nothing more to deliver (sockeye_kimodo_windows.settled),
# or 90 min have passed, and finally generates everything that is still missing.
cd "$(dirname "$(readlink -f "$0")")/../../VSMP_IMU"
SCOPE=$1
K=/Data/zkavian/reconstruct_sensors_by_camera/envs/kimodo/bin/python
L=jobs/logs
LOCAL_SEED=20261110
run_local() {   # $1 = extra arguments, $2 = log name suffix
  CUDA_VISIBLE_DEVICES=0 $K -m POSE2IMU.b34_generate --scope $SCOPE --shard 0/2 $1 > $L/b4_kimodo_${SCOPE}_0$2.log 2>&1 &
  P0=$!
  CUDA_VISIBLE_DEVICES=1 $K -m POSE2IMU.b34_generate --scope $SCOPE --shard 1/2 $1 > $L/b4_kimodo_${SCOPE}_1$2.log 2>&1 &
  P1=$!
  wait $P0 $P1
}
if [ "$SCOPE" = eval ] && [ -f $L/sockeye_kimodo.enabled ]; then
  run_local "--seeds $LOCAL_SEED" _seed1
  CLIPS=$(/usr/bin/python3 -c "import json; print(len({json.loads(l)['reference_clip_id'] for l in open('outputs/B/eval/anchors/kimodo_anchor_catalog.jsonl') if l.strip()}))")
  NEED=$((CLIPS * 5)); DEADLINE=$(( $(date +%s) + 5400 ))
  until [ "$(ls outputs/B/eval/kimodo/seed_*/*/kimodo_generation_summary.json 2>/dev/null | wc -l)" -ge "$NEED" ] || [ -f $L/sockeye_kimodo_windows.settled ] || [ "$(date +%s)" -gt "$DEADLINE" ]; do sleep 30; done
  echo "$(date) windows: $(ls outputs/B/eval/kimodo/seed_*/*/kimodo_generation_summary.json 2>/dev/null | wc -l)/$NEED clip folders before the final local pass" > $L/b4_kimodo_eval_handover.log
fi
run_local "" ""
