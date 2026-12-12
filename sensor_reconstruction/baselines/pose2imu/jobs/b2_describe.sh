#!/usr/bin/env bash
# Job: Method B step B2, Qwen3-VL sentence per window (both GPUs).   usage: b2_describe.sh <dev|eval>
# Clips that already have their sentences are skipped (also clips described on Sockeye and copied back).
#
# Evaluation run with jobs/logs/sockeye_describe.enabled (added 12 Nov; the same program runs there):
# Sockeye describes the clips in 8 parallel jobs (jobs/sockeye/describe_orchestrate.sh). This job waits until all
# clips have arrived, or Sockeye has nothing more to deliver (sockeye_describe.settled), or 2 h have passed. Then
# the program below describes whatever is missing and writes the merged catalog, as before.
cd "$(dirname "$(readlink -f "$0")")/../../VSMP_IMU"
SCOPE=$1
L=jobs/logs
rm -f $L/b2_describe_${SCOPE}.done
if [ "$SCOPE" = eval ] && [ -f $L/sockeye_describe.enabled ]; then
  NEED=$(grep -c . outputs/B/eval/pose3d_manifest.jsonl); DEADLINE=$(( $(date +%s) + 7200 ))
  until [ "$(ls outputs/B/eval/qwen/*/kimodo_window_prompt_catalog.jsonl 2>/dev/null | wc -l)" -ge "$NEED" ] || [ -f $L/sockeye_describe.settled ] || [ "$(date +%s)" -gt "$DEADLINE" ]; do sleep 30; done
  echo "$(date) sentences: $(ls outputs/B/eval/qwen/*/kimodo_window_prompt_catalog.jsonl 2>/dev/null | wc -l)/$NEED clips before the local pass" > $L/b2_describe_eval_handover.log
  sleep 5
fi
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True /Data/zkavian/reconstruct_sensors_by_camera/envs/kimodo/bin/python -m POSE2IMU.b2_describe --scope $SCOPE > jobs/logs/b2_describe_${SCOPE}.log 2>&1
echo "exit $?" > jobs/logs/b2_describe_${SCOPE}.done
