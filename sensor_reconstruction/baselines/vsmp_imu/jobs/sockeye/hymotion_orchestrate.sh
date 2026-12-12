#!/usr/bin/env bash
# Runs on the lab server (tmux): lets Sockeye generate Method A's HY-Motion motions for the evaluation run and
# brings them back. Text prompts go out, motion files come back; no video and no recorded IMU leave this server.
#   1. push the prompts that exist, submit an array job (one V100 per shard);
#   2. every 2 min: fetch finished motion files, check each one, move the good ones into outputs/A/eval/motion;
#   3. when all pieces are described (jobs/logs/eval_A_describe.done): push the rest, submit a second array;
#   4. stop when every prompt has its motion file (made on Sockeye or by the local job, whichever came first).
# The local chain never depends on this script: jobs/a_motion.sh generates locally whatever is missing.
#   usage: hymotion_orchestrate.sh [shards per submission]
cd "$(dirname "$0")/../.."
SHARDS=${1:-6}
W=/scratch/st-mmckeown-1/zkavian/vsmp_imu
RS=$W/storage/outputs/routes_20261110/A
G=/Data/zkavian/reconstruct_sensors_by_camera/envs/gvhmr/bin/python
L=jobs/logs
SSH="ssh -o BatchMode=yes -o ConnectTimeout=20 sockeye"
RSYNC="rsync -rlt --partial -e 'ssh -o BatchMode=yes -o ConnectTimeout=20'"
LOCAL=outputs/A/eval
mkdir -p $LOCAL/motion $LOCAL/motion_sockeye_staging $LOCAL/sockeye $L/sockeye

missing() {   # prompts without a local motion file
  local n=0
  for f in $LOCAL/smp_final/*.json; do [ -f "$LOCAL/motion/$(basename "$f" .json).npz" ] || n=$((n + 1)); done
  echo $n
}
push() {
  eval $RSYNC --exclude __pycache__ method_a route_comparison sockeye:$W/VSMP_IMU/ &&
  eval $RSYNC --exclude __pycache__ jobs/sockeye sockeye:$W/VSMP_IMU/jobs/ &&
  $SSH "mkdir -p $RS/eval/smp_final $RS/eval/motion" &&
  eval $RSYNC $LOCAL/smp_final/ sockeye:$RS/eval/smp_final/
}
submit() {
  $SSH "cd $W/VSMP_IMU && sbatch --parsable --array=0-$((SHARDS - 1)) --export=ALL,SCOPE=eval,SHARDS=$SHARDS jobs/sockeye/hymotion.sbatch"
}
pull() {
  # only files finished more than a minute ago (a file being written is never fetched)
  $SSH "cd $RS/eval/motion 2>/dev/null && find . -maxdepth 1 -name '*.npz' -mmin +1 -printf '%f\n'" > $L/sockeye/remote_motions.txt || return 1
  ls $LOCAL/motion > $L/sockeye/local_motions.txt
  grep -v -x -F -f $L/sockeye/local_motions.txt $L/sockeye/remote_motions.txt > $L/sockeye/to_fetch.txt
  if [ -s $L/sockeye/to_fetch.txt ]; then
    eval $RSYNC --files-from=$L/sockeye/to_fetch.txt sockeye:$RS/eval/motion/ $LOCAL/motion_sockeye_staging/ &&
    $G jobs/sockeye/verify_motions.py --scope eval
  fi
  eval $RSYNC --include "'motion_settings_*.json'" --exclude "'*'" sockeye:$RS/eval/ $LOCAL/sockeye/ 2>/dev/null
  eval $RSYNC --include "'hymotion_*.log'" --exclude "'*'" sockeye:$W/logs/ $L/sockeye/ 2>/dev/null
  return 0
}

echo "$(date) start: $(ls $LOCAL/smp_final | wc -l) prompts, $(missing) without motion"
push && FIRST=$(submit) && echo "$(date) submitted array $FIRST ($SHARDS shards)"
SECOND=""
while true; do
  sleep 120
  pull || echo "$(date) Sockeye not reachable; the local job covers what is missing"
  if [ -z "$SECOND" ] && [ -f $L/eval_A_describe.done ]; then
    push && SECOND=$(submit) && echo "$(date) all pieces described: submitted array $SECOND"
  fi
  LEFT=$(missing)
  echo "$(date) motions missing: $LEFT; Sockeye queue: $($SSH "squeue -h -u \$USER -n hymotion -o %T | sort | uniq -c | tr '\n' ' '" 2>/dev/null)"
  if [ -f $L/eval_A_describe.done ] && [ "$LEFT" = 0 ]; then break; fi
  # nothing left in the Sockeye queue after the second submission: stop, the local job covers the rest
  if [ -n "$SECOND" ] && [ -z "$($SSH "squeue -h -u \$USER -n hymotion -o %T" 2>/dev/null)" ]; then pull; break; fi
done
$SSH "scancel -u \$USER -n hymotion" 2>/dev/null
echo "$(date) finished: motions missing $(missing); made on Sockeye: $(wc -l < $LOCAL/sockeye/generated_on_sockeye.txt 2>/dev/null)"
echo "exit 0 $(date)" > $L/sockeye_hymotion.done
