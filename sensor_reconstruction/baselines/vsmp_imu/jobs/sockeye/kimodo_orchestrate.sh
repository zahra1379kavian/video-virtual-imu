#!/usr/bin/env bash
# Runs on the lab server (tmux): lets Sockeye generate most of Method B's Kimodo motions for the evaluation run
# (upstream 5 s windows and the joined version) and brings them back. Sentences, keyframes and 3D pose go out,
# motion files come back; no video and no recorded IMU leave this server.
#   1. wait until the anchors exist (flag jobs/logs/eval_gpu_free_for_A_motion, written by the Method B chain);
#   2. push the inputs, submit one array task per (seed, shard of clips) for the seeds given to Sockeye;
#      the local GPUs generate the remaining seed at the same time (jobs/b4_windows.sh, jobs/b4_joined.sh);
#   3. every 90 s: fetch finished clip folders, check them, move the good ones into place;
#   4. write jobs/logs/sockeye_kimodo_windows.settled / _joined.settled when Sockeye has nothing more to deliver.
# The local chain never depends on this: after the flags (or a time limit) it generates whatever is missing.
#   usage: kimodo_orchestrate.sh [shards per seed] [seeds for Sockeye, joined by _]
cd "$(dirname "$0")/../.."
SHARDS=${1:-3}
REMOTE_SEEDS=${2:-20261111_20261112_20261113_20261114}
W=/scratch/st-mmckeown-1/zkavian/vsmp_imu
RB=$W/storage/outputs/routes_20261110/B/eval
G=/Data/zkavian/reconstruct_sensors_by_camera/envs/gvhmr/bin/python
L=jobs/logs
SSH="ssh -o BatchMode=yes -o ConnectTimeout=20 sockeye"
LOCAL=outputs/B/eval
mkdir -p $L/sockeye $LOCAL/sockeye_staging $LOCAL/sockeye
rm -f $L/sockeye_kimodo_windows.settled $L/sockeye_kimodo_joined.settled
settle() { [ -f $L/sockeye_kimodo_$1.settled ] || echo "$2 $(date)" > $L/sockeye_kimodo_$1.settled; }

until [ -f $L/eval_gpu_free_for_A_motion ]; do sleep 20; done
echo "$(date) anchors are ready: pushing the inputs"
if ! bash jobs/sockeye/push_kimodo_inputs.sh eval > $L/sockeye_push_kimodo_inputs_eval.log 2>&1; then
  echo "$(date) push failed; everything is generated locally"; settle windows "push failed"; settle joined "push failed"; exit 1
fi
NSEEDS=$(echo $REMOTE_SEEDS | tr '_' '\n' | wc -l); TASKS=$((NSEEDS * SHARDS))
JOB=$($SSH "cd $W/VSMP_IMU && sbatch --parsable --array=0-$((TASKS - 1)) --export=ALL,SCOPE=eval,SHARDS=$SHARDS,SEEDS=$REMOTE_SEEDS jobs/sockeye/kimodo.sbatch")
if [ -z "$JOB" ]; then
  echo "$(date) submit failed; everything is generated locally"; settle windows "submit failed"; settle joined "submit failed"; exit 1
fi
echo "$(date) submitted array $JOB: $TASKS tasks ($NSEEDS seeds x $SHARDS shards)"
CLIPS=$(/usr/bin/python3 -c "import json,sys; print(len({json.loads(l)['reference_clip_id'] for l in open('$LOCAL/anchors/kimodo_anchor_catalog.jsonl') if l.strip()}))")
NEED=$((CLIPS * NSEEDS))

pull() {   # $1 = kimodo | kimodo_joined, $2 = the file that marks a finished clip folder (written last)
  local kind=$1 marker=$2
  # only folders finished more than a minute ago (a folder being written is never fetched)
  $SSH "cd $RB/$kind 2>/dev/null && find . -mindepth 3 -maxdepth 3 -name $marker -mmin +1 -printf '%h\n' | sed 's#^\./##' | sort" > $L/sockeye/remote_$kind.txt || return 1
  mkdir -p $LOCAL/$kind $LOCAL/sockeye_staging/$kind
  (cd $LOCAL/$kind && ls -d seed_*/*/ 2>/dev/null | sed 's#/$##' | sort) > $L/sockeye/local_$kind.txt
  comm -23 $L/sockeye/remote_$kind.txt $L/sockeye/local_$kind.txt > $L/sockeye/fetch_$kind.txt
  if [ -s $L/sockeye/fetch_$kind.txt ]; then
    $SSH "cd $RB/$kind && tar cf - -T -" < $L/sockeye/fetch_$kind.txt | tar xf - -C $LOCAL/sockeye_staging/$kind
    $G jobs/sockeye/verify_kimodo.py --scope eval --kind $kind
  fi
  return 0
}
have() {   # clip folders of the Sockeye seeds that are complete locally: $1 = kind, $2 = marker
  local n=0
  for seed in $(echo $REMOTE_SEEDS | tr '_' ' '); do n=$((n + $(ls $LOCAL/$1/seed_$seed/*/$2 2>/dev/null | wc -l))); done
  echo $n
}

while true; do
  sleep 90
  if ! pull kimodo kimodo_generation_summary.json || ! pull kimodo_joined generation_config.json; then
    echo "$(date) Sockeye not reachable"; continue
  fi
  QUEUE=$($SSH "squeue -h -j $JOB -o %T 2>/dev/null | sort | uniq -c | tr '\n' ' '")
  WINDOWS_ENDED=$($SSH "grep -l 'windows exit' $W/logs/kimodo_${JOB}_*.log 2>/dev/null | wc -l")
  HW=$(have kimodo kimodo_generation_summary.json); HJ=$(have kimodo_joined generation_config.json)
  echo "$(date) windows $HW/$NEED, joined $HJ/$NEED clip folders here; tasks past the window step: $WINDOWS_ENDED/$TASKS; queue: $QUEUE"
  eval rsync -rlt -e "'ssh -o BatchMode=yes -o ConnectTimeout=20'" --include "'kimodo_${JOB}_*.log'" --exclude "'*'" sockeye:$W/logs/ $L/sockeye/ 2>/dev/null
  if [ "$HW" -ge "$NEED" ] || [ "$WINDOWS_ENDED" -ge "$TASKS" ] || [ -z "$QUEUE" ]; then
    if [ ! -f $L/sockeye_kimodo_windows.settled ]; then
      sleep 75; pull kimodo kimodo_generation_summary.json
      settle windows "windows: $(have kimodo kimodo_generation_summary.json)/$NEED clip folders from Sockeye"
    fi
  fi
  if [ "$HJ" -ge "$NEED" ] || [ -z "$QUEUE" ]; then
    sleep 75; pull kimodo kimodo_generation_summary.json; pull kimodo_joined generation_config.json
    settle windows "windows: $(have kimodo kimodo_generation_summary.json)/$NEED clip folders from Sockeye"
    settle joined "joined: $(have kimodo_joined generation_config.json)/$NEED clip folders from Sockeye"
    break
  fi
done
$SSH "scancel $JOB" 2>/dev/null
echo "$(date) finished: $(cat $L/sockeye_kimodo_windows.settled); $(cat $L/sockeye_kimodo_joined.settled)"
echo "exit 0 $(date)" > $L/sockeye_kimodo.done
