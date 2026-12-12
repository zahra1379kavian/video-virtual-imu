#!/usr/bin/env bash
# Runs on the lab server (tmux): lets Sockeye write Method B's window sentences (step B2) for the evaluation run
# and brings them back. Goes out: pose manifest, 3D pose files and the 384 px clip videos (allowed by the user on
# 12 Nov 2026). Comes back: one folder per clip with the sentences.
#   1. wait until the pose step is finished (flag jobs/logs/eval_B_pose.done, written by the Method B chain);
#   2. push the inputs, submit one array task per shard of clips (2 GPUs each);
#   3. every 90 s: fetch finished clip folders, check them, move the good ones into outputs/B/eval/qwen;
#   4. write jobs/logs/sockeye_describe.settled when Sockeye has nothing more to deliver.
# The local chain never depends on this: jobs/b2_describe.sh then describes locally whatever is missing.
#   usage: describe_orchestrate.sh [shards]
cd "$(dirname "$0")/../.."
SHARDS=${1:-8}
W=/scratch/st-mmckeown-1/zkavian/vsmp_imu
RB=$W/storage/outputs/routes_20261110/B/eval
G=/Data/zkavian/reconstruct_sensors_by_camera/envs/gvhmr/bin/python
L=jobs/logs
SSH="ssh -o BatchMode=yes -o ConnectTimeout=20 sockeye"
LOCAL=outputs/B/eval
mkdir -p $L/sockeye $LOCAL/sockeye_staging/qwen $LOCAL/sockeye $LOCAL/qwen
rm -f $L/sockeye_describe.settled
settle() { [ -f $L/sockeye_describe.settled ] || echo "$1 $(date)" > $L/sockeye_describe.settled; }

until [ -f $L/eval_B_pose.done ]; do sleep 20; done
echo "$(date) pose is finished: pushing the inputs"
if ! bash jobs/sockeye/push_describe_inputs.sh eval > $L/sockeye_push_describe_inputs_eval.log 2>&1; then
  echo "$(date) push failed; the sentences are written locally"; settle "push failed"; exit 1
fi
JOB=$($SSH "cd $W/VSMP_IMU && sbatch --parsable --array=0-$((SHARDS - 1)) --export=ALL,SCOPE=eval,SHARDS=$SHARDS jobs/sockeye/describe_b.sbatch")
if [ -z "$JOB" ]; then
  echo "$(date) submit failed; the sentences are written locally"; settle "submit failed"; exit 1
fi
NEED=$(grep -c . $LOCAL/pose3d_manifest.jsonl)
echo "$(date) submitted array $JOB: $SHARDS tasks for $NEED clips"

pull() {
  # only clip folders finished more than a minute ago (the summary file is written last)
  $SSH "cd $RB/qwen 2>/dev/null && find . -mindepth 2 -maxdepth 2 -name window_description_summary.json -mmin +1 -printf '%h\n' | sed 's#^\./##' | sort" > $L/sockeye/remote_qwen.txt || return 1
  (cd $LOCAL/qwen && ls -d */ 2>/dev/null | sed 's#/$##' | sort) > $L/sockeye/local_qwen.txt
  comm -23 $L/sockeye/remote_qwen.txt $L/sockeye/local_qwen.txt > $L/sockeye/fetch_qwen.txt
  if [ -s $L/sockeye/fetch_qwen.txt ]; then
    $SSH "cd $RB/qwen && tar cf - -T -" < $L/sockeye/fetch_qwen.txt | tar xf - -C $LOCAL/sockeye_staging/qwen
    $G jobs/sockeye/verify_describe.py --scope eval
  fi
  return 0
}
have() { ls $LOCAL/qwen/*/kimodo_window_prompt_catalog.jsonl 2>/dev/null | wc -l; }

while true; do
  sleep 90
  if ! pull; then echo "$(date) Sockeye not reachable"; continue; fi
  QUEUE=$($SSH "squeue -h -j $JOB -o %T 2>/dev/null | sort | uniq -c | tr '\n' ' '")
  echo "$(date) clips with sentences here: $(have)/$NEED; queue: $QUEUE"
  eval rsync -rlt -e "'ssh -o BatchMode=yes -o ConnectTimeout=20'" --include "'describe_b_${JOB}_*.log'" --exclude "'*'" sockeye:$W/logs/ $L/sockeye/ 2>/dev/null
  if [ "$(have)" -ge "$NEED" ] || [ -z "$QUEUE" ]; then
    sleep 75; pull
    settle "sentences: $(have)/$NEED clips here"
    break
  fi
done
$SSH "scancel $JOB" 2>/dev/null
echo "$(date) finished: $(cat $L/sockeye_describe.settled); described on Sockeye: $(wc -l < $LOCAL/sockeye/described_on_sockeye.txt 2>/dev/null)"
echo "exit 0 $(date)" > $L/sockeye_describe.done
