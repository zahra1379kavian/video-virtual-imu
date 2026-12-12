#!/usr/bin/env bash
# Runs on the lab server (tmux): lets Sockeye describe the LAST pieces of Method A's evaluation run while the
# local job continues with the ones before, and stops the local job when every piece has its answers.
# Goes out: the 768 px clip videos of those pieces (allowed by the user on 12 Nov 2026). Comes back: the answers.
#   usage: describe_a_orchestrate.sh <first piece index for Sockeye> [shards] [ids of already described pieces to repeat as a check, joined by +]
cd "$(dirname "$0")/../.."
START=$1; SHARDS=${2:-8}; EXTRA_PARTS=$3
W=/scratch/st-mmckeown-1/zkavian/vsmp_imu
RA=$W/storage/outputs/routes_20261110/A/eval
RI=$W/storage/outputs/routes_20261110/inputs/eval
G=/Data/zkavian/reconstruct_sensors_by_camera/envs/gvhmr/bin/python
L=jobs/logs
SSH="ssh -o BatchMode=yes -o ConnectTimeout=20 sockeye"
RSYNC="rsync -rlt --partial -e 'ssh -o BatchMode=yes -o ConnectTimeout=20'"
LOCAL=outputs/A/eval
PIECES=$(grep -c "^eval," results/manifest/a_pieces.csv)
mkdir -p $L/sockeye $LOCAL/smp_sockeye_staging $LOCAL/sockeye
have() { ls $LOCAL/smp/*.json 2>/dev/null | wc -l; }

# videos and frame tables of the clips that hold these pieces (plus the check pieces)
awk -F, -v a=$START '$1 == "eval" { if (i >= a) print $2; i++ }' results/manifest/a_pieces.csv | sort -u > /tmp/describe_a_clips.txt
for PART in $(echo "$EXTRA_PARTS" | tr '+' ' '); do echo "${PART%__a*}" >> /tmp/describe_a_clips.txt; done
sort -u /tmp/describe_a_clips.txt | awk '{print $0 "/person.mp4"; print $0 "/meta.json"}' > /tmp/describe_a_files.txt
set -e
$SSH "chmod 700 $W && mkdir -p $RA/smp $RI && chmod 700 $W/storage/outputs"
eval $RSYNC --exclude __pycache__ method_a route_comparison POSE2IMU sockeye:$W/VSMP_IMU/
eval $RSYNC --exclude __pycache__ jobs/sockeye sockeye:$W/VSMP_IMU/jobs/
eval $RSYNC --relative results/manifest sockeye:$W/VSMP_IMU/
eval $RSYNC --files-from=/tmp/describe_a_files.txt outputs/inputs/eval/ sockeye:$RI/
set +e
LAST=$((SHARDS - 1)); [ -n "$EXTRA_PARTS" ] && LAST=$SHARDS      # one extra task repeats the check pieces
JOB=$($SSH "cd $W/VSMP_IMU && sbatch --parsable --array=0-$LAST --export=ALL,SCOPE=eval,SHARDS=$SHARDS,START=$START,EXTRA_PARTS=$EXTRA_PARTS jobs/sockeye/describe_a.sbatch")
[ -z "$JOB" ] && { echo "$(date) submit failed; the local job describes everything"; exit 1; }
echo "$(date) submitted array $JOB: pieces $START..$((PIECES - 1)) in $SHARDS tasks; $(wc -l < /tmp/describe_a_clips.txt) clip videos pushed; local answers now $(have)/$PIECES"

pull() {
  $SSH "cd $RA/smp 2>/dev/null && find . -maxdepth 1 -name '*.json' -mmin +1 -printf '%f\n' | sort" > $L/sockeye/remote_smp.txt || return 1
  (ls $LOCAL/smp; ls $LOCAL/sockeye/smp_from_sockeye 2>/dev/null) | sort -u > $L/sockeye/local_smp.txt
  comm -23 $L/sockeye/remote_smp.txt $L/sockeye/local_smp.txt > $L/sockeye/fetch_smp.txt
  if [ -s $L/sockeye/fetch_smp.txt ]; then
    eval $RSYNC --files-from=$L/sockeye/fetch_smp.txt sockeye:$RA/smp/ $LOCAL/smp_sockeye_staging/ && $G jobs/sockeye/verify_describe_a.py --scope eval
  fi
  return 0
}
while true; do
  sleep 45
  pull || { echo "$(date) Sockeye not reachable"; continue; }
  QUEUE=$($SSH "squeue -h -j $JOB -o %T 2>/dev/null | sort | uniq -c | tr '\n' ' '")
  echo "$(date) answers here: $(have)/$PIECES; queue: $QUEUE"
  if [ "$(have)" -ge "$PIECES" ]; then
    # every piece is described: stop the local describe job (it does not re-check and would describe them again)
    pkill -f "method_a.run_describe --scope eva[l]" && echo "$(date) local describe job stopped: all pieces are described"
    break
  fi
  if [ -z "$QUEUE" ]; then sleep 75; pull; echo "$(date) Sockeye has nothing more to deliver; answers here: $(have)/$PIECES (the local job continues)"; break; fi
done
$SSH "scancel $JOB" 2>/dev/null
eval rsync -rlt -e "'ssh -o BatchMode=yes -o ConnectTimeout=20'" --include "'describe_a_${JOB}_*.log'" --exclude "'*'" sockeye:$W/logs/ $L/sockeye/ 2>/dev/null
echo "$(date) finished: answers $(have)/$PIECES; described on Sockeye: $(wc -l < $LOCAL/sockeye/described_on_sockeye.txt 2>/dev/null)"
echo "exit 0 $(date)" > $L/sockeye_describe_a.done
