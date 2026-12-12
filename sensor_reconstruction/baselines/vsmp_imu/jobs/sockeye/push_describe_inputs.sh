#!/usr/bin/env bash
# Copy the inputs of Method B's sentence step to Sockeye: the pose manifest, the 3D pose files and the 384 px
# clip videos it names. The user allowed participant video on Sockeye on 12 Nov 2026; the work folder there is
# readable by the user only, and the videos are removed after the run (jobs/sockeye/cleanup_video.sh).
#   usage: push_describe_inputs.sh <dev|eval>
cd "$(dirname "$0")/../.."
SCOPE=$1
S="${VIRTUAL_IMU_STUDY_STORE:-/Data/zkavian/reconstruct_sensors_by_camera}"
W=/scratch/st-mmckeown-1/zkavian/vsmp_imu
RB=$W/storage/outputs/routes_20261110/B/$SCOPE
RI=$W/storage/outputs/routes_20261110/inputs/$SCOPE
RSYNC="rsync -rlt --partial -e 'ssh -o BatchMode=yes -o ConnectTimeout=20'"
set -e
ssh -o BatchMode=yes sockeye "chmod 700 $W && mkdir -p $RB/qwen $RB/pose $RI && chmod 700 $W/storage/outputs"
eval $RSYNC --exclude __pycache__ method_a route_comparison POSE2IMU sockeye:$W/VSMP_IMU/
eval $RSYNC --exclude __pycache__ jobs/sockeye sockeye:$W/VSMP_IMU/jobs/
eval $RSYNC --relative results/manifest results/POSE2IMU/${SCOPE}_clips.csv sockeye:$W/VSMP_IMU/
/usr/bin/python3 - "$SCOPE" <<'PYEOF'
import json, sys
from pathlib import Path
scope = sys.argv[1]
routes = Path('outputs').resolve()
rows = [json.loads(line) for line in (routes / 'B' / scope / 'pose3d_manifest.jsonl').read_text().splitlines() if line.strip()]
Path(f'/tmp/describe_pose_files_{scope}.txt').write_text(''.join(str(Path(r['artifacts']['pose3d_npz_path']).resolve().relative_to(routes / 'B' / scope)) + '\n' for r in rows))
Path(f'/tmp/describe_video_files_{scope}.txt').write_text(''.join(str(Path(r['source']['video_path']).resolve().relative_to(routes / 'inputs' / scope)) + '\n' for r in rows))
PYEOF
eval $RSYNC --files-from=/tmp/describe_video_files_$SCOPE.txt outputs/inputs/$SCOPE/ sockeye:$RI/
eval $RSYNC --files-from=/tmp/describe_pose_files_$SCOPE.txt outputs/B/$SCOPE/ sockeye:$RB/
eval $RSYNC outputs/B/$SCOPE/pose3d_manifest.jsonl sockeye:$RB/
ssh -o BatchMode=yes sockeye "sed -i 's#$S#$W/storage#g' $RB/pose3d_manifest.jsonl && wc -l < $RB/pose3d_manifest.jsonl && find $RI -name person_384.mp4 | wc -l && find $RB/pose -name pose3d.npz | wc -l"
echo "PUSH_DESCRIBE_INPUTS_DONE $SCOPE $(wc -l < /tmp/describe_video_files_$SCOPE.txt) videos"
