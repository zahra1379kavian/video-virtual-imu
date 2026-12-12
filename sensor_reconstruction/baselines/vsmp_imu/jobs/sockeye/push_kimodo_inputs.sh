#!/usr/bin/env bash
# Copy the inputs of the Kimodo step to Sockeye: anchors (sentences + keyframes), the pose manifest and the 3D pose
# files it names. No video, no recorded IMU. Paths inside the two catalogs are rewritten to the Sockeye folder.
#   usage: push_kimodo_inputs.sh <dev|eval>
cd "$(dirname "$0")/../.."
SCOPE=$1
S="${VIRTUAL_IMU_STUDY_STORE:-/Data/zkavian/reconstruct_sensors_by_camera}"
W=/scratch/st-mmckeown-1/zkavian/vsmp_imu
RB=$W/storage/outputs/routes_20261110/B/$SCOPE
LOCAL=outputs/B/$SCOPE
RSYNC="rsync -rlt --partial -e 'ssh -o BatchMode=yes -o ConnectTimeout=20'"
set -e
ssh -o BatchMode=yes sockeye "mkdir -p $RB/anchors $RB/kimodo $RB/kimodo_joined"
eval $RSYNC --exclude __pycache__ method_a route_comparison POSE2IMU sockeye:$W/VSMP_IMU/
eval $RSYNC --exclude __pycache__ jobs/sockeye sockeye:$W/VSMP_IMU/jobs/
eval $RSYNC --relative results/manifest results/POSE2IMU/${SCOPE}_clips.csv sockeye:$W/VSMP_IMU/
eval $RSYNC $LOCAL/anchors/ sockeye:$RB/anchors/
eval $RSYNC $LOCAL/pose3d_manifest.jsonl sockeye:$RB/
/usr/bin/python3 - "$LOCAL" > /tmp/kimodo_pose_files_$SCOPE.txt <<'PYEOF'
import json, sys
from pathlib import Path
root = Path(sys.argv[1]).resolve()
for line in (root / 'pose3d_manifest.jsonl').read_text().splitlines():
    if line.strip():
        print(Path(json.loads(line)['artifacts']['pose3d_npz_path']).resolve().relative_to(root))
PYEOF
eval $RSYNC --files-from=/tmp/kimodo_pose_files_$SCOPE.txt $LOCAL/ sockeye:$RB/
ssh -o BatchMode=yes sockeye "sed -i 's#$S#$W/storage#g' $RB/anchors/kimodo_anchor_catalog.jsonl $RB/pose3d_manifest.jsonl && grep -c '$W/storage' $RB/anchors/kimodo_anchor_catalog.jsonl && ls $RB/anchors | wc -l && find $RB/pose -name pose3d.npz | wc -l"
echo "PUSH_KIMODO_INPUTS_DONE $SCOPE $(wc -l < /tmp/kimodo_pose_files_$SCOPE.txt) pose files"
