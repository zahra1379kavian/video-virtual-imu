#!/usr/bin/env bash
# Experiment 08. One-time confirmation on the 12 people held back from all development.
#
# Everything is fitted on the development and explore people only:
#   translator weights and input/target scales   23 explore + 5 development people
#   mount rotations                               the same 28 people
#   equalisation gains                            explore people's out-of-fold predictions
#   classifiers                                   explore people's out-of-fold virtual signals (and worn signals)
# The confirmation people's worn sensors are read only to score.
# The recipe (settings below, method list, feature and classification protocol) was frozen in
# Claude_try/experiments/08_confirm/FROZEN.md before this script was run.
set -euo pipefail
cd "$(dirname "$0")/../../.." && source Claude_try/env.sh
S=Claude_try/lib/stages.py
CONFIG='{"width":96,"dilations":[1,2,4,8,16,32],"dropout":0.3,"weight_decay":0.05,"mirror":0.5,"steps":800,"lr":0.001,"noise":0.1,"site_drop":0.15,"log_every":400}'
$py Claude_try/experiments/03_translator/run.py --name tr_v2 --confirm --gpu "${GPU:-1}" --config "$CONFIG"
$py $S mount --src body --source body --dst c_mount --confirm
$py $S mount --src rout --source rout --dst r_mount --confirm
$py $S assemble --src tr_v2 --confirm
$py $S equalise --src r_mount --dst r_mount_eq2 --confirm
$py $S equalise --src c_mount --dst c_mount_eq2 --confirm
$py $S equalise --src tr_v2 --dst tr_v2_eq2 --confirm
$py $S transplant --src tr_v2,r_mount_eq2 --dst tr_v2_tp --confirm
$py $S combine --src tr_v2_tp,r_mount_eq2 --dst hyb3 --confirm
$py $S combine --src tr_v2_eq2,c_mount_eq2 --sway-gyr tr_v2_eq2 --dst hyb2_eq2 --confirm
$py $S transplant --src tr_v2_eq2,r_mount_eq2 --bands broadband --dst tr_v2_tb --confirm
$py $S combine --src tr_v2_tb,r_mount_eq2 --sway-gyr tr_v2_tb --dst hyb4 --confirm
$py $S transplant --src tr_v2_eq2,r_mount_eq2 --bands broadband-standing --dst tr_v2_ts --confirm
$py $S combine --src tr_v2_ts,r_mount_eq2 --sway-gyr tr_v2_ts --dst hyb5 --confirm
METHODS=body,rout,r_mount,r_mount_eq2,tr_v2,hyb2_eq2,hyb3,hyb4,hyb5
$py Claude_try/experiments/08_confirm/evaluate.py --roles confirm --methods "$METHODS"
echo CONFIRM_DONE
