#!/usr/bin/env bash
# Experiment 18, explore people. Post-processing of a second-round translator (argument: its name, e.g. tr_v4a) into
# the candidate signals, with every fitted quantity taken from the other folds (as in experiment 08).
#   v4_c_mount, v4_r_mount        frame only: body model; second routed signal (standing from 30 Hz tracks)
#   v4_r_mount_eq                 frame + spectrum: calibration only, no network
#   <T>_eq                        translator, spectrum corrected
#   <tag>_hyb5                    the frozen recipe's logic on the new inputs (standing: total power from physics)
#   <tag>_hyb3                    amount of motion per band from physics in every task, physics gyroscope
#   <tag>_hyb6                    moving tasks as hyb5, standing: the calibrated physics signal itself
#   <tag>_hyb7                    as hyb5 with the translator's gyroscope in moving tasks too (amount of motion per band from physics)
set -euo pipefail
cd "$(dirname "$0")/../../.." && source Claude_try/env.sh && source Claude_try/experiments/18_recipe_v2/env_v2.sh
T=$1; tag=${T#tr_}
S=Claude_try/lib/stages.py
if [ ! -d Claude_try/private/pred/v4_r_mount_eq ]; then
  $py $S mount --src body --source body --dst v4_c_mount
  $py $S mount --src rout --source rout --dst v4_r_mount
  $py $S equalise --src v4_r_mount --dst v4_r_mount_eq
fi
$py $S assemble --src $T
$py $S equalise --src $T --dst ${T}_eq
$py $S transplant --src ${T}_eq,v4_r_mount_eq --bands broadband-standing --dst ${T}_ts
$py $S combine --src ${T}_ts,v4_r_mount_eq --sway-gyr ${T}_ts --dst ${tag}_hyb5
$py $S transplant --src ${T},v4_r_mount_eq --dst ${T}_tp
$py $S combine --src ${T}_tp,v4_r_mount_eq --dst ${tag}_hyb3
$py $S route --src ${tag}_hyb5,v4_r_mount_eq --dst ${tag}_hyb6
$py $S transplant --src ${T}_eq,v4_r_mount_eq --dst ${T}_tq
$py $S route --src ${T}_tq,${tag}_hyb5 --dst ${tag}_hyb7
echo STAGES_DONE $T
