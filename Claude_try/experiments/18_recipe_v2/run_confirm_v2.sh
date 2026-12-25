#!/usr/bin/env bash
# Experiment 18. The second-round recipe on the 12 confirmation people (their second use: see FROZEN_V2.md).
# Everything is fitted on the 23 explore and 5 development people: translator, scales, mount rotations; spectral gains
# from the explore people's held-out predictions. The confirmation people's worn sensors are read to score and for the
# one clock offset per recording that every method's score shares.
set -euo pipefail
cd "$(dirname "$0")/../../.." && source Claude_try/env.sh && source Claude_try/experiments/18_recipe_v2/env_v2.sh
S=Claude_try/lib/stages.py; T=tr_v4a; tag=v4a; C=--confirm
CONFIG='{"width":96,"dilations":[1,2,4,8,16,32],"dropout":0.3,"weight_decay":0.05,"mirror":0.5,"steps":800,"lr":0.001,"noise":0.1,"site_drop":0.15,"log_every":400,"inputs":["body","rout","grav","x:tat_all_x1","task"]}'
$py Claude_try/experiments/03_translator/run.py --name $T --confirm --gpu "${GPU:-1}" --config "$CONFIG"
$py $S mount --src body --source body --dst v4_c_mount $C
$py $S mount --src rout --source rout --dst v4_r_mount $C
$py $S equalise --src v4_r_mount --dst v4_r_mount_eq $C
$py $S assemble --src $T $C
$py $S equalise --src $T --dst ${T}_eq $C
$py $S transplant --src ${T}_eq,v4_r_mount_eq --bands broadband-standing --dst ${T}_ts $C
$py $S combine --src ${T}_ts,v4_r_mount_eq --sway-gyr ${T}_ts --dst ${tag}_hyb5 $C
$py $S assemble --src r_mount --dst v4_o_mount $C
$py $S equalise --src v4_o_mount --dst v4_o_mount_eq $C
$py $S wiener --src v4_r_mount --dst v4_r_mount_w $C
$py $S crossover --src v4_o_mount,v4_r_mount_w --hz 0.5 --dst v7_stand $C
$py $S route --src ${tag}_hyb5,v4_o_mount_eq --dst ${tag}_s_oe $C        # recommended
$py $S route --src ${tag}_hyb5,v7_stand --dst ${tag}_s_x $C             # alternative standing signal
$py $S route --src v4_r_mount_eq,v4_o_mount_eq --dst v4_cal $C          # calibration only, no network
$py Claude_try/experiments/08_confirm/evaluate.py --roles confirm --methods "${METHODS:-body,rout,hyb5,v4_cal,tr_v4a,v4a_hyb5,v4a_s_oe,v4a_s_x}" --reference rout --out 18_recipe_v2
echo CONFIRM_V2_DONE
