#!/usr/bin/env bash
# Experiment 18, explore people (or --confirm). Standing-signal options, each joined with the moving-task signal of
# <tag>_hyb5 (argument 1: translator name).
#   v4_o_mount      the report's routed standing signal in the worn frame (its own spectrum)
#   v4_o_mount_eq   the same with the spectrum set to the worn average
#   v4_r_mount_eq   pendulum from 30 Hz full-resolution tracks, spectrum set to the worn average
#   v7_stand        the report's signal below 0.5 Hz + the 30 Hz pendulum above, weighted band by band by how well it follows the worn sensors
# r_mount (first round) is the report's routed signal after the mount rotation; it is only re-assembled here.
set -euo pipefail
cd "$(dirname "$0")/../../.." && source Claude_try/env.sh && source Claude_try/experiments/18_recipe_v2/env_v2.sh
T=$1; tag=${T#tr_}; C=${2:-}
S=Claude_try/lib/stages.py
$py $S assemble --src r_mount --dst v4_o_mount $C
$py $S equalise --src v4_o_mount --dst v4_o_mount_eq $C
$py $S wiener --src v4_r_mount --dst v4_r_mount_w $C
$py $S crossover --src v4_o_mount,v4_r_mount_w --hz 0.5 --dst v7_stand $C
for pair in "o:v4_o_mount" "oe:v4_o_mount_eq" "re:v4_r_mount_eq" "x:v7_stand"; do
  $py $S route --src ${tag}_hyb5,${pair#*:} --dst ${tag}_s_${pair%%:*} $C
done
echo STANDING_DONE
