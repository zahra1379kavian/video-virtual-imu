#!/usr/bin/env bash
# Experiment 19 (see PLAN.md, written before this was run). Fall classification with the second-round signals.
#   1  make_signals_v2.py   (run separately) frozen recipe for all 40 people in 8 participant folds -> pred/a40v2_*
#   2  build_inputs.py      signals into copies of the study's exported virtual-IMU files
#   3  run_fall.py          the project's fall-classification code, unchanged
#   4  compare.py, agreement.py, a_attenuation.py   tables in tables/19_fall_v2/
set -euo pipefail
cd "$(dirname "$0")/../../.."
old=Claude_try/experiments/11_fall_classification
logs=Claude_try/private/logs
sets="${SETS:-a40v2_oe a40v2_x}"
python="$HOME/fall_project/.venv/bin/python"
( source Claude_try/env.sh
  for s in $sets; do $py $old/build_inputs.py --set "$s"; done )
export TMPDIR="$PWD/Claude_try/private/tmp" CLAUDE_TRY_PRIVATE="$PWD/Claude_try/private" CLAUDE_TRY_FALL_TABLES=tables/19_fall_v2
for s in $sets; do
    $python $old/run_fall.py --set "$s" --stage prepare --device "cuda:${GPU:-0}" --workers 10 > "$logs/fall_${s}_prepare.log" 2>&1
    $python $old/run_fall.py --set "$s" --stage evaluate --workers "${WORKERS:-14}" > "$logs/fall_${s}_evaluate.log" 2>&1
    $python $old/run_fall.py --set "$s" --stage summarise > "$logs/fall_${s}_summarise.log" 2>&1
    $python $old/run_fall.py --set "$s" --stage plot > "$logs/fall_${s}_plot.log" 2>&1
    echo "finished $s"
done
all="a40_hyb5,${sets// /,}"
$python $old/compare.py --sets "$all"
$python $old/agreement.py --sets "$all"
( source Claude_try/env.sh && $py Claude_try/experiments/19_fall_v2/a_attenuation.py "rout,a40_hyb5,${sets// /,}" Claude_try/tables/19_fall_v2 )
echo FALL_V2_DONE
