#!/usr/bin/env bash
# Experiment 11. Fall classification with the new signals (see PLAN.md, written before this was run).
#
#   1  make_signals.py   frozen recipe for all 40 people in 8 participant folds, and for the 5 development people
#   2  build_inputs.py   signals into copies of the study's exported virtual-IMU files
#   3  run_fall.py       the project's fall-classification code, unchanged, reading those copies
#   4  compare.py        AUC by test and differences to the existing results
#   5  agreement.py      ranking of people by virtual and by worn movement measures (no labels)
#
# Steps 1-2 use Claude_try's environment; steps 3-5 use a clean PYTHONPATH so the two code bases do not collide.
set -euo pipefail
cd "$(dirname "$0")/../../.."
here=Claude_try/experiments/11_fall_classification
logs=Claude_try/private/logs
sets="a40_hyb5 a40_r_mount_eq2 a40_tr_v2 delivered_hyb5"
python="$HOME/fall_project/.venv/bin/python"

if [ "${1:-all}" = signals ] || [ "${1:-all}" = all ]; then
    ( source Claude_try/env.sh
      $py $here/make_signals.py --scheme check
      $py $here/make_signals.py --scheme all40 --gpu "${GPU:-1}"
      $py $here/make_signals.py --scheme development --gpu "${GPU:-1}" )
fi
if [ "${1:-all}" = inputs ] || [ "${1:-all}" = all ]; then
    ( source Claude_try/env.sh
      for s in $sets; do $py $here/build_inputs.py --set "$s"; done )
fi
if [ "${1:-all}" = fall ] || [ "${1:-all}" = all ]; then
    export TMPDIR="$PWD/Claude_try/private/tmp" CLAUDE_TRY_PRIVATE="$PWD/Claude_try/private"
    for s in rout_check $sets; do
        $python $here/run_fall.py --set "$s" --stage prepare --device "cuda:${GPU:-1}" --workers 10 > "$logs/fall_${s}_prepare.log" 2>&1
        $python $here/run_fall.py --set "$s" --stage evaluate --workers "${WORKERS:-14}" > "$logs/fall_${s}_evaluate.log" 2>&1
        $python $here/run_fall.py --set "$s" --stage summarise > "$logs/fall_${s}_summarise.log" 2>&1
        $python $here/run_fall.py --set "$s" --stage plot > "$logs/fall_${s}_plot.log" 2>&1
        echo "finished $s"
    done
fi
if [ "${1:-all}" = compare ] || [ "${1:-all}" = all ]; then
    export CLAUDE_TRY_PRIVATE="$PWD/Claude_try/private"
    $python $here/compare.py --sets "${sets// /,},rout_check"
    $python $here/agreement.py --sets "${sets// /,}"
    ( source Claude_try/env.sh && $py Claude_try/experiments/09_report/fig_fall.py )
fi
