#!/usr/bin/env bash
# Experiment 22 (see PLAN.md, written before step d was run). Clinical information in two signal sets.
#   a  which signal files are behind each fall figure; every checksum recomputed
#   b  clinical variables (person-level table stays in Claude_try/private)
#   c  plain statistics of the signal files
#   d  leave-pair-out concordance: check against the stored fall AUCs, main run with 2,000 shuffles, two sensitivity
#      runs, and the post hoc run with sex, age, height and weight removed (about 35 minutes on 16 cores)
#   e  statistics and corrections   f  single features   g  figures
# Clean PYTHONPATH (not Claude_try/env.sh): the fall project's package is imported.
set -euo pipefail
cd "$(dirname "$0")"
python="$HOME/fall_project/.venv/bin/python"
logs=../../private/logs
mkdir -p "$logs"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
$python a_trace_signals.py
$python b_clinical.py > "$logs/clinical_variables.log"
$python c_descriptors.py
$python d_concordance.py --stage check --workers "${WORKERS:-16}"
for stage in main penalty logistic adjusted; do
    sets=a40v2_oe,gvhmr_wimusim
    [[ $stage == main || $stage == adjusted ]] && sets=$sets,worn
    $python d_concordance.py --stage "$stage" --sets "$sets" --workers "${WORKERS:-16}" > "$logs/clinical_$stage.log" 2>&1
done
$python e_statistics.py > "$logs/clinical_statistics.log"
$python f_features.py > "$logs/clinical_features.log"
$python g_figures.py
echo CLINICAL_INFORMATION_DONE
