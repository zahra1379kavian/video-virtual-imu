#!/usr/bin/env bash
# Early evaluation report with Method A (and P1 if it is ready), built as soon as Method A's chain is finished,
# so that results exist before Method B ends. The full report (jobs/eval_report.sh) later rebuilds every table
# and figure with Method B included.
cd "$(dirname "$0")/.."
G=/Data/zkavian/reconstruct_sensors_by_camera/envs/gvhmr/bin/python
L=jobs/logs
rm -f $L/eval_report_interim.done
until [ -f $L/eval_chain_A.done ]; do sleep 60; done
[ -f $L/eval_chain_B.done ] && exit 0                    # the full report is being built already
ROUTES="A-camera A-known A"
[ -f $L/eval_P1.done ] && ROUTES="$ROUTES P1"
rm -f results/routes/eval/agreement_all_routes.csv results/routes/eval/classification_all_routes.csv
$G -m sensor_reconstruction.evaluation.route_comparison.summarize --scope eval --routes $ROUTES > $L/interim_summarize_eval.log 2>&1
$G -m sensor_reconstruction.evaluation.route_comparison.atlas --scope eval --routes $ROUTES > $L/interim_atlas_eval.log 2>&1
$G -m sensor_reconstruction.evaluation.route_comparison.classify --routes R0 $ROUTES > $L/interim_classify_eval.log 2>&1
$G -m sensor_reconstruction.evaluation.route_comparison.signal_review --scope eval --routes $ROUTES > $L/interim_signal_review_eval.log 2>&1
$G -m sensor_reconstruction.evaluation.route_comparison.stretch --scope eval --routes A-camera A-known A > $L/interim_stretch_eval.log 2>&1
$G -m sensor_reconstruction.evaluation.route_comparison.completion --scope eval > $L/interim_completion_eval.log 2>&1
$G -m sensor_reconstruction.evaluation.route_comparison.report --scope eval > $L/interim_report_eval.log 2>&1
STATUS=$?
[ -f results/REPORT_eval.md ] && cp results/REPORT_eval.md results/REPORT_eval_methodA_interim.md
echo "exit $STATUS routes: $ROUTES $(date)" > $L/eval_report_interim.done
