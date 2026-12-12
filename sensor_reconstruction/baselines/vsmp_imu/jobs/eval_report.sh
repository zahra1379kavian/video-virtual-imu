#!/usr/bin/env bash
# Phase 5 on the evaluation run: waits for both method chains, then builds every table, figure and the report.
cd "$(dirname "$0")/.."
S="${VIRTUAL_IMU_STUDY_STORE:-/Data/zkavian/reconstruct_sensors_by_camera}"
K=$S/envs/kimodo/bin/python; G=$S/envs/gvhmr/bin/python
L=jobs/logs
rm -f $L/eval_report.done
until [ -f $L/eval_chain_A.done ] && [ -f $L/eval_chain_B.done ]; do sleep 60; done
# diagnostic P1 on the evaluation clips (CPU), then its units
(export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""; $K -m POSE2IMU.p1_imu --scope eval --workers 20 > $L/p1_eval.log 2>&1)
$G -m sensor_reconstruction.evaluation.route_comparison.units --route P1 --scope eval --source imu --kinds clips --workers 26 > $L/p1_extract_eval.log 2>&1
ROUTES="A-camera A-known A P1 B-camera B-folds B"
rm -f results/routes/eval/agreement_all_routes.csv results/routes/eval/classification_all_routes.csv
$G -m sensor_reconstruction.evaluation.route_comparison.summarize --scope eval --routes $ROUTES > $L/summarize_eval.log 2>&1
$G -m sensor_reconstruction.evaluation.route_comparison.atlas --scope eval --routes $ROUTES > $L/atlas_eval.log 2>&1
$G -m sensor_reconstruction.evaluation.route_comparison.classify --routes R0 $ROUTES > $L/classify_eval.log 2>&1
$G -m sensor_reconstruction.evaluation.route_comparison.signal_review --scope eval --routes $ROUTES > $L/signal_review_eval.log 2>&1
$G -m sensor_reconstruction.evaluation.route_comparison.signal_agreement --scope eval --routes P1 B-camera B-folds B > $L/signal_agreement_eval.log 2>&1
$G -m sensor_reconstruction.evaluation.route_comparison.stretch --scope eval --routes A-camera A-known A B-camera B-folds B > $L/stretch_eval.log 2>&1
$G -m sensor_reconstruction.evaluation.route_comparison.completion --scope eval > $L/completion_eval.log 2>&1
$G -m sensor_reconstruction.evaluation.route_comparison.report --scope eval > $L/report_eval.log 2>&1
echo "exit $?" > $L/eval_report.done
