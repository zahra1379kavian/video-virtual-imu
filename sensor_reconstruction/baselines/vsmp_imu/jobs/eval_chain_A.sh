#!/usr/bin/env bash
# Evaluation run, Method A (34 participants, 401 pieces): describe (both GPUs, ~13 h) -> program and prompt ->
# HY-Motion (one process per GPU, ~2 h) -> IMUSim -> grounding (A, A-known) + filter -> export and extraction.
cd "$(dirname "$0")/.."
S="${VIRTUAL_IMU_STUDY_STORE:-/Data/zkavian/reconstruct_sensors_by_camera}"
K=$S/envs/kimodo/bin/python; G=$S/envs/gvhmr/bin/python; V=$S/envs/vsmp/bin/python
L=jobs/logs
rm -f $L/eval_chain_A.done $L/eval_A_gpu.done
# wait until the development joined generation has released the GPUs
until grep -q "JOINED DONE" $L/b4_joined_dev_0.log 2>/dev/null && grep -q "JOINED DONE" $L/b4_joined_dev_1.log 2>/dev/null; do sleep 20; done
$G -m sensor_reconstruction.evaluation.route_comparison.lock check > $L/eval_A_lock_check.log 2>&1
$K -m method_a.run_describe --scope eval > $L/a_describe_eval.log 2>&1
$G -m method_a.build_smp --scope eval > $L/a_build_smp_eval.log 2>&1
bash jobs/a_motion.sh eval A
echo "exit 0" > $L/eval_A_gpu.done                      # GPUs free from here: the Method B chain starts
OMP_NUM_THREADS=1 $V -m method_a.run_imu --scope eval --route A --workers 22 > $L/a_imu_eval.log 2>&1
bash jobs/a_grounding.sh eval A
bash jobs/a_extract.sh eval
echo "exit $?" > $L/eval_chain_A.done
