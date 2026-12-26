# source from repository root
source Claude_try/env.sh
new="$ct/new_pipline"
export VIRTUAL_IMU_VENDOR="$HOME/fall_project/reconstruct_sensors_by_camera/vendor"
export PYTHONPATH="$new:$new/03_measurements:$new/03b_uncertainty:$new/04_stage_a:$new/05_simulation:$new/11_evaluation:$ct/literature_features:$VIRTUAL_IMU_VENDOR/WIMUSim:$PYTHONPATH"
gp=$VIRTUAL_IMU_STUDY_STORE/envs/gvhmr/bin/python
umask 077
cd "$new"
