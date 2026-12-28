#!/usr/bin/env bash
# Run from any directory in a checkout with the lab study store and original follow-up artifacts.
set -eo pipefail
cd "$(dirname "$0")/../../.."
source Claude_try/new_pipline/env.sh
set -u
export PYTHONPATH="$new/12_followup:$new/01b_body:$PYTHONPATH"
export gp
vp="$VIRTUAL_IMU_STUDY_STORE/envs/vsmp/bin/python"
cd 13_comparisons
mkdir -p private
exec 9>private/run.lock
flock -n 9
mode=${1:-all}
case "$mode" in
    all|prepare|predict|extract|score|figures|test) ;;
    *) echo "Choose all, prepare, predict, extract, score, figures or test" >&2; exit 2 ;;
esac
run_phase() {
    [[ "$mode" == all || "$mode" == "$1" ]]
}
if run_phase prepare; then bash prepare.sh; fi
if run_phase predict; then
    # The GPU workers partition the 747 motions by sorted filename.
    # CPU workers can start consuming the visual inputs before the GPU pass ends.
    pids=()
    for gpu in 0 1; do
        CUDA_VISIBLE_DEVICES=$gpu "$gp" -u encode.py "$gpu" 2 >"private/encode$gpu.log" 2>&1 &
        pids+=("$!")
    done
    export CUDA_VISIBLE_DEVICES=""
    "$gp" -u world.py --wait --workers 4 >private/world.log 2>&1 &
    pids+=("$!")
    "$gp" -u simulate.py gs wham ws --wait --workers 4 >private/wimu.log 2>&1 &
    pids+=("$!")
    "$vp" -u simulate.py hi wsi --wait --workers 8 >private/imu.log 2>&1 &
    pids+=("$!")
    "$py" -u stance.py ablation --workers 5 >private/ablation.log 2>&1 &
    pids+=("$!")
    failed=0
    for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
    [[ "$failed" == 0 ]] || { echo "Prediction failed. Inspect private/*.log" >&2; exit 1; }
fi
export CUDA_VISIBLE_DEVICES=""
if run_phase extract; then
    for panel in anchor ablation external; do
        "$py" -u measure.py "$panel" --workers 10 >"private/${panel}_extract.log" 2>&1
    done
fi
if run_phase score; then
    for panel in anchor ablation external; do "$py" -u evaluate.py "$panel"; done
fi
if run_phase test; then
    "$vp" checks.py imusim
    "$gp" checks.py wimusim
    "$py" checks.py results
    "$py" provenance.py "$gp" "$vp"
fi
if run_phase figures; then "$py" render.py; fi
