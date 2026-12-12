#!/usr/bin/env bash
set -euo pipefail

step=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
archive=$(cd "$step/../.." && pwd)
storage=/Data/zkavian/reconstruct_sensors_by_camera
py="$storage/envs/gvhmr/bin/python"
out=$(realpath -m "${1:-$archive/Results/alltracker_full}")
manifest="$archive/Results/GVHMR_WIMUSim_enhancement/analysis/step1/manifest.csv"
mkdir -p "$out"
exec 9>"$out/job.lock"
flock -n 9
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1

status() {
  printf '%s %s\n' "$(date -u +%FT%TZ)" "$*" > "$out/status.tmp"
  mv "$out/status.tmp" "$out/status.txt"
}
trap 'code=$?; if (( code != 0 )); then status "failed (exit $code)"; fi' EXIT

track() {
  local code=0
  local pids=()
  for gpu in 0 1; do
    CUDA_VISIBLE_DEVICES=$gpu "$py" "$step/run_alltracker.py" --repo "$storage/upstream/alltracker" --checkpoint "$storage/upstream/checkpoints/alltracker.pth" --manifest "$manifest" --output "$out" --shards 2 --shard "$gpu" >> "$out/gpu$gpu.log" 2>&1 &
    pids+=("$!")
  done
  for pid in "${pids[@]}"; do
    wait "$pid" || code=1
  done
  return "$code"
}

status "tracking on GPUs 0 and 1"
if ! track; then
  status "retrying unfinished views"
  track
fi

status "extracting scaled lumbar IMUs on CPU"
standing="$out/standing_scaled"
if [[ ! -f "$standing/run.json" ]] || ! "$py" -c 'import json, sys; sys.exit(json.load(open(sys.argv[1]))["status"] != "finished")' "$standing/run.json"; then
  if [[ -e "$standing" ]]; then
    previous=$(mktemp -d "$out/.previous-standing.XXXXXXXX")
    mv -T "$standing" "$previous/standing_scaled"
  fi
  "$py" "$step/run_standing.py" --tracker alltracker --tracks-root "$out/tracks" --manifest "$manifest" --camera average --motion pelvis --upper-hz 1 --conversion scaled --output "$standing"
fi

status "evaluating against the archived Step 2 settings on CPU"
if [[ ! -d "$out/comparison" ]]; then
  stage=$(mktemp -d "$out/.comparison.XXXXXXXX")
  "$py" "$step/step2/evaluate_alltracker.py" --manifest "$manifest" --tracks-root "$out/tracks" --output "$stage/output" --workers 8
  mv -T "$stage/output" "$out/comparison"
  rmdir "$stage"
fi

status "completed"
