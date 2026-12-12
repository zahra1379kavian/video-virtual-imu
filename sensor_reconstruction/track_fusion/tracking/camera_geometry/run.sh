#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
out=stage_6_7/results
mkdir -p "$out"
exec 9>"$out/pipeline.lock"
flock -n 9
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
py=/Data/zkavian/reconstruct_sensors_by_camera/envs/gvhmr/bin/python
workers=${WORKERS:-6}
"$py" -u -m stage_6_7.geometry --workers "$workers"
for phase in prepare fit join; do
    "$py" -u -m stage_6_7.experiment "$phase" --workers "$workers"
done
for method in simple joined; do
    "$py" -u -m stage_0.scoreboard "$out/${method}_imu" --output "$out/${method}_scores" --workers "$workers"
done
"$py" -u -m stage_6_7.decision
"$py" -u -m stage_0.scoreboard "$out/virtual_imu" --output "$out/scoreboard" --workers "$workers"
"$py" - <<'PY'
import pandas as pd
from camera_geometry.geometry import OUT
table = pd.read_csv(OUT/'scoreboard/features.csv',keep_default_na=False)
table.replace({'method':{'candidate':'final'}}).to_csv(OUT/'all_features.csv',index=False)
PY
"$py" -u downstream.py --output "$out" --workers "$workers"
"$py" -u -m stage_6_7.paper
"$py" -u -m stage_6_7.tables
"$py" -u -m stage_6_7.verify
