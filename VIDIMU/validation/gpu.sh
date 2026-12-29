#!/usr/bin/env bash
# One shard per device, with one loaded model at a time. Each stage skips its own completed trials.
set -eo pipefail
source "$(dirname "$0")/env.sh"
gpu=$1
shards=${2:-2}
export CUDA_VISIBLE_DEVICES="$gpu"
run_stage () {
    label=$1
    interpreter=$2
    script=$3
    artifact=$4
    for attempt in 1 2; do
        echo "$(date -Is) GPU $gpu $label attempt $attempt"
        "$interpreter" -u "$script" "$gpu" "$shards" >>"logs/$label$gpu.log" 2>&1 || true
        if "$ROOT/.venv/bin/python" - "$gpu" "$shards" "$artifact" <<'PY'
import sys
from paths import WORK,ids
a,n,fmt=sys.argv[1:]
missing=[c for c in ids()[int(a)::int(n)] if not (WORK/fmt.format(c)).is_file()]
if missing:raise SystemExit(f'{len(missing)} missing, starting with {missing[0]}')
PY
        then return 0; fi
    done
    return 1
}
run_stage pose "$PP" pose.py "pose/{}.npz"
run_stage body "$GP" body.py "gvhmr/{}/hmr4d_results.pt"
run_stage htd "$GP" refine_body.py "htd/{}/done"
echo "$(date -Is) GPU $gpu finished"
