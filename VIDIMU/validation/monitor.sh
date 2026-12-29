#!/usr/bin/env bash
# Read-only progress report, including any per-clip worker errors.
source "$(dirname "$0")/env.sh"
date -Is
if [[ ! -f "$VIDIMU_WORK/clips.txt" && -f archive/SHA256SUMS ]]; then
    echo "Published and verified in $(readlink -f archive)"
    cat archive/analysis/checks.json
    exit 0
fi
"$AP" - <<'PY'
from paths import WORK,ids
for pattern in ['pose/{}.npz','gvhmr/{}/hmr4d_results.pt','htd/{}/done','signals/htd_quiet_dn/{}.npz']:
    done=[i for i,c in enumerate(ids()) if (WORK/pattern.format(c)).exists()]
    print(pattern.split('/')[0],len(done),'of',len(ids()),'per GPU shard',sum(i%2==0 for i in done),sum(i%2 for i in done))
PY
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv
for i in 0 1; do
    for stage in pose body htd; do
        if [ -f "logs/$stage$i.log" ]; then
            grep -aE 'FAILED|Traceback' "logs/$stage$i.log" |cut -c1-100|tail -3
        fi
    done
    tail -n 2 "logs/shard$i.log"
done
