#!/bin/bash
# Everything that follows the HTD-Refine runs, for all clips that have a refinement. Run from the repository root:
#   source Claude_try/new_pipline/env.sh; export py gp; bash 12_followup/after_htd.sh
set -e; : "${py:?source env.sh and export py gp}" "${gp:?}"
R=$PWD/05_simulation/recorder/private; B=$PWD/01b_body/private; D=$PWD/12_followup/private/sets
quiet() { grep -v "libva\|RuntimeWarning\|_ureduce\|Gimbal\|simulate\|FutureWarning\|pd.concat\|pybullet" || true; }
echo "== virtual sensors from the refined body"
OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES="" "$gp" 12_followup/htd_signals.py 2>&1 | quiet | tail -6
echo "== tracks on the refined body"
"$py" 12_followup/htd_tracks.py 2>&1 | quiet | tail -7
echo "== quiet-stance term"
"$py" 12_followup/build_quiet.py htd_quiet_dn=$B/htdref:dn:nominal htd_uniform_quiet_dn=$D/htd_uniform:dn:nominal 2>&1 | grep "sway\|quiet"
echo "== features"
"$py" 12_followup/extract.py gv=$B/gv:own htdref=$B/htdref:own matched=$B/matched:own htd_uniform=$D/htd_uniform:own \
      htd_quiet_dn=$D/htd_quiet_dn:own htd_uniform_quiet_dn=$D/htd_uniform_quiet_dn:own 2>&1 | quiet | tail -7
echo "== main features, all clips"
"$py" 12_followup/score.py all gv,matched,htdref,htd_uniform,htd_quiet_dn,htd_uniform_quiet_dn,stage_quiet_dn,uniform_quiet_dn,rout 2>&1 | quiet | grep "group\| all \|standing \| moving \|worn link\|people"
"$py" 12_followup/score.py all_round2 gv,htdref,htd_quiet_dn,uniform_quiet_dn,rout,round2 2>&1 | quiet | grep "group\| all \|standing \| moving \|worn link\|people"
echo "== waveforms, all clips"
"$gp" 12_followup/waves.py all gv=$B/gv matched=$B/matched htdref=$B/htdref htd_uniform=$D/htd_uniform recorder_uniform=$R/uniform \
      uniform_quiet_dn=$D/uniform_quiet_dn@$R/uniform htd_quiet_dn=$D/htd_quiet_dn@$B/htdref 2>&1 | quiet | tail -62
echo "== strides"
"$py" 12_followup/stride_peaks.py gv:$B/gv htdref:$B/htdref 2>&1 | quiet
"$py" 12_followup/strides.py gv:$B/gv:own htdref:$B/htdref:own 2>&1 | quiet | tail -3
echo "== pooled stride-time variability, worn sensors cut to the same walking clips"
"$py" - <<'EOF'
import pandas as pd
from pathlib import Path
S = Path('12_followup/private/strides')
clips = set(pd.read_csv(S / 'gv_peaks.csv.gz').clip_id)
for name in ('worn', 'worn_peaks'):
    t = pd.read_csv(S / f'{name}.csv.gz')
    t[t.clip_id.isin(clips)].to_csv(S / f"{name.replace('worn', 'worn_all')}.csv.gz", index=False)
EOF
STRIDES_OUT=all_strides "$py" 12_followup/strides_score.py worn_all gv htdref worn_all_peaks gv_peaks htdref_peaks 2>&1 | quiet | grep "source\| 789 \|_peaks: pooled, 3-MAD"
