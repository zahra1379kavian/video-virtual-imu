"""Where does the quiet-stance gate open? Body model only; every clip; no worn data."""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
import vimu
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import quiet

def one(r):
    c = vimu.load(r['clip_id'])
    q, st = quiet.gate(c, quiet.body_height(r))
    fs = float(c['fs'])
    return dict(clip_id=r['clip_id'], subject=r['subject'], task=r['task'], cohort=r['cohort'], seconds=len(q) / fs,
                gated=float(q.mean()), stretches=len(st), longest=max([(s.stop - s.start) / fs for s in st], default=0.0))

if __name__ == '__main__':
    with ProcessPoolExecutor(8) as pool:
        t = pd.DataFrame(pool.map(one, vimu.catalog().to_dict('records'), chunksize=8))
    t.to_csv(HERE / 'private/gate_audit.csv', index=False)
    g = t.groupby('task').agg(clips=('gated', 'size'), open_clips=('stretches', lambda x: int((x > 0).sum())),
                              median_share=('gated', 'median'), mean_share=('gated', 'mean'), longest_s=('longest', 'max'))
    g.to_csv(HERE / 'gate_by_task.csv')
    print(g.round(3).to_string())
    print(t[(t.task != 'sway') & (t.stretches > 0)][['clip_id', 'task', 'seconds', 'gated', 'longest']].to_string())
    print(t[(t.task == 'sway') & (t.gated < .8)][['clip_id', 'seconds', 'gated', 'longest']].to_string())
