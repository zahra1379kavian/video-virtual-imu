"""Where does the stillness weight open? Refined body only; every clip; no worn data.

Usage: cont_audit.py   -> cont_by_task.csv (aggregate), private/cont_audit.csv (one row per stretch)
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

import vimu

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import quiet  # noqa: E402
import quiet_cont  # noqa: E402

BODY = HERE.parent / '01b_body/private/htdref'


def one(r):
    cid = r['clip_id']
    path = BODY / f'{cid}.npz'
    if not path.exists():
        return []
    c = vimu.load(cid)
    with np.load(path) as f:
        c = c | dict(body_pos=f['pos'], body_quat=f['quat'])
    fs = float(c['fs'])
    h = quiet.body_height(r)
    q, st, v = quiet_cont.weight(c, h)
    hard, hard_st = quiet.gate(c, h)
    base = dict(clip_id=cid, subject=r['subject'], task=r['task'], cohort=r['cohort'], seconds=len(q) / fs,
                weight=float(q.mean()), hard=float(hard.mean()), stretches=len(st))
    if not st:
        return [base | dict(start=np.nan, length=0.0, mean_w=0.0)]
    return [base | dict(start=s.start / fs, length=(s.stop - s.start) / fs, mean_w=float(q[s].mean())) for s in st]


if __name__ == '__main__':
    with ProcessPoolExecutor(10) as pool:
        t = pd.DataFrame([x for part in pool.map(one, vimu.catalog().to_dict('records'), chunksize=8) for x in part])
    t.to_csv(HERE / 'private/cont_audit.csv', index=False)
    clip = t.groupby(['task', 'clip_id']).agg(weight=('weight', 'first'), hard=('hard', 'first'), stretches=('stretches', 'first'),
                                             seconds=('seconds', 'first'), longest=('length', 'max')).reset_index()
    g = clip.groupby('task').agg(clips=('clip_id', 'size'), open_clips=('stretches', lambda x: int((x > 0).sum())),
                                 hard_open=('hard', lambda x: int((x > 0).sum())), share_of_time=('weight', 'mean'),
                                 hard_share=('hard', 'mean'), median_longest_s=('longest', lambda x: float(np.median(x[x > 0])) if (x > 0).any() else 0.0))
    s = t[t.length > 0]
    g['stretches'] = s.groupby('task').size()
    g['median_stretch_s'] = s.groupby('task').length.median()
    g['people_open'] = s.groupby('task').subject.nunique()
    g.to_csv(HERE / 'cont_by_task.csv')
    pd.set_option('display.width', 220)
    print(g.round(3).to_string())
    print(s.groupby('task').length.describe().round(2).to_string())
