"""Image-plane track correction on top of the HTD-refined body: are tracks still needed once the body is refined?

Same measurement and solver as the 'uniform' control of Stage A (03_measurements/observe.py, 04_stage_a/refine_a.py,
recorder branch): tracks replace the body's in-plane motion wherever they are supported, 0.1-6 Hz. Two differences:
the body is the HTD-refined one, and no line-of-sight attenuation is applied, because HTD-Refine already brings the
line-of-sight amplitude below the worn one (htd_jerk_depth.csv). Orientation and gyroscope stay those of the HTD body.
Nothing is fitted; no worn data, no task label.
Output: private/sets/htd_uniform/<clip_id>.npz (acc, gyr, quat, pos in the HTD body's own nominal frames)
"""
import os
os.environ['PIPE_BRANCH'] = 'recorder'
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

import vimu
import observe
from fit import dd
from refine_a import taper

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / '01b_body/private/htdref'
DST = HERE / 'private/sets/htd_uniform'


def one(row):
    cid = row['clip_id']
    path = SRC / f'{cid}.npz'
    if not path.exists():
        return None
    with np.load(path) as f:
        acc, gyr, quat, pos = [f[k].astype(float) for k in ('acc', 'gyr', 'quat', 'pos')]
    clip = vimu.load(cid)
    fs = float(clip['fs'])
    note = dict(clip_id=cid, task=row['task'], subject=row['subject'], usable=0)
    o = observe.observation(cid, clip | dict(body_pos=pos, body_quat=quat), row['camera'])
    change = np.zeros_like(pos)
    if o is not None and all(np.isfinite(x).all() for x in o.values()):
        share = taper(np.broadcast_to(o['support'], o['plane'].shape[:3]).copy(), fs)
        change = observe.filt((o['plane'] * share[..., None]).sum(0), fs, 6).swapaxes(0, 1)        # (15, T, 3) world
        note.update(usable=1, support=float((o['support'] > .5).mean()), change_mm=float(1000 * np.sqrt(np.mean(change ** 2))))
    q = Rotation.from_quat(quat[..., [1, 2, 3, 0]].reshape(-1, 4))
    diff = q.inv().apply(dd(change.swapaxes(0, 1), fs).swapaxes(0, 1).reshape(-1, 3)).reshape(acc.shape)
    new = acc + diff
    assert np.isfinite(new).all()
    note['acc_change'] = float(np.sqrt(np.mean(diff ** 2)))
    np.savez(DST / f'{cid}.npz', acc=new.astype('f'), gyr=gyr.astype('f'), quat=quat.astype('f'), pos=(pos + change).astype('f'))
    return note


if __name__ == '__main__':
    DST.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(8) as pool:
        notes = pd.DataFrame([n for n in pool.map(one, vimu.catalog().to_dict('records'), chunksize=4) if n])
    notes.to_csv(HERE / 'private/htd_uniform.csv', index=False)
    print(notes.groupby('task').agg(clips=('usable', 'size'), usable=('usable', 'sum'), support=('support', 'median'),
                                    change_mm=('change_mm', 'median'), acc_change=('acc_change', 'median')).round(3).to_string())
