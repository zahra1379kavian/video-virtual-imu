"""Stride events of every walking clip, from worn and virtual signals, with the study's own extractor.

T8 showed that complete strides pooled across the visible stretches keep the relation of stride-time SD to
frailty, but it took the strides from the full worn recording. This script asks the open part: can the strides be
detected on the clips themselves, from the worn sensors cut to the clip and from the virtual sensors?

For every walking clip and source it stores each stride_time and step_time event of the study extractor
(fusion_workflow.extract_features -> details['temporal']) with start and end on the video clock.
Worn events are moved by the frozen video-to-worn lag so that all sources share one clock
(a worn sample i belongs to video sample i - lag, see 01_coverage/run.py).

Usage: strides.py NAME[:FOLDER[:MODE]] ...   MODE: anatomy (mounted signals, default) or own (own orientation)
       worn, body and rout need no folder.
Output: 12_followup/private/strides/<NAME>.csv.gz
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / '10_extractor'))
import followup  # noqa: E402
import reconstruct_virtual_imus as m  # noqa: E402
import sync  # noqa: E402
import vimu  # noqa: E402

OUT = HERE / 'private/strides'
KEEP = ('stride_time', 'step_time')


def trial_for(name, folder, mode, real, body, rout, cid):
    if folder is None:
        return {'worn': real, 'body': body, 'rout': rout}[name]
    path = Path(folder) / f'{cid}.npz'
    if not path.exists():
        return None
    with np.load(path) as f:
        acc, gyr, quat = [f[k].astype(float) for k in ('acc', 'gyr', 'quat')]
    if mode == 'own':
        from motion import kinematics_values
        from scipy.spatial.transform import Rotation
        dt = np.diff(body['video_t'])
        changes = {sid: kinematics_values(Rotation.from_quat(quat[i][:, [1, 2, 3, 0]]), acc[i], dt) | dict(Gyroscope=gyr[i])
                   for i, sid in enumerate(vimu.SITES)}
    else:
        from anatomy import anatomical
        changes = anatomical(body, cid, 'round2', acc, gyr, quat)   # 'round2': no equality assertions on the gyroscope
    return m.p.replace(body, changes)


def one(job):
    row, specs = job
    cid = row['clip_id']
    real, body, rout = followup.unpack(row)
    fs = float(real['fs'])
    video_t = np.asarray(body['video_t'], float)
    lag = sync.lag_samples(cid, fs) / fs
    rows = []
    for name, folder, mode in specs:
        trial = trial_for(name, folder, mode, real, body, rout, cid)
        if trial is None:
            continue
        try:
            with TemporaryDirectory() as tmp:
                _, details = m.p.extract_features(trial, Path(tmp))
            events = [e for e in details['temporal'] if e['feature'] in KEEP]
            status = 'ok'
        except Exception as error:
            events, status = [], f'{type(error).__name__}: {error}'[:120]
        shift = lag if name == 'worn' else 0.0
        t = np.asarray(trial['t'], float)
        base = dict(source=name, clip_id=cid, subject=row['subject'], status=status,
                    clip_start=video_t[0], clip_end=video_t[-1], lag_s=lag)
        if not events:
            rows.append(base | dict(feature='none'))
        for e in events:
            rows.append(base | dict(feature=e['feature'], side=e['side'], value=e['value'],
                                    start=float(np.interp(e['start_s'], t, video_t)) - shift,
                                    end=float(np.interp(e['end_s'], t, video_t)) - shift))
    return rows


if __name__ == '__main__':
    specs = []
    for arg in sys.argv[1:]:
        name, _, rest = arg.partition(':')
        folder, _, mode = rest.partition(':')
        specs.append((name, folder or None, mode or 'anatomy'))
    OUT.mkdir(parents=True, exist_ok=True)
    walk = vimu.catalog().query("task=='walk'").clip_id
    rows = followup.catalog()
    jobs = [(r, specs) for r in rows[rows.clip_id.isin(walk)].to_dict('records')]
    assert len(jobs) == len(walk)
    with ProcessPoolExecutor(10) as pool:
        data = [x for part in pool.map(one, jobs, chunksize=4) for x in part]
    table = pd.DataFrame(data)
    for name, part in table.groupby('source'):
        part.to_csv(OUT / f'{name}.csv.gz', index=False)
        ok = part[part.feature.eq('stride_time')]
        print(name, 'clips', part.clip_id.nunique(), 'with strides', ok.clip_id.nunique(), 'strides', len(ok),
              'failed', part[~part.status.eq('ok')].clip_id.nunique(), flush=True)
