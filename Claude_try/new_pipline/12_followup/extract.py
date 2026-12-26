"""Clip features of a signal set with the study extractor, for the clips the set has a file for.

Usage: extract.py NAME=FOLDER[:MODE] ...
MODE anatomy (default): mounted signals, the constant mount is undone as in 10_extractor/anatomy.py and the
     body model's orientation is kept. MODE own: the set's own orientation is used (body-model replacements).
Output: private/features/NAME.csv.gz, same columns as 10_extractor/private/<method>.csv.gz.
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
import vimu  # noqa: E402
from feature_status import MAIN  # noqa: E402

SELECT = {s for g in MAIN.values() for s, _ in g}


def one(job):
    row, name, folder, mode = job
    cid = row['clip_id']
    with np.load(Path(folder) / f'{cid}.npz') as f:
        acc, gyr, quat = [f[k].astype(float) for k in ('acc', 'gyr', 'quat')]
    real, body, rout = followup.unpack(row)
    dt = np.diff(body['video_t'])
    assert acc.shape == gyr.shape == (15, len(dt) + 1, 3)
    if mode == 'own':
        from motion import kinematics_values
        from scipy.spatial.transform import Rotation
        changes = {sid: kinematics_values(Rotation.from_quat(quat[i][:, [1, 2, 3, 0]]), acc[i], dt) | dict(Gyroscope=gyr[i])
                   for i, sid in enumerate(vimu.SITES)}
    else:
        from anatomy import anatomical
        changes = anatomical(body, cid, name, acc, gyr, quat)
    trial = m.p.replace(body, changes)
    try:
        with TemporaryDirectory() as tmp:
            rows, _ = m.movement_features(trial, dict(row), Path(tmp))
    except Exception as error:
        return pd.DataFrame([dict(clip_id=cid, status=f'{type(error).__name__}: {error}'[:160])])
    t = pd.DataFrame(rows).reindex(columns=[*m.p.FEATURE_KEYS, 'value'])
    t[m.p.FEATURE_KEYS] = t[m.p.FEATURE_KEYS].fillna('').astype(str)
    t = m.normalize_feature_ids(t)
    t['value'] = pd.to_numeric(t.value, errors='coerce')
    t = t[t.feature.isin(SELECT)].groupby(m.p.FEATURE_KEYS, as_index=False).value.mean()
    return t.assign(method=name, clip_id=cid, subject=row['subject'], task=row['task'], condition=row['condition'])


if __name__ == '__main__':
    rows = followup.catalog()
    (HERE / 'private/features').mkdir(parents=True, exist_ok=True)
    for arg in sys.argv[1:]:
        name, rest = arg.split('=')
        folder, _, mode = rest.partition(':')
        have = {p.stem for p in Path(folder).glob('*.npz')}
        jobs = [(r, name, folder, mode or 'anatomy') for r in rows[rows.clip_id.isin(have)].to_dict('records')]
        with ProcessPoolExecutor(10) as pool:
            parts = list(pool.map(one, jobs, chunksize=2))
        table = pd.concat(parts, ignore_index=True)
        if 'status' in table:
            bad = table[table.status.notna()]
            print(name, 'failed clips', len(bad), bad.status.value_counts().head(3).to_dict())
            table = table[table.status.isna()].drop(columns='status')
        table.to_csv(HERE / f'private/features/{name}.csv.gz', index=False)
        print(name, 'clips', table.clip_id.nunique(), 'of', len(jobs), 'rows', len(table), flush=True)
