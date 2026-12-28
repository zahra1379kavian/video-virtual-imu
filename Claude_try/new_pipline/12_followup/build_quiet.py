"""Add the quiet-stance term (quiet.py) to existing signal sets. No worn data, no task label.

Usage: build_quiet.py NAME=BASE_FOLDER[:VARIANT] ...   append :nominal for a set stored in its own nominal frames with
its own body (the HTD-Refine sets). VARIANT: plain (Lucas-Kanade, 0.1-6 Hz), dn (with the multi-view
noise share), fuse (AllTracker below 0.5 Hz, Lucas-Kanade above), fuse_dn (both), 2hz (Lucas-Kanade, 0.1-2 Hz),
cont (quiet_cont.py: weight that grows with stillness in place of the hard gate, with the noise share).   writes private/sets/NAME/<clip_id>.npz for the clips where the gate
opens (elsewhere the set equals its base, so nothing is written) and private/quiet_<NAME>.csv with one row per clip.
Signals are stored like 05_simulation: accelerometer and gyroscope in the mounted sensor frame, quaternion wxyz.
The pendulum works in the body model's nominal frame, so the constant mount M is undone and reapplied.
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

with np.load(HERE.parent / '03b_uncertainty/recorder/all.npz') as _f:
    MOUNT = _f['mount'].astype(float)                                    # (15, 3, 3), fitted on the development people


def one(job):
    row, name, folder, variant, frame = job
    options = dict(plain={}, dn=dict(denoise=True), fuse=dict(fuse=True), fuse_dn=dict(fuse=True, denoise=True),
                   cont={}, **{'2hz': dict(band=(0.1, 2.0))})[variant]
    cid = row['clip_id']
    clip = vimu.load(cid)
    note = dict(clip_id=cid, subject=row['subject'], task=row['task'], set=name)
    path = Path(folder) / f'{cid}.npz'
    if not path.exists():
        note['gated'] = np.nan
        return note
    with np.load(path) as f:
        acc, gyr, quat = f['acc'].astype(float), f['gyr'], f['quat']
        if frame == 'nominal':
            # a set with its own body (HTD-Refine): the gate and the pendulum use that body, and there is no mount
            clip = clip | dict(body_pos=f['pos'], body_quat=quat)
    q, stretches = quiet_cont.weight(clip, quiet.body_height(row))[:2] if variant == 'cont' else quiet.gate(clip, quiet.body_height(row))
    note['gated'] = float(q.mean())
    if not stretches:
        return note
    mount = np.broadcast_to(np.eye(3), (15, 3, 3)) if frame == 'nominal' else MOUNT
    nominal = np.einsum('sti,sji->stj', acc, mount)                       # acc @ M.T
    out, q, extra = (quiet_cont.apply(clip, cid, quiet.body_height(row), nominal) if variant == 'cont' else
                     quiet.apply(clip, cid, quiet.body_height(row), nominal, **options))
    note.update(extra)
    if not np.isfinite(out).all():
        note['status'] = 'not finite'
        return note
    mounted = np.einsum('sti,sij->stj', out, mount)                        # out @ M
    note['changed_trunk'] = float(np.sqrt(np.mean((mounted[:3] - acc[:3]) ** 2)))
    note['changed_limbs'] = float(np.abs(mounted[3:] - acc[3:]).max())
    dest = HERE / 'private/sets' / name
    np.savez(dest / f'{cid}.npz', acc=mounted.astype('f'), gyr=gyr, quat=quat, gate=q.astype('f'))
    note['status'] = 'written'
    return note


if __name__ == '__main__':
    rows = vimu.catalog().to_dict('records')
    for arg in sys.argv[1:]:
        name, rest = arg.split('=')
        folder, _, variant = rest.partition(':')
        variant, _, frame = variant.partition(':')
        (HERE / 'private/sets' / name).mkdir(parents=True, exist_ok=True)
        with ProcessPoolExecutor(8) as pool:
            notes = pd.DataFrame(pool.map(one, [(r, name, folder, variant or 'plain', frame) for r in rows], chunksize=8))
        notes.to_csv(HERE / f'private/quiet_{name}.csv', index=False)
        print(name, notes.groupby('task').agg(clips=('gated', 'size'), written=('status', lambda x: int((x == 'written').sum())),
              views=('views', 'median'), replaced=('replaced', 'median'), noise_share=('noise_share', 'median'), trunk_rms=('changed_trunk', 'median'),
              limbs=('changed_limbs', 'max')).round(3).to_string(), flush=True)
