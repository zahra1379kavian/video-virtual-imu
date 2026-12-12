"""Check independently reconstructed chair endpoints, including the available pre-trim recording."""

import json

import h5py
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

from chair import endpoints, posture_crossings, transitions
from inputs import CACHE, OUT, inventory
from height_gait import load_trial, virtual_imu
from signals import motion_arrays
from preprocessing.imu.preprocess_imu import body_angles
from preprocessing.imu.movement_phase.algorithms import lowpass, thigh_inclination


def raw_reference(row):
    trial = load_trial(row.aligned)
    raw = trial['clean_path'].parents[1] / 'rawData' / trial['clean_path'].name
    sensors = {}
    with h5py.File(raw) as h:
        time = h['Sensors/6360/Time'][:].reshape(-1).astype('int64')
        t = (time - time[0]) * 1e-6
        ind = np.searchsorted(time, trial['time_us'])
        np.testing.assert_array_equal(time[ind], trial['time_us'])
        for sid in ['6306', '6307']:
            s = trial['sensors'].get(sid)
            if s is None or not s['attrs'].get('standing_ref_file'):
                continue
            a = s['attrs']
            np.testing.assert_array_equal(h[f'Sensors/{sid}/Time'][:].ravel(), time)
            quiet = slice(np.searchsorted(t, a['quiet_start_s']), np.searchsorted(t, a['quiet_end_s'], 'right'))
            _, q = body_angles(h[f'Processed/{sid}/Orientation'][:], a['R_body_from_sensor'], quiet)
            np.testing.assert_allclose(q[ind], s['values']['Orientation'], rtol=1e-5, atol=2e-3)
            sensors[sid] = s | dict(values={'Orientation': q})
    if not sensors or np.max(np.diff(t)) > 1.5 / trial['fs']:
        return None
    # Absolute mapping is used only after the native-overlap rate and timestamps are verified.
    vt = trial['video_t'][0] + (time - trial['time_us'][0]) * 1e-6 * float(trial['attrs'].get('imu_rate', 1))
    np.testing.assert_allclose(vt[ind], trial['video_t'], atol=0.002, rtol=0)
    ang = thigh_inclination(trial | dict(sensors=sensors))
    return pd.DataFrame(dict(t=vt[::4], real=ang[::4], block=0))


def synthetic(row):
    motion = motion_arrays(row['path'], 0.0)
    times, sensors, _, _ = virtual_imu.simulate(motion, rate=128, cutoff=6)
    angles = [np.degrees(np.arccos(np.clip(Rotation.from_quat(sensors[s]['orientation'][:, [1, 2, 3, 0]]).as_matrix()[:, 2, 2], -1, 1))) for s in ['6306', '6307']]
    valid = (times >= times[0] + 0.15) & (times <= times[-1] - 0.15)
    quality = np.interp(times, motion['times'], motion['observed'].astype(float)) > 0.5
    # Split at long low-confidence bouts. Brief missed joints have surrounding model observations.
    bad = np.flatnonzero(~quality)
    if len(bad):
        for g in np.split(bad, np.flatnonzero(np.diff(bad) > 1) + 1):
            if len(g) > 128 * 0.35:
                valid[g] = False
    t = times[::4]
    angle = lowpass(np.mean(angles, axis=0), 128, 2.5)[::4]
    idx = np.flatnonzero(valid[::4])
    if not len(idx):
        return []
    return [pd.DataFrame(dict(t=t[g], current=angle[g])) for g in np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1) if len(g) >= 30]


def measures(data, k, row):
    angles = data[k].to_numpy()
    events = [e for _, b in data.groupby('block') for e in transitions(b, k)]
    values = endpoints(events, row.task, row.video_start_s, row.video_end_s, angles)
    if any(not np.isfinite(v[0]) for v in values.values()):
        low, high = np.percentile(angles, [8, 92])
        crossed = [e for _, b in data.groupby('block') for e in posture_crossings(b, k, low, high)]
        retry = endpoints(crossed + events if row.task == 'tug' else crossed, row.task, row.video_start_s, row.video_end_s, angles)
        if row.task == 'sit_to_stand' and np.isfinite(retry['five_rise_duration'][0]):
            return retry
        values.update({f: v for f, v in retry.items() if not np.isfinite(values[f][0])})
    return values


def run():
    original = pd.read_csv(OUT / 'chair.csv')
    rows = []
    for row in inventory().query("task in ['sit_to_stand','tug']").itertuples():
        rec = original[original.subject.eq(row.subject) & original.task.eq(row.task)].set_index('feature')
        manifest = CACHE / f'{row.subject}_{row.task}_roi.json'
        if not len(rec) or not manifest.exists():
            continue
        native = pd.read_csv(CACHE / f'{row.subject}_{row.task}_native_thigh.csv.gz')
        real = measures(native, 'real', row)
        ref_rule = {f: 'native_full_trial' for f in real}
        if any(not np.isfinite(v[0]) for v in real.values()):
            raw = raw_reference(row)
            if raw is not None:
                recovered = measures(raw, 'real', row)
                for f, v in recovered.items():
                    if not np.isfinite(real[f][0]) and np.isfinite(v[0]):
                        real[f] = v
                        ref_rule[f] = 'raw_thigh_calibration_verified'
        meta = pd.DataFrame(json.loads(manifest.read_text()))
        if meta.empty:
            continue
        for cam, windows in meta.groupby('camera', sort=False):
            parts = []
            for item in windows.to_dict('records'):
                for chunk in synthetic(item):
                    parts.append(chunk.assign(block=len(parts)))
            if not parts:
                continue
            d = pd.concat(parts)
            est = measures(d, 'current', row)
            for f, v in est.items():
                a, lo, hi = real[f]
                rows.append(dict(subject=row.subject, cohort=row.cohort, task=row.task, condition=row.condition, feature=f, real=a, current=v[0], height=v[0], height_standing=v[0], real_start=lo, real_end=hi, virtual_start=v[1], virtual_end=v[2], camera=cam, rule='chair_crop_vitpose_gvhmr', reference_rule=ref_rule[f]))
    pd.DataFrame(rows).to_csv(OUT / 'chair_crop.csv', index=False)


if __name__ == '__main__':
    run()
