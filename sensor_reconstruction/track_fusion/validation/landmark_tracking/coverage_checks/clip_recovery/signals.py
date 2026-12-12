"""Paired native-clock trials for archived and additional GVHMR motion."""

import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from inputs import CACHE, COHORTS, MODEL, RUNS, clock_map
from height_gait import virtual_imu
from sensor_reconstruction.compare_pilot import crop_video


def archive_clips(row):
    root = COHORTS[row.cohort]
    import pandas as pd

    catalog = pd.read_csv(root / 'dataset_catalog.csv')
    matched = catalog.query('subject == @row.subject and task == @row.task and condition == @row.condition')
    if len(matched):
        return [(Path(r.clip) / 'simulation/motion.npz', 0.0, r.camera, r.camera_clock_uncertainty_s) for r in matched.itertuples()]
    folder = RUNS / 'main_20261027'
    selected = folder / f'{row.subject}_{row.task}_{row.condition}_selection.json'
    records = []
    if selected.exists():
        for rec in json.loads(selected.read_text()):
            cam = rec['camera']
            mapping = clock_map(row, cam)
            if mapping is None:
                continue
            parts = [row.subject, cam, row.task]
            if row.task == 'sway':
                parts.append(row.condition)
            name = '_'.join([*parts, f"{rec['start_s']:g}", f"{rec['end_s']:g}"])
            p = folder / name / 'simulation/motion.npz'
            if p.exists():
                records.append((p, mapping[0], cam, mapping[1]))
    return records


def extra_clips(row, tag=''):
    name = CACHE / f'{row.subject}_{row.task}{tag}_selection.json'
    records = []
    for x in json.loads(name.read_text()) if name.exists() else []:
        p = CACHE / 'motions' / f"{row.subject}_{row.task}_{x['camera']}_{x['start']:.3f}.npz"
        if not p.exists():
            raise FileNotFoundError(p)
        records.append((p, 0.0, x['camera'], x['uncertainty']))
    return records


def motion_arrays(path, offset):
    with np.load(path) as data:
        motion = dict(data)
    motion['times'] = motion['times'] + offset
    return motion


def blocks(trial, motion):
    t = trial['video_t']
    indices = np.flatnonzero((t >= motion['times'][0]) & (t <= motion['times'][-1]) & trial['valid'])
    if not len(indices):
        return []
    dt = np.median(np.diff(t))
    gaps = (np.abs(np.diff(t[indices]) - dt) > 1e-7) | (np.diff(trial['time_us'][indices]) * 1e-6 > 1.5 * dt) | (np.diff(indices) != 1)
    return [t[g] for g in np.split(indices, np.flatnonzero(gaps) + 1) if len(g) * dt > 1.1]


def virtual_trial(real, motion, times, scale=1.0):
    movement = motion | dict(rest=motion['rest'] * scale, translation=motion['translation'] * scale)
    fs = 1 / np.median(np.diff(times))
    _, synthetic, _, _ = virtual_imu.simulate(movement, rate=fs, cutoff=6, target_times=times)
    trial = crop_video(real, times[0], times[-1])
    np.testing.assert_allclose(trial['video_t'], times, atol=1e-7, rtol=0)
    sensors = {}
    for sid, v in synthetic.items():
        rot = Rotation.from_quat(v['orientation'][:, [1, 2, 3, 0]])
        yaw, pitch, roll = rot.as_euler('ZYX', degrees=True).T
        yaw = np.degrees(np.unwrap(np.radians(yaw)))
        inclination = np.degrees(np.arccos(np.clip(rot.as_matrix()[:, 2, 2], -1, 1)))
        values = dict(Angles=np.column_stack([pitch, -roll, yaw - yaw[0], inclination]), Accelerometer=v['acceleration'], Gyroscope=v['gyroscope'], Orientation=v['orientation'])
        attrs = dict(position=virtual_imu.SENSORS[sid][0], frame_ok=True, standing_ref_file='SMPL-X', quiet_pitch_vs_standing_deg=0.0, quiet_roll_vs_standing_deg=0.0)
        sensors[sid] = dict(values=values, attrs=attrs, valid=np.ones(len(times), bool), acceleration_unfiltered=True)
    trial['sensors'] = sensors
    return crop_video(trial, times[0] + 0.25, times[-1] - 0.25)


def body_scale(row, motions):
    import pandas as pd

    heights = pd.read_csv(COHORTS[row.cohort] / 'body_scale_by_participant.csv').set_index('subject')
    h = heights.reindex([row.subject]).iloc[0]
    height = h.recorded_height_m
    source = 'body_scale_by_participant.csv'
    if not np.isfinite(height):
        file = Path(row.video).parents[1] / 'subject_info.json'
        info = json.loads(file.read_text())
        assert info['subject_code'] == row.subject
        height = float(info['height_cm']) / 100
        source = str(file)
    median = h.canonical_mesh_height_median_m
    if not np.isfinite(median):
        with np.load(MODEL) as model:
            base = model['v_template'][:, 1]
            shapes = model['shapedirs'][:, 1, :10]
        median = np.median([np.ptp(base + shapes @ m['betas']) for m in motions])
    assert 0.8 < height / median < 1.2
    return float(height / median), source
