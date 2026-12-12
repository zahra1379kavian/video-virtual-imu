"""Reconstruct standing sensors from independently tracked body patches."""

from pathlib import Path

import h5py
import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.spatial.transform import Rotation

from motion import FEET, kinematics_values, standing_inputs, standing_values
from shared.background import view_data
from shared.evaluation import BANDS, band, longest, rms
from shared.inputs import PARTS
from standing_translation.run import WINNERS

LUMBAR = '6360'
CHEST = '7490'
SITES = {CHEST: 'sternum', '7507': 'forehead', '6306': 'left thigh', '6307': 'right thigh', '7450': 'left shank', '7464': 'right shank'}


def camera_inputs(row, views, source, times):
    with np.load(Path(row['clip']) / 'simulation/kinematics.npz') as archive:
        kinematics = {key: archive[key] for key in ['times', 'joints', *[f'{sid}_position' for sid in PARTS]]}
    tracked = view_data(row, views, source)
    patches, trackers, levers, _ = standing_inputs(row, tracked, times, kinematics)
    return patches, trackers, levers, kinematics


def archived_lumbar(row, base, real):
    path = WINNERS / f"{row['subject']}_{row['condition']}.npz"
    values = base['sensors'][LUMBAR]['values']
    with np.load(path) as archive:
        times = archive['video_t']
        first = np.searchsorted(base['video_t'], times[0] - 1e-7)
        section = slice(first, first + len(times))
        np.testing.assert_allclose(base['video_t'][section], times, atol=1e-7, rtol=0, err_msg=str(path))
        np.testing.assert_allclose(real['t'][section], archive['t'], atol=1e-7, rtol=0, err_msg=str(path))
        valid = real['valid'][section] & base['valid'][section] & real['sensors'][LUMBAR]['valid'][section] & base['sensors'][LUMBAR]['valid'][section]
        np.testing.assert_array_equal(valid, archive['valid'], err_msg=str(path))
        np.testing.assert_allclose(np.column_stack([values['Accelerometer'][section], values['Gyroscope'][section]]), archive['current'], atol=1e-9, rtol=0, err_msg=str(path))
        acc, gyro = archive['standing'][:, :3], archive['standing'][:, 3:]
    selected = {'Accelerometer': acc, 'Gyroscope': gyro}
    if row['condition'] == 'eyes_closed':
        angle = cumulative_trapezoid(gyro, times, axis=0, initial=0.)
        mean = Rotation.from_quat(values['Orientation'][section][:, [1, 2, 3, 0]]).mean()
        rotation = mean * Rotation.from_rotvec(angle - angle.mean(0))
        angles = kinematics_values(rotation, acc, np.diff(times))
        selected.update(Orientation=angles['Orientation'], Angles=angles['Angles'])
    whole_valid = np.zeros(len(base['t']), dtype=bool)
    whole_valid[section] = valid
    return section, selected, whole_valid


def calibration(real, base, patches, levers):
    fs = base['fs']
    dt = np.diff(base['video_t'])
    ratios = {}
    for sid, displacement in patches.items():
        if sid in FEET.values() or displacement is None or sid not in real['sensors']:
            continue
        recorded = real['sensors'][sid]
        original = base['sensors'][sid]
        actual = recorded['values']['Accelerometer']
        valid = real['valid'] & recorded['valid'] & base['valid'] & original['valid'] & np.isfinite(actual).all(1)
        sl = longest(valid)
        if sl.stop - sl.start < 2.5 * fs:
            continue
        prediction = standing_values(original['values'], displacement, levers[sid], dt, 1.)['Accelerometer']
        sizes = rms(band(actual[sl], fs, *BANDS['slow'])), rms(band(prediction[sl], fs, *BANDS['slow']))
        if sizes[1] > 1e-6:
            ratios[sid] = sizes[0] / sizes[1]
    return ratios


def write_imu(path, row, base, real, patches, levers, gains):
    import os
    import shutil

    from simulate_track_imu import variant

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.partial.h5')
    section, lumbar, valid = archived_lumbar(row, base, real)
    dt = np.diff(base['video_t'])
    changes = {}
    for sid, displacement in patches.items():
        foot = sid in FEET.values()
        if sid != LUMBAR and (foot or (displacement is not None and sid in gains)):
            changes[sid] = standing_values(base['sensors'][sid]['values'], displacement, levers[sid], dt, gains.get(sid, 1.), foot=foot)
    shutil.copyfile(row['simulated_imu'], temporary)
    with h5py.File(temporary, 'r+') as h:
        native = h['Native']
        clock = native['Time'][:]
        idx = np.searchsorted(clock, base['time_us'])
        np.testing.assert_array_equal(clock[idx], base['time_us'])
        if set(native['Sensors']) != set(PARTS):
            raise ValueError(f"Unexpected sensor groups in {row['simulated_imu']}")
        for sid, values in changes.items():
            for name, trace in values.items():
                native[f'Sensors/{sid}/{name}'][idx] = trace
        for name, trace in lumbar.items():
            native[f'Sensors/{LUMBAR}/{name}'][idx[section]] = trace
        lumbar_valid = np.zeros(len(clock), dtype=bool)
        lumbar_valid[idx] = valid
        native[f'Sensors/{LUMBAR}/valid'][:] = lumbar_valid
        h.attrs['stage_2_lumbar'] = 'archived_eye_specific_winner'
        h.attrs['stage_2_reconstructed_sensors'] = ','.join([LUMBAR, *changes])
    os.replace(temporary, path)
    lumbar_only = variant(base, {LUMBAR: {name: np.copy(base['sensors'][LUMBAR]['values'][name]) for name in lumbar}})
    sensor = lumbar_only['sensors'][LUMBAR]
    lumbar_only['sensors'][LUMBAR] = sensor | dict(valid=valid)
    for name, trace in lumbar.items():
        sensor['values'][name][section] = trace
    return changes, lumbar_only
