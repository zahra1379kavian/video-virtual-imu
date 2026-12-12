"""Run the standing waveform comparison with clip-level parallelism and participant-held-out gains."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

from shin_tracks import HERE, OUT, SHINS, TRACKERS, step1, torso_folder
from standing import average_views, filtered_track, ground_axes, pendulum, view_motion

CAMS = ['ch1', 'ch2', 'ch3', 'average']
MOTIONS = ['pelvis', 'lean', 'both', 'pelvis_trunk_shin']
CONVERSIONS = ['pendulum', 'scaled', 'rescale', 'rescale_tilt']
KEYS = ['tracker', 'camera', 'motion', 'upper_hz']
FEATURES = ['ap', 'ml', 'horizontal', 'power']
HEIGHT = .9


def targets(trial, acceleration, gyro):
    lumbar = dict(trial['sensors']['6360'], values=dict(Accelerometer=acceleration, Gyroscope=gyro))
    rows = step1.sway_rows(trial | dict(sensors={'6360': lumbar}))
    return rows[rows.feature.isin(step1.TARGETS)].groupby('feature').value.mean().reindex(step1.TARGETS).to_numpy(float)


def clip_trials(rows):
    folder = Path(rows.frozen_clip.dropna().unique().item())
    clip = json.loads((folder / 'clip.json').read_text())
    start = rows.paired_start_s.dropna().unique().item() + .30
    stop = rows.paired_end_s.dropna().unique().item() - .30
    real = step1.crop_video(step1.load_trial(clip['aligned']), start, stop)
    base = step1.crop_video(step1.load_trial(folder / 'simulation/simulated_imu.h5'), start, stop)
    np.testing.assert_allclose(real['video_t'], base['video_t'], rtol=0, atol=1e-7)
    valid = base['valid'] & base['sensors']['6360']['valid'] & real['valid'] & real['sensors']['6360']['valid']
    for trial in [real, base]:
        trial['sensors'] = {'6360': trial['sensors']['6360']}
        trial['valid'] = valid
        if (trial['subject'], trial['condition']) != (rows.subject.iloc[0], rows.condition.iloc[0]):
            raise ValueError('Participant or condition mismatch in paired files')
    return real, base


def gravity(q):
    good = np.isfinite(q).all(1) & (np.linalg.norm(q, axis=1) > 0)
    out = np.full((len(q), 3), np.nan)
    out[good] = Rotation.from_quat(q[good][:, [1, 2, 3, 0]]).inv().apply([0., 0., 9.80665])
    return out


def multiregion(tracks, shin, side, upper_hz):
    times, xy, usable = tracks['times'], tracks['xy'], tracks['usable']
    ankle, knee = (15, 13) if side == 'left' else (16, 14)
    joints = [5, 6, 11, 12, ankle, knee]
    valid = usable[:, joints].all(1) & np.isfinite(xy[:, joints]).all((1, 2))
    if not valid.any():
        raise ValueError('Missing shoulder, hip or shin height')
    y = np.median(xy[valid, :, 1][:, joints], axis=0)
    heights = np.array([y[4] - y[2:4].mean(), y[4] - y[:2].mean(), (y[4] - y[5]) * .5])
    if not heights[1] > heights[0] > heights[2] > 0:
        raise ValueError('Inconsistent landmark heights')
    heights = HEIGHT * heights / heights[0]
    axes = ground_axes(xy, usable)
    grid = np.linspace(times[0], times[-1], round((times[-1] - times[0]) / np.median(np.diff(times))) + 1)
    displacement = tracks['displacement_px']
    observations = [filtered_track(times, x, grid, upper_hz) for x in (displacement[:, 1], displacement[:, 0], shin)]
    # Fixed-ankle rigid sway: estimate slope from the three observed screen displacements.
    projected_slope = sum(h * d for h, d in zip(heights, observations)) / (heights @ heights)
    slope = np.linalg.solve(axes, projected_slope.T).T
    pelvis = HEIGHT * slope
    dt = grid[1] - grid[0]
    second = np.gradient(np.gradient(pelvis, dt, axis=0, edge_order=2), dt, axis=0, edge_order=2)
    return grid, np.column_stack([pelvis, slope, second])


def track_options(row, tracker, motions, audit):
    output = {}
    reason = row.status
    if reason == 'ready':
        folder = torso_folder(tracker, row.view_id)
        receipt = json.loads((folder / 'summary.json').read_text())
        reason = receipt['status']
        identity = receipt['identity']
        if identity['video_sha256'] != row.video_sha256 or identity['pose_sha256'] != row.pose_sha256 or receipt['tracker'] != tracker or receipt['view_id'] != row.view_id:
            raise ValueError('Cached track identity mismatch for ' + row.view_id)
        np.testing.assert_allclose([identity['camera_start_s'], identity['camera_end_s']], [row.camera_start_s, row.camera_end_s], atol=1e-6, rtol=0)
    if reason == 'completed':
        with np.load(folder / 'tracks.npz') as raw:
            tracks = {k: raw[k] for k in ['times', 'xy', 'usable', 'displacement_px']}
            np.testing.assert_allclose(tracks['times'], raw['camera_times'] + row.camera_offset_s, atol=1e-6, rtol=0)
        if 'pelvis_trunk_shin' in motions:
            meta = json.loads((SHINS / (row.view_id + '.json')).read_text())
            if meta['status'] == 'prepared':
                with np.load(SHINS / (row.view_id + '.npz')) as data:
                    np.testing.assert_allclose(data['times'], tracks['times'], atol=1e-6, rtol=0)
                    if tracker != 'cotracker':
                        shin = data[tracker]
                if tracker == 'cotracker':
                    with np.load(SHINS / (row.view_id + '_co.npz')) as data:
                        shin = data[tracker]
    for motion in motions:
        status = reason
        for upper in [1., 3.5]:
            if reason == 'completed':
                try:
                    if motion == 'pelvis_trunk_shin':
                        if meta['status'] != 'prepared':
                            raise ValueError(meta['status'])
                        output[motion, upper] = multiregion(tracks, shin, meta['side'], upper)
                    else:
                        grid, values, _ = view_motion(tracks, receipt, motion, upper, HEIGHT)
                        output[motion, upper] = grid, values
                    status = 'used'
                except ValueError as error:
                    status = str(error)
            audit.append(dict(view_id=row.view_id, tracker=tracker, motion=motion, upper_hz=upper, status=status))
    return output


def get_inputs(rows, scratch, part):
    subject, condition = rows[['subject', 'condition']].iloc[0]
    name = subject + '_' + condition
    real, base = clip_trials(rows)
    actual = real['sensors']['6360']['values']
    original = base['sensors']['6360']['values']
    tilt = gravity(original['Orientation'])
    raw = dict(real=targets(real, actual['Accelerometer'], actual['Gyroscope']), current=targets(base, original['Accelerometer'], original['Gyroscope']), tilt=targets(base, tilt, original['Gyroscope']))
    raw['real_tilt'] = targets(real, gravity(actual['Orientation']), actual['Gyroscope'])
    reference = dict(subject=subject, condition=condition, samples=len(real['t']), start_s=real['video_t'][0], end_s=real['video_t'][-1])
    for source, values in raw.items():
        reference.update({source + '_' + f: v for f, v in zip(FEATURES, values)})
    motions = MOTIONS[:3] if part == 'original' else MOTIONS[3:]
    entries, audit, store = [], [], {}
    for tracker in TRACKERS:
        views = {row.camera: track_options(row, tracker, motions, audit) for row in rows.itertuples()}
        for camera, motion, upper in product(CAMS, motions, [1., 3.5]):
            row = dict(subject=subject, condition=condition, tracker=tracker, camera=camera, motion=motion, upper_hz=upper)
            keys = [k for k in views if (k == camera or camera == 'average') and (motion, upper) in views[k]]
            entries.append(row)
            row.update(used=','.join(keys), movement_rms_mm=np.nan, pendulum_horizontal=np.nan)
            if not keys:
                continue
            chosen = [views[k][motion, upper] for k in keys]
            keep, movement = average_views(chosen, base['video_t'])
            if not keep.all():
                raise ValueError('Track does not cover fixed comparison interval for ' + name)
            signals = pendulum(base['video_t'], movement)
            acc, gyro = signals['Accelerometer'], signals['Gyroscope']
            key = 's' + str(len(entries) - 1)
            store[key] = np.column_stack([acc, gyro])
            pred = targets(base, acc, gyro)
            equivalent = movement[:, :2]
            if motion == 'both':
                equivalent = .5 * (equivalent + HEIGHT * movement[:, 2:4])
            valid = equivalent[base['valid']]
            row.update({f'pendulum_{f}': v for f, v in zip(FEATURES, pred)})
            row.update(array=key, movement_rms_mm=1000 * np.sqrt(((valid - valid.mean(0)) ** 2).sum(1).mean()))
    np.savez(scratch / f'{part}_{name}.npz', **store)
    return entries, audit, reference


def gains(frame, refs):
    table = frame.merge(refs, on=['subject', 'condition'], validate='many_to_one')
    all_fits = []
    for conversion, source in [('scaled', 'pendulum'), ('rescale', 'current'), ('rescale_tilt', 'tilt'), ('rescale_tilt_matched', 'tilt')]:
        data = table.assign(virtual_rms=table[source + '_horizontal'], real_rms=table.real_tilt_horizontal if conversion == 'rescale_tilt_matched' else table.real_horizontal, conversion=conversion)
        for _, group in data.groupby(KEYS + ['condition'], sort=False):
            cols = ['virtual_rms'] if conversion == 'scaled' else ['virtual_rms', 'movement_rms_mm']
            pairs = group[group.used.ne('')].dropna(subset=cols + ['real_rms'])
            for test in group.itertuples():
                row = {k: getattr(test, k) for k in KEYS + ['subject', 'condition', 'conversion']}
                if test.used:
                    train = pairs[pairs.subject != test.subject]
                    try:
                        weights, gain = step1.fit_gain(train, test, cols)
                        row.update(gain=gain, training_subjects=','.join(train.subject), weights=json.dumps(dict(zip(cols, weights))))
                    except ValueError as error:
                        row['fit_error'] = str(error)
                all_fits.append(row)
    return pd.DataFrame(all_fits)


def score_clip(job, scratch, part):
    rows, frame = job
    subject, condition = frame[['subject', 'condition']].iloc[0]
    _, base = clip_trials(rows)
    original = base['sensors']['6360']['values']
    tilt = gravity(original['Orientation'])
    valid = base['valid']
    estimates = []
    with np.load(scratch / f'{part}_{subject}_{condition}.npz') as data:
        for item in frame.itertuples():
            row = {k: getattr(item, k) for k in ['subject', 'condition', *KEYS, 'conversion', 'used']}
            vals = np.full(4, np.nan)
            if item.used and item.conversion == 'pendulum':
                vals = [getattr(item, 'pendulum_' + f) for f in FEATURES]
            elif item.used and np.isfinite(item.gain):
                if item.conversion == 'scaled':
                    phys = data[item.array]
                    acc, gyro = phys[:, :3].copy(), phys[:, 3:]
                else:
                    acc = (tilt if item.conversion.startswith('rescale_tilt') else original['Accelerometer']).copy()
                    gyro = original['Gyroscope']
                centre = acc[valid, :2].mean(0)
                acc[:, :2] = centre + item.gain * (acc[:, :2] - centre)
                vals = targets(base, acc, gyro)
            estimates.append(row | dict(zip(FEATURES, vals)))
    return estimates


def run(args):
    part, scratch = args.part, args.scratch
    scratch.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_csv(step1.MANIFEST)
    groups = dict(tuple(manifest.groupby(['subject', 'condition'])))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        batches = pool.map(partial(get_inputs, scratch=scratch, part=part), groups.values())
        inputs, audit, refs = [], [], []
        for i, (entries, log, ref) in enumerate(batches, 1):
            inputs.extend(entries)
            audit.extend(log)
            refs.append(ref)
            if i % 20 == 0:
                print(f'{part}: prepared {i}/{len(groups)} paired clips', flush=True)
        frame, refs = pd.DataFrame(inputs), pd.DataFrame(refs)
        frame.to_csv(OUT / f'inputs_{part}.csv.gz', index=False)
        pd.DataFrame(audit).to_csv(OUT / f'views_{part}.csv.gz', index=False)
        refs.to_csv(OUT / f'references_{part}.csv', index=False)
        fits = gains(frame, refs)
        fits.to_csv(OUT / f'fits_{part}.csv.gz', index=False)
        nofit = frame[KEYS + ['condition', 'subject']].assign(conversion='pendulum')
        jobs = pd.concat([fits, nofit], ignore_index=True).merge(frame, on=KEYS + ['condition', 'subject'], validate='many_to_one')
        groups2 = [(groups[k], g) for k, g in jobs.groupby(['subject', 'condition'])]
        estimates = []
        for i, block in enumerate(pool.map(partial(score_clip, scratch=scratch, part=part), groups2), 1):
            estimates.extend(block)
            if i % 20 == 0:
                print(f'{part}: scored {i}/{len(groups)} paired clips', flush=True)
    pd.DataFrame(estimates).to_csv(OUT / f'predictions_{part}.csv.gz', index=False)
    print(f'{part}: {len(estimates)} participant-setting rows', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('part', choices=['original', 'three_region'])
    parser.add_argument('--scratch', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=8)
    run(parser.parse_args())
