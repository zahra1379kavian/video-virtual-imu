"""Evaluate AllTracker as a tracker-only substitution in the archived winning settings."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from compare import all_metrics, metrics
from sweep import FEATURES, HEIGHT, OUT, clip_trials, gravity, step1, targets
from standing import average_views, pendulum


PAIR = ['subject', 'condition']
WINNER = OUT / 'best_predictions.csv'


def prepare(job, tracks_root, scratch):
    rows, winner = job
    args = SimpleNamespace(tracker='alltracker', camera=winner['camera'], motion=winner['motion'], upper_hz=winner['upper_hz'], sensor_height_m=HEIGHT, retrack=False, tracks_root=tracks_root)
    selected = rows if args.camera == 'average' else rows[rows.camera == args.camera]
    views, audit = step1.read_views(selected, args, scratch)
    used = [view['camera'] for view in audit if view['status'] == 'used']
    row = {key: winner[key] for key in PAIR + ['camera', 'motion', 'upper_hz', 'conversion']}
    row.update(tracker='alltracker', used=','.join(used), virtual_rms=np.nan, real_rms=winner['real_horizontal'], movement_rms_mm=np.nan)
    if views:
        real, base = clip_trials(rows)
        times, valid = base['video_t'], base['valid']
        np.testing.assert_allclose([len(times), times[0], times[-1]], [winner['samples'], winner['start_s'], winner['end_s']], atol=1e-7, rtol=0)
        recorded = real['sensors']['6360']['values']
        actual = targets(real, recorded['Accelerometer'], recorded['Gyroscope'])
        np.testing.assert_allclose(actual, [winner['real_' + name] for name in FEATURES], atol=1e-10, rtol=1e-8)
        keep, movement = average_views(views, times)
        if not keep.all():
            raise ValueError('AllTracker view coverage does not span the fixed Step 2 samples for ' + row['subject'])
        if row['conversion'] == 'scaled':
            signal = pendulum(times, movement)
            acc, gyro = signal['Accelerometer'], signal['Gyroscope']
        elif row['conversion'] == 'rescale_tilt':
            original = base['sensors']['6360']['values']
            acc, gyro = gravity(original['Orientation']), original['Gyroscope']
        else:
            raise ValueError('Unknown archived winning conversion ' + row['conversion'])
        equivalent = movement[valid, :2]
        if args.motion == 'both':
            equivalent = .5 * (equivalent + HEIGHT * movement[valid, 2:4])
        centered = equivalent - equivalent.mean(0)
        row['movement_rms_mm'] = 1000 * np.sqrt(np.mean(np.sum(centered ** 2, axis=1)))
        row['virtual_rms'] = targets(base, acc, gyro)[2]
        row['signal'] = str(scratch / (row['subject'] + '_' + row['condition'] + '.npz'))
        np.savez(row['signal'], acceleration=acc, gyroscope=gyro, timestamps=times, valid=valid)
    return row, audit


def score(job, signals):
    rows, row = job
    estimates = dict.fromkeys(FEATURES, np.nan)
    if np.isfinite(row['gain']):
        _, base = clip_trials(rows)
        with np.load(row['signal']) as original:
            acc, gyro = original['acceleration'], original['gyroscope']
            times, valid = original['timestamps'], original['valid']
        centre = acc[valid, :2].mean(0)
        acc[:, :2] = centre + row['gain'] * (acc[:, :2] - centre)
        estimates = dict(zip(FEATURES, targets(base, acc, gyro)))
        np.savez_compressed(signals / Path(row['signal']).name, timestamps=times, valid=valid, acceleration_m_s2=acc, gyroscope_rad_s=gyro)
    return row | estimates


def paired_scores(baseline, candidate):
    rows = []
    table = baseline.merge(candidate[PAIR + FEATURES], on=PAIR, suffixes=('', '_alltracker'), validate='one_to_one')
    for condition, clips in table.groupby('condition'):
        for feature in FEATURES:
            cols = ['real_' + feature, feature, feature + '_alltracker']
            paired = clips[cols].dropna()
            for method, column in [(clips.tracker.iloc[0], cols[1]), ('alltracker', cols[2])]:
                stats = metrics(paired[cols[0]], paired[column])
                rows.append(dict(condition=condition, feature=feature, tracker=method, n_paired=len(paired), **stats))
    return pd.DataFrame(rows)


def tracking_coverage(manifest, root):
    coverage = []
    for row in manifest.itertuples(index=False):
        item = dict(view_id=row.view_id, subject=row.subject, condition=row.condition, camera=row.camera, status=row.status)
        if row.status == 'ready':
            folder = root / 'alltracker' / row.view_id
            receipt = json.loads((folder / 'summary.json').read_text())
            identity = receipt['identity']
            if receipt['view_id'] != row.view_id or receipt['tracker'] != 'alltracker' or any(identity[key] != getattr(row, key) for key in ['video_sha256', 'pose_sha256']):
                raise ValueError('AllTracker receipt differs from the manifest for ' + row.view_id)
            keys = ['camera_start_s', 'camera_end_s', 'camera_offset_s']
            np.testing.assert_allclose([identity[key] for key in keys], [getattr(row, key) for key in keys], atol=1e-6, rtol=0)
            if receipt['status'] == 'completed':
                with np.load(folder / 'tracks.npz') as tracks:
                    np.testing.assert_allclose(tracks['times'], tracks['camera_times'] + row.camera_offset_s, atol=1e-6, rtol=0)
                    if tracks['displacement_px'].shape != (receipt['frames'], 2, 2):
                        raise ValueError('Incomplete AllTracker coordinates for ' + row.view_id)
            elif receipt['status'] != 'failed_qc':
                raise ValueError('Unfinished AllTracker view ' + row.view_id)
            keys = ['status', 'error', 'frames', 'query_frame', 'pelvis_tracked_fraction', 'shoulder_tracked_fraction', 'elapsed_s', 'gpu']
            item.update({key: receipt.get(key) for key in keys})
        coverage.append(item)
    return pd.DataFrame(coverage)


def run(args):
    output = args.output.resolve()
    signals = output / 'signals'
    signals.mkdir(parents=True, exist_ok=False)
    manifest = pd.read_csv(args.manifest)
    groups = dict(tuple(manifest.groupby(PAIR)))
    reference = pd.read_csv(WINNER).set_index(PAIR, drop=False).loc[list(groups)].reset_index(drop=True)
    coverage = tracking_coverage(manifest, args.tracks_root)
    coverage.to_csv(output / 'tracking_coverage.csv', index=False)
    scratch = output / 'scratch'
    scratch.mkdir()
    jobs = [(groups[row['subject'], row['condition']], row) for row in reference.to_dict('records')]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        prepared = pool.map(partial(prepare, tracks_root=args.tracks_root.resolve(), scratch=scratch), jobs)
        rows, audits = zip(*prepared)
        frame = pd.DataFrame(rows)
        frame['gain'] = np.nan
        columns = ['virtual_rms', 'movement_rms_mm']
        for row in frame.itertuples():
            if not row.used:
                continue
            predictors = columns[:1] if row.conversion == 'scaled' else columns
            train = frame[frame.condition.eq(row.condition) & frame.subject.ne(row.subject) & frame.used.ne('')].dropna(subset=predictors + ['real_rms'])
            try:
                weights, gain = step1.fit_gain(train, row, predictors)
            except ValueError as error:
                frame.loc[row.Index, 'fit_error'] = str(error)
                continue
            frame.loc[row.Index, 'gain'] = gain
            frame.loc[row.Index, 'training_subjects'] = ','.join(train.subject)
            frame.loc[row.Index, 'weights'] = json.dumps(dict(zip(predictors, weights)))
        jobs = [(groups[row['subject'], row['condition']], row) for row in frame.to_dict('records')]
        data = pd.DataFrame(pool.map(partial(score, signals=signals), jobs)).drop(columns='signal', errors='ignore')
    for path in scratch.glob('*.npz'):
        path.unlink()
    scratch.rmdir()
    pd.DataFrame([view for group in audits for view in group]).to_csv(output / 'views.csv', index=False)
    data = data.merge(reference[PAIR + [column for column in reference if column.startswith(('real_', 'current_', 'tilt_'))]], on=PAIR, validate='one_to_one')
    data.to_csv(output / 'predictions.csv', index=False)
    all_metrics(pd.concat([reference, data], ignore_index=True)).to_csv(output / 'agreement.csv', index=False)
    paired_scores(reference, data).to_csv(output / 'paired_agreement.csv', index=False)
    files = [Path(__file__), args.manifest, WINNER, Path(step1.__file__)]
    step1.write_json(output / 'run.json', dict(status='completed', clips=len(groups), devices='cpu', sha256={p.name: step1.sha256(p) for p in files}))
    print(coverage.groupby(['condition', 'status']).size().to_string(), flush=True)
    print(data.groupby('condition').horizontal.count().to_string(), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, default=step1.MANIFEST)
    parser.add_argument('--tracks-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=8)
    run(parser.parse_args())
