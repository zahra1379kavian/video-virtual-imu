"""Build standing virtual lumbar IMUs and run the frozen reconstruction sway extractor."""

import argparse
from functools import lru_cache, partial
import json
import sys
from pathlib import Path
from study_paths import STUDY_STORE

import h5py
import numpy as np
import pandas as pd
from scipy.optimize import nnls

from standing import average_views, pendulum, view_motion

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
ENHANCEMENT = PROJECT / 'Results/GVHMR_WIMUSim_enhancement'
TRACKS = ENHANCEMENT / 'runs/step1/tracks'
MANIFEST = ENHANCEMENT / 'analysis/step1/manifest.csv'
OUTPUT = HERE.parent / 'visualization/step1'
FROZEN = STUDY_STORE / 'outputs/main_clock_checked_20261027/frozen_project_v3'
sys.path.insert(0, str(FROZEN))
from sensor_reconstruction.compare_pilot import Features, analyze_imu_sway, analyze_sway, crop_video, extract, load_trial
from sensor_reconstruction.common import sha256, write_json

RMS = 'sway_acceleration_rms_horizontal'
TARGETS = ['sway_acceleration_rms_AP', 'sway_acceleration_rms_ML', RMS, 'sway_power_AP']
SENSOR = 'Native/Sensors/6360'


@lru_cache(maxsize=1)
def cotracker(upstream, device):
    import torch
    sys.path.insert(0, str(upstream.UPSTREAM))
    from cotracker.predictor import CoTrackerPredictor

    torch.manual_seed(0)
    model = CoTrackerPredictor(checkpoint=str(TRACKS.parent / 'scaled_offline.pth'), offline=True).to(device).eval()
    model.model.forward = partial(model.model.forward, fmaps_chunk_size=upstream.SETTINGS['cotracker_fmaps_chunk_size'])
    return model


def track_folder(row, args, out):
    root = getattr(args, 'tracks_root', None) or TRACKS
    cached = root / args.tracker / row.view_id
    if not args.retrack and (cached / 'summary.json').is_file():
        status = json.loads((cached / 'summary.json').read_text())['status']
        if status == 'failed_qc' or (status == 'completed' and (cached / 'tracks.npz').is_file()):
            return cached
    if args.tracker == 'alltracker':
        raise ValueError(f'Missing completed AllTracker receipt for {row.view_id}. Run run_alltracker.py first.')
    # Isolate new per-frame results from the archived enhancement study.
    import plan1.step1 as upstream

    if sha256(Path(row.source_video)) != row.video_sha256 or sha256(Path(row.pose)) != row.pose_sha256:
        raise ValueError(f'Source video or pose differs from the manifest for {row.view_id}')
    upstream.OUT = out / 'tracking'
    model = cotracker(upstream, args.device) if args.tracker == 'cotracker' else None
    upstream.process(row._asdict(), args.tracker, model, args.device if model is not None else 'cpu')
    return upstream.output_path(row._asdict(), args.tracker)


def read_views(rows, args, out):
    views, audit = [], []
    for row in rows.itertuples():
        item = dict(view_id=row.view_id, subject=row.subject, condition=row.condition, camera=row.camera, status=row.status)
        audit.append(item)
        if row.status != 'ready':
            continue
        folder = track_folder(row, args, out)
        item['tracks_folder'] = str(folder)
        receipt = json.loads((folder / 'summary.json').read_text())
        identity = receipt['identity']
        if receipt['view_id'] != row.view_id or receipt['tracker'] != args.tracker or identity['video_sha256'] != row.video_sha256 or identity['pose_sha256'] != row.pose_sha256:
            raise ValueError(f'Tracking receipt disagrees with manifest for {row.view_id}')
        if not np.allclose([identity['camera_start_s'], identity['camera_end_s']], [row.camera_start_s, row.camera_end_s], rtol=0, atol=1e-6):
            raise ValueError(f'Tracking interval disagrees with manifest for {row.view_id}')
        if 'camera_offset_s' in identity and not np.isclose(identity['camera_offset_s'], row.camera_offset_s, rtol=0, atol=1e-6):
            raise ValueError(f'Tracking offset disagrees with manifest for {row.view_id}')
        if receipt['status'] != 'completed':
            item.update(status=receipt['status'], reason=receipt.get('error'))
            continue
        with np.load(folder / 'tracks.npz') as tracks:
            if not np.allclose(tracks['times'], tracks['camera_times'] + row.camera_offset_s, rtol=0, atol=1e-6):
                raise ValueError(f'Tracking clock disagrees with manifest for {row.view_id}')
            try:
                grid, motion, axes = view_motion(tracks, receipt, args.motion, args.upper_hz, args.sensor_height_m)
            except ValueError as error:
                item.update(status='unusable_motion', reason=str(error))
                continue
        views.append((grid, motion))
        item.update(status='used', start_s=grid[0], end_s=grid[-1], axes_px_per_m=json.dumps(axes.tolist()), tracks_sha256=sha256(folder / 'tracks.npz'))
    return views, audit


def write_sensor(path, template, views, args, settings):
    # Use only the native clock and alignment metadata unless rescaling the baseline waveform.
    with h5py.File(template) as src:
        info = dict(src.attrs) | json.loads(src.attrs['alignment_metadata'])
        if info['subject'] != settings['subject'] or info['condition'] != settings['condition'] or info['task'] != 'sway':
            raise ValueError('Native clock belongs to a different participant, task or eye condition')
        times = src['Native/timestamps'][:]
        selected, motion = average_views(views, times)
        times = times[selected]
        valid = src['Native/valid'][:][selected] & (times >= times[0] + .25) & (times <= times[-1] - .25)
        if args.conversion == 'rescale':
            group = src[SENSOR]
            names = ['Accelerometer', 'Gyroscope', 'Angles', 'Orientation']
            signals = {name: group[name][:][selected] for name in names}
            valid &= group['valid'][:][selected]
        else:
            signals = pendulum(times, motion)
        if not valid.any() or any(not np.isfinite(signal[valid]).all() for signal in signals.values()):
            raise ValueError('No finite virtual signal on valid native samples')
        path.parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(path, 'w') as h:
            alignment = {key: info[key] for key in ['id', 'subject', 'task', 'condition']}
            alignment.update(independently_validated=False, simulated=True)
            h.attrs.update(subject=info['subject'], condition=info['condition'], task=info['task'], quiet_posture='standing', body_frame='X forward, Y left, Z up', alignment_metadata=json.dumps(alignment))
            for key in ['session', 'cut_elapsed_s', 'recording_start_us']:
                if key in info:
                    h.attrs[key] = info[key]
            h.attrs.update(imu_source=str(path.resolve()), status='simulated_unvalidated', stage='simulated', simulation_provenance=json.dumps(settings))
            native = h.create_group('Native')
            for name in ['Time', 'u', 'timestamps', 'source_sample_index']:
                native.create_dataset(name, data=src['Native/' + name][:][selected])
            native.create_dataset('valid', data=valid)
            sensor = native.create_group('Sensors/6360')
            for name, signal in signals.items():
                sensor.create_dataset(name, data=signal, compression='gzip')
            sensor.create_dataset('valid', data=valid)
            reference = 'GVHMR baseline' if args.conversion == 'rescale' else 'Standing camera landmarks and small-angle pendulum'
            sensor.attrs.update(position='Lumbar', frame_ok=True, placement_status='nominal_unvalidated', standing_ref_file=reference, orientation_order='wxyz', acceleration_unit='m/s^2', gyroscope_unit='rad/s')
    np.savez_compressed(path.parents[1] / 'trunk_motion.npz', timestamps=times, displacement_mm=1000 * motion[:, :2], lean_rad=motion[:, 2:4], translation_acc_m_s2=motion[:, 4:], valid=valid)
    equivalent = motion[valid, :2]
    if args.motion == 'both':
        equivalent = .5 * (equivalent + args.sensor_height_m * motion[valid, 2:4])
    centered = equivalent - equivalent.mean(0)
    return dict(movement_rms_mm=1000 * np.sqrt(np.mean(np.sum(centered ** 2, axis=1))), valid_samples=int(valid.sum()), samples=len(times), start_s=times[valid][0], end_s=times[valid][-1])


def sway_rows(trial, details=None):
    result = Features(trial, extract(trial))
    analyze_sway(result)
    if details is not None:
        analyze_imu_sway(result, {}, details)
    return pd.DataFrame(result.rows)


def horizontal_rms(trial):
    rows = sway_rows(trial)
    return rows.loc[rows.feature == RMS, 'value'].mean()


def calibration_inputs(row):
    trial = load_trial(row['file'])
    virtual_rms = horizontal_rms(trial)
    clip = json.loads((Path(row['frozen_clip']) / 'clip.json').read_text())
    real = load_trial(clip['aligned'])
    real = crop_video(real, trial['video_t'][0] - 1e-7, trial['video_t'][-1] + 1e-7)
    if real['video_t'].shape != trial['video_t'].shape or not np.allclose(real['video_t'], trial['video_t'], rtol=0, atol=1e-7):
        raise ValueError('Reference and virtual native samples disagree')
    real['valid'] &= trial['valid']
    return virtual_rms, horizontal_rms(real)


def fit_gain(train, test, columns):
    if train.empty:
        raise ValueError('No training pairs for this eye condition')
    design = train[columns].to_numpy(float)
    if np.linalg.matrix_rank(design) < len(columns):
        raise ValueError('Insufficient independent training measurements')
    weights = nnls(design, train.real_rms.to_numpy(float))[0]
    if columns == ['virtual_rms']:
        return weights, weights[0]
    if not np.isfinite(test.virtual_rms) or test.virtual_rms <= 0:
        raise ValueError('A positive baseline RMS is required to rescale the waveform')
    target = sum(weight * getattr(test, name) for name, weight in zip(columns, weights))
    return weights, target / test.virtual_rms


def calibrate(records, args):
    table = pd.DataFrame(records)
    table[['virtual_rms', 'real_rms']] = [calibration_inputs(row) for row in records]
    columns = ['virtual_rms'] if args.conversion == 'scaled' else ['virtual_rms', 'movement_rms_mm']
    pairs = table.dropna(subset=columns + ['real_rms'])
    for test, row in zip(table.itertuples(), records):
        # Hold out the entire participant, including their other eye condition.
        train = pairs[(pairs.subject != test.subject) & (pairs.condition == test.condition)]
        try:
            weights, gain = fit_gain(train, test, columns)
        except ValueError as error:
            row.update(status='unavailable_calibration', reason=str(error))
            Path(row.pop('file')).unlink()
            continue
        fit = dict(training_subjects=sorted(train.subject.unique()), weights=dict(zip(columns, weights)), gain=gain)
        with h5py.File(row['file'], 'r+') as h:
            acc = h[SENSOR + '/Accelerometer']
            xy = acc[:, :2]
            centre = xy[h['Native/valid'][:]].mean(0)
            acc[:, :2] = centre + gain * (xy - centre)
            h.attrs['calibration'] = json.dumps(fit)
        row.update(gain=gain, training_subjects=','.join(fit['training_subjects']), weights=json.dumps(fit['weights']))


def run(args, out):
    table = pd.read_csv(args.manifest)
    if args.scope != 'all':
        table = table[table.scope == args.scope]
    if args.camera != 'average':
        table = table[table.camera == args.camera]
    if table.empty or table.duplicated(['subject', 'condition', 'camera']).any():
        raise ValueError('The selection requires one manifest row per standing clip and camera')
    settings = dict(tracker=args.tracker, camera=args.camera, motion=args.motion, conversion=args.conversion, band_hz=[.1, args.upper_hz], sensor_height_m=args.sensor_height_m, scope=args.scope)
    files = [Path(__file__), HERE / 'standing.py', args.manifest, FROZEN / 'moevemnt_features/main_code/extract_imu_features.py', FROZEN / 'moevemnt_features/main_code/sway_extraction.py']
    metadata = dict(settings=settings, conversion_device='cpu', retrack=args.retrack, cotracker_device=args.device, manifest=str(args.manifest), extractor=str(FROZEN), sha256={p.name: sha256(p) for p in files}, status='running')
    if args.tracks_root is not None:
        metadata['tracks_root'] = str(args.tracks_root.resolve())
    write_json(out / 'run.json', metadata)
    records, view_rows, targets = [], [], []
    for (subject, condition), group in table.groupby(['subject', 'condition']):
        views, audit = read_views(group, args, out)
        view_rows.extend(audit)
        used = [v['camera'] for v in audit if v['status'] == 'used']
        row = dict(subject=subject, condition=condition, scope=group.scope.iloc[0], cameras=','.join(used))
        records.append(row)
        if not views:
            row.update(status='unavailable_views')
            continue
        clip = Path(group.frozen_clip.dropna().unique().item())
        path = out / 'clips' / subject / condition / 'simulation/simulated_imu.h5'
        template = clip / 'simulation/simulated_imu.h5' if args.conversion == 'rescale' else Path(json.loads((clip / 'clip.json').read_text())['aligned'])
        provenance = settings | dict(subject=subject, condition=condition, views=used, frozen_clip=str(clip), native_clock=str(template))
        row.update(write_sensor(path, template, views, args, provenance))
        row.update(file=str(path.resolve()), frozen_clip=str(clip), status='built')
    pd.DataFrame(view_rows).to_csv(out / 'views.csv', index=False)
    built = [row for row in records if row['status'] == 'built']
    if args.conversion != 'pendulum' and built:
        calibrate(built, args)
    for row in built:
        if row['status'] != 'built':
            continue
        path = Path(row['file'])
        folder = path.parents[1]
        features = sway_rows(load_trial(path), folder)
        features.to_csv(folder / 'features.csv', index=False)
        means = features[features.feature.isin(TARGETS)].groupby('feature').value.mean().reindex(TARGETS)
        row['status'] = 'completed' if np.isfinite(means[RMS]) else 'unavailable_standing_features'
        targets.append(dict(subject=row['subject'], condition=row['condition'], **means.to_dict()))
        row['file'] = str(path.relative_to(out))
    pd.DataFrame(records).to_csv(out / 'clips.csv', index=False)
    pd.DataFrame(targets, columns=['subject', 'condition', *TARGETS]).to_csv(out / 'sway_features.csv', index=False)
    counts = pd.DataFrame(records).groupby(['condition', 'status']).size().unstack(fill_value=0)
    write_json(out / 'run.json', metadata | dict(status='finished', coverage=counts.to_dict('index')))
    print(counts.to_string(), flush=True)
    print(out, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tracker', choices=['lk', 'cotracker', 'keypoints', 'alltracker'], default='lk')
    parser.add_argument('--tracks-root', type=Path, help='Folder containing tracker/view archives. AllTracker uses tracks from run_alltracker.py.')
    parser.add_argument('--camera', choices=['ch1', 'ch2', 'ch3', 'average'], default='average')
    parser.add_argument('--motion', choices=['pelvis', 'lean', 'both'], default='pelvis')
    parser.add_argument('--conversion', choices=['pendulum', 'scaled', 'rescale'], default='pendulum')
    parser.add_argument('--upper-hz', type=float, choices=[1., 3.5], default=3.5)
    parser.add_argument('--sensor-height-m', type=float, default=.9)
    parser.add_argument('--scope', choices=['dev', 'eval', 'all'], default='all')
    parser.add_argument('--manifest', type=Path, default=MANIFEST, help='Clock-checked standing-view manifest in enhancement step 1 format.')
    parser.add_argument('--retrack', action='store_true', help='Decode the source videos again. Missing cached tracks are computed automatically.')
    parser.add_argument('--device', default='cpu', help='PyTorch device for fresh CoTracker inference, for example cuda:0.')
    parser.add_argument('--output', type=Path, help='Exact run directory. Defaults to a setting-specific directory under visualization/step1.')
    args = parser.parse_args()
    if args.tracker == 'alltracker' and (args.tracks_root is None or args.retrack):
        parser.error('AllTracker requires --tracks-root with tracks from run_alltracker.py.')
    if not np.isfinite(args.sensor_height_m) or args.sensor_height_m <= 0:
        parser.error('Sensor height must be finite and positive')
    name = f'{args.scope}_{args.tracker}_{args.camera}_{args.motion}_{args.conversion}_{args.upper_hz:g}Hz_{args.sensor_height_m:g}m'
    out = (args.output or OUTPUT / name).resolve()
    if args.output is None and out.exists():
        # Preserve completed runs and allow the same command to be repeated.
        run_number = 2
        while (OUTPUT / f'{name}_run{run_number}').exists():
            run_number += 1
        out = OUTPUT / f'{name}_run{run_number}'
    out.mkdir(parents=True, exist_ok=False)
    run(args, out)


if __name__ == '__main__':
    main()
