"""Plan 1, step 1: paired standing-sway tracking, locked settings, and feasibility gate.

Run from the repository root with the gvhmr Python environment:
    python -m reconstruct_sensors_by_camera.enhanced_virtual_imu.plan1.step1 prepare
    python -m reconstruct_sensors_by_camera.enhanced_virtual_imu.plan1.step1 run --scope dev --tracker lk
    python -m reconstruct_sensors_by_camera.enhanced_virtual_imu.plan1.step1 lock
    python -m reconstruct_sensors_by_camera.enhanced_virtual_imu.plan1.step1 report
"""
from study_paths import DATA_ROOT, STUDY_STORE

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from functools import partial
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

import cv2
import numpy as np
import pandas as pd
from scipy.signal import butter, periodogram, sosfiltfilt
from scipy.stats import spearmanr

from . import trunk_tracking as tracking


HERE = Path(__file__).resolve().parents[1]
PROJECT = HERE.parents[2]
STORAGE = STUDY_STORE
DATA = (DATA_ROOT / 'preprocessed')
OUT = HERE / 'outputs/step1'
RESULTS = HERE / 'results/step1'
VALUES = HERE.parents[2] / 'Evaluation/supplement_results/outputs/s4_atlas/participant_values.csv'
UPSTREAM = STORAGE / 'upstream/co-tracker'
DEV = ['Sub029', 'Sub030', 'Sub032', 'Sub033', 'Sub036']
SETTINGS = dict(corners=300, quality_level=.01, min_distance_px=3, fb_threshold_px=.3, reseed_seconds=2, minimum_band_points=5, band_edges=[.35, .65], lk_window_px=21, lk_pyramid_levels=4, bandpass_hz=[.1, 3.5], power_hz=[.1, 1], filter_order=4, minimum_good_fraction=.9, maximum_gap_s=.12, body_height_mm=1600, missing_head_trunk_fraction=.6, gravity_m_s2=9.80665, grid_size=20, cotracker_model='cotracker3_offline', cotracker_precision='float32', cotracker_frames=120, cotracker_fmaps_chunk_size=16, minimum_correlation_n=10, phase_levels=2, phase_minimum_pixels=30)
FEATURES = ['sway_acceleration_rms_AP', 'sway_acceleration_rms_ML', 'sway_acceleration_rms_horizontal', 'sway_power_AP']
PREDICTORS = ['lean_rms_deg', 'lean_acceleration_rms_m_s2', 'lean_power_deg2', 'lean_acceleration_power_m2_s4', 'pelvis_x_rms_mm', 'pelvis_y_rms_mm', 'pelvis_rms_mm', 'pelvis_x_power_mm2', 'pelvis_y_power_mm2', 'pelvis_power_mm2']
GATE_PREDICTORS = ['lean_acceleration_rms_m_s2', 'pelvis_x_rms_mm', 'pelvis_y_rms_mm', 'pelvis_rms_mm']


def digest(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text())


def code_hashes():
    return {path.name: digest(path) for path in sorted((HERE / 'plan1').glob('*.py'))}


def provenance():
    return dict(code=code_hashes(), settings=SETTINGS, gate_predictors=GATE_PREDICTORS, manifest_sha256=digest(RESULTS / 'manifest.csv'), reference_values_sha256=digest(RESULTS / 'reference_values.csv'), checkpoint_sha256=digest(OUT / 'scaled_offline.pth'), cotracker_commit=subprocess.check_output(['git', '-C', str(UPSTREAM), 'rev-parse', 'HEAD'], text=True).strip())


def prepare():
    RESULTS.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    rows, jobs, absent = [], {}, []
    for scope, name in [('dev', 'pilot'), ('eval', 'main')]:
        catalog = pd.read_csv(STORAGE / f'outputs/{name}_clock_checked_20261027/dataset_catalog.csv')
        standing = catalog[catalog.task == 'sway']
        for subject in sorted(catalog.subject.unique()):
            for condition in ['eyes_closed', 'eyes_open']:
                if not ((standing.subject == subject) & (standing.condition == condition)).any():
                    absent.append(dict(scope=scope, subject=subject, condition=condition, reason='No frozen paired standing interval'))
        for clip in standing.to_dict('records'):
            folder = Path(clip['clip'])
            frozen = read_json(folder / 'clip.json')
            task = 'sway_close' if clip['condition'] == 'eyes_closed' else 'sway_open'
            for camera in sorted(set(['ch1', 'ch2', 'ch3', clip['reference_camera']])):
                key = f"{clip['subject']}_sway_{clip['condition']}_{camera}"
                pose = DATA / clip['subject'] / 'video_pose' / camera / task / 'pose_clean.h5'
                if not pose.exists():
                    if camera in ['ch1', 'ch2', 'ch3']:
                        rows.append(dict(scope=scope, view_id=key, subject=clip['subject'], condition=clip['condition'], camera=camera, status='missing_pose'))
                    continue
                metadata = read_json(pose.parent / 'metadata.json')
                video = DATA / metadata['source_video'].split('/preprocessed/', 1)[1]
                old = STORAGE / 'clock_maps_20261027' / key / 'clock.json'
                new = OUT / 'clocks' / key / 'clock.json'
                clock = old if old.exists() and read_json(old).get('status') == 'accepted' else new
                jobs[key] = dict(key=key, subject=clip['subject'], task='sway', condition=clip['condition'], camera=camera, session=frozen['trial'].split('_')[1].split('-')[0], video=str(video), video_sha256=digest(video))
                if camera not in ['ch1', 'ch2', 'ch3']:
                    continue
                row = dict(scope=scope, view_id=key, subject=clip['subject'], condition=clip['condition'], camera=camera, reference_camera=clip['reference_camera'], paired_start_s=clip['paired_start_s'], paired_end_s=clip['paired_end_s'], frozen_clip=str(folder), source_video=str(video), pose=str(pose), pose_sha256=digest(pose), video_sha256=jobs[key]['video_sha256'], clock_path=str(clock), status='ready')
                if camera == clip['reference_camera']:
                    offset, uncertainty = 0., 0.
                else:
                    reference_key = f"{clip['subject']}_sway_{clip['condition']}_{clip['reference_camera']}"
                    reference_paths = [STORAGE / 'clock_maps_20261027' / reference_key / 'clock.json', OUT / 'clocks' / reference_key / 'clock.json']
                    reference = next((p for p in reference_paths if p.exists() and read_json(p).get('status') == 'accepted'), None)
                    if not clock.exists() or read_json(clock).get('status') != 'accepted' or reference is None:
                        row['status'] = 'clock_unavailable'
                        rows.append(row)
                        continue
                    source_clock, reference_clock = read_json(clock), read_json(reference)
                    if source_clock['video_sha256'] != row['video_sha256']:
                        raise ValueError('Clock video identity mismatch: ' + key)
                    clock_code = digest(HERE.parents[2] / 'Code/GVHMR_WIMUSim/pipeline/clock_overlay.py')
                    if source_clock['code_sha256'] != clock_code or reference_clock['code_sha256'] != clock_code:
                        raise ValueError('Clock reader identity mismatch: ' + key)
                    offset = source_clock['clock_origin_epoch_s'] - reference_clock['clock_origin_epoch_s']
                    uncertainty = source_clock['uncertainty_bound_s'] + reference_clock['uncertainty_bound_s']
                    row.update(reference_clock_path=str(reference), clock_sha256=digest(clock), reference_clock_sha256=digest(reference))
                    if uncertainty > .100001 or abs(offset) > 5:
                        row['status'] = 'clock_gate_failed'
                row.update(camera_offset_s=offset, clock_uncertainty_s=uncertainty, camera_start_s=clip['paired_start_s'] - offset, camera_end_s=clip['paired_end_s'] - offset)
                rows.append(row)
    table = pd.DataFrame(rows).sort_values(['scope', 'subject', 'condition', 'camera'])
    table.to_csv(RESULTS / 'manifest.csv', index=False)
    pd.DataFrame(absent).to_csv(RESULTS / 'missing_intervals.csv', index=False)
    pending = []
    for key, job in jobs.items():
        existing = [STORAGE / 'clock_maps_20261027' / key / 'clock.json', OUT / 'clocks' / key / 'clock.json']
        if not any(p.exists() and read_json(p).get('status') == 'accepted' and read_json(p).get('video_sha256') == job['video_sha256'] for p in existing):
            pending.append(job)
    write_json(RESULTS / 'clock_jobs.json', pending)
    reference_values = pd.read_csv(VALUES)
    reference_values = reference_values[(reference_values.task == 'sway') & reference_values.feature.isin(FEATURES)].copy()
    reference_values['scope'] = 'eval'
    reference_values['reference_source'] = str(VALUES)
    reference_values['reference_sha256'] = digest(VALUES)
    development = pd.read_csv(STORAGE / 'outputs/pilot_clock_checked_20261027/dataset_catalog.csv')
    extra = []
    for clip in development[development.task == 'sway'].to_dict('records'):
        values = pd.read_csv(clip['real_features'])
        values = values[(values.task == 'sway') & values.feature.isin(FEATURES)]
        pooled = values.groupby(['subject', 'task', 'condition', 'feature'], as_index=False).value.mean().rename(columns={'value': 'real'})
        pooled['scope'] = 'dev'
        pooled['reference_source'] = clip['real_features']
        pooled['reference_sha256'] = digest(clip['real_features'])
        extra.append(pooled)
    pd.concat([reference_values] + extra, ignore_index=True).to_csv(RESULTS / 'reference_values.csv', index=False)
    print(table.groupby(['scope', 'status']).size().to_string(), flush=True)
    print(f'{len(pending)} recorder-clock reads pending; {len(absent)} absent paired intervals.', flush=True)


def fill_short_gaps(values, times):
    values = np.asarray(values, float)
    good = np.isfinite(values)
    if good.mean() < SETTINGS['minimum_good_fraction']:
        raise ValueError('Fewer than 90% valid observations')
    indices = np.flatnonzero(good)
    if len(indices) < 2:
        raise ValueError('Insufficient finite observations')
    missing = np.flatnonzero(~good)
    for group in np.split(missing, np.flatnonzero(np.diff(missing) != 1) + 1):
        if not len(group):
            continue
        left, right = max(0, group[0] - 1), min(len(times) - 1, group[-1] + 1)
        if times[right] - times[left] > SETTINGS['maximum_gap_s'] + 1e-8:
            raise ValueError('Observation gap exceeds 0.12 s')
    return np.interp(times, times[good], values[good])


def summarize_signals(times, displacement, xy, usable):
    valid_torso = usable[:, tracking.TORSO].all(1) & np.isfinite(xy[:, tracking.TORSO]).all((1, 2))
    shoulder, pelvis = xy[:, [5, 6]].mean(1), xy[:, [11, 12]].mean(1)
    length = float(np.nanmedian(np.where(valid_torso, np.linalg.norm(shoulder - pelvis, axis=1), np.nan)))
    # Match the existing baseline's nose-to-ankle body-height proxy, using finite clean keypoints.
    heights = np.linalg.norm(xy[:, 0] - xy[:, [15, 16]].mean(1), axis=1)
    estimated_height = not np.isfinite(heights).any()
    if estimated_height:
        head = shoulder + SETTINGS['missing_head_trunk_fraction'] * (shoulder - pelvis)
        heights = np.linalg.norm(head - xy[:, [15, 16]].mean(1), axis=1)
    height = float(np.nanmedian(heights)) if np.isfinite(heights).any() else np.nan
    if not np.isfinite(length) or length <= 0:
        raise ValueError('Invalid trunk length')
    if np.isfinite(height) and height <= 0:
        height = np.nan
    lean = np.degrees(np.arctan2(displacement[:, 0, 0] - displacement[:, 1, 0], length))
    pelvis_mm = displacement[:, 1] * SETTINGS['body_height_mm'] / height
    raw = np.column_stack([lean, pelvis_mm])
    fs = 1 / np.median(np.diff(times))
    uniform = np.arange(round((times[-1] - times[0]) * fs) + 1) / fs + times[0]
    filtered = []
    for column in raw.T:
        if not np.isfinite(column).any():
            filtered.append(np.full(len(uniform), np.nan))
            continue
        filled = fill_short_gaps(column, times)
        signal = np.interp(uniform, times, filled)
        filtered.append(sosfiltfilt(butter(SETTINGS['filter_order'], SETTINGS['bandpass_hz'], btype='bandpass', fs=fs, output='sos'), signal))
    filtered = np.column_stack(filtered)
    rms = np.sqrt(np.mean(filtered ** 2, axis=0))
    frequencies, density = periodogram(filtered, fs=fs, axis=0, window='hann', detrend='constant', scaling='density')
    selected = (frequencies >= .1) & (frequencies <= 1)
    power = np.trapz(density[selected], frequencies[selected], axis=0)
    acceleration_scale = SETTINGS['gravity_m_s2'] * np.pi / 180
    metrics = dict(lean_rms_deg=rms[0], lean_acceleration_rms_m_s2=rms[0] * acceleration_scale, lean_power_deg2=power[0], lean_acceleration_power_m2_s4=power[0] * acceleration_scale ** 2, pelvis_x_rms_mm=rms[1], pelvis_y_rms_mm=rms[2], pelvis_rms_mm=np.hypot(rms[1], rms[2]), pelvis_x_power_mm2=power[1], pelvis_y_power_mm2=power[2], pelvis_power_mm2=power[1] + power[2], body_height_px=height, body_height_estimated=estimated_height, trunk_length_px=length, sample_rate_hz=fs)
    return {key: float(value) if np.isfinite(value) else None for key, value in metrics.items()}, dict(uniform_times=uniform, lean_deg=filtered[:, 0], lean_acceleration_m_s2=filtered[:, 0] * acceleration_scale, pelvis_mm=filtered[:, 1:], frequencies_hz=frequencies, power_density=density)


def keypoint_displacement(xy, usable):
    points = np.stack([xy[:, [5, 6]].mean(1), xy[:, [11, 12]].mean(1)], axis=1)
    for band, joints in enumerate([[5, 6], [11, 12]]):
        points[~usable[:, joints].all(1), band] = np.nan
    # Keep the baseline's absolute trunk angle, rather than linearizing its pre-existing lean.
    return points


def output_path(row, tracker):
    return OUT / 'tracks' / tracker / row['view_id']


def signal_displacement(tracks, tracker):
    displacement = tracks['displacement_px'].copy()
    if tracker == 'keypoints':
        points = tracks['displacement_px']
        length = float(np.nanmedian(np.linalg.norm(points[:, 0] - points[:, 1], axis=1)))
        angle = np.arctan2(points[:, 0, 0] - points[:, 1, 0], points[:, 1, 1] - points[:, 0, 1])
        displacement[:, 0, 0] = points[:, 1, 0] + length * np.tan(angle)
    return displacement


def process(row, tracker, predictor=None, device='cpu'):
    cv2.setNumThreads(1)
    folder = output_path(row, tracker)
    folder.mkdir(parents=True, exist_ok=True)
    receipt = folder / 'summary.json'
    identity = dict(code=code_hashes(), settings=SETTINGS, pose_sha256=row['pose_sha256'], video_sha256=row['video_sha256'], camera_start_s=row['camera_start_s'], camera_end_s=row['camera_end_s'])
    if receipt.exists() and read_json(receipt).get('identity') == identity and read_json(receipt)['status'] != 'failed_runtime':
        return read_json(receipt)
    start = time.monotonic()
    result = {key: row[key] for key in ['scope', 'view_id', 'subject', 'condition', 'camera']}
    result.update(tracker=tracker, identity=identity, device=device)
    try:
        frames, times, xy, usable, origin, coverage = tracking.read_clip(row, rgb=tracker == 'cotracker')
        if tracker == 'lk':
            tracks = tracking.lk_tracks(frames, times, xy, usable, SETTINGS)
        elif tracker == 'cotracker':
            tracks = tracking.cotracker_tracks(frames, xy, usable, predictor, device, SETTINGS)
        elif tracker == 'phase':
            from .phase_tracking import phase_tracks

            tracks = phase_tracks(frames, xy, usable, SETTINGS)
        else:
            points = keypoint_displacement(xy, usable)
            tracks = dict(displacement_px=points, band_points=np.stack([usable[:, [5, 6]].sum(1), usable[:, [11, 12]].sum(1)], axis=1))
        displacement = signal_displacement(tracks, tracker)
        good = np.isfinite(displacement).all((1, 2))
        result.update(frames=len(times), decoded_coverage_fraction=float(coverage), tracked_fraction=float(good.mean()), median_shoulder_points=float(np.median(tracks['band_points'][:, 0])), median_pelvis_points=float(np.median(tracks['band_points'][:, 1])), source_start_s=float(times[0]), source_end_s=float(times[-1]))
        np.savez_compressed(folder / 'tracks.npz', times=times + row['camera_offset_s'], camera_times=times, xy=xy, usable=usable, crop_origin_px=origin, **tracks)
        metrics, signals = summarize_signals(times, displacement, xy, usable)
        result.update(metrics, status='completed')
        signals['uniform_times'] += row['camera_offset_s']
        np.savez_compressed(folder / 'signals.npz', times=signals['uniform_times'], source_times=times + row['camera_offset_s'], **signals)
    except (ValueError, RuntimeError) as error:
        result.update(status='failed_qc' if isinstance(error, ValueError) else 'failed_runtime', error=str(error))
    result['elapsed_s'] = time.monotonic() - start
    write_json(receipt, result)
    print(f"{tracker} {row['view_id']} {result['status']} {result['elapsed_s']:.1f}s {result.get('error', '')}", flush=True)
    return result


def resummarize():
    if (RESULTS / 'procedure_lock.json').exists():
        raise ValueError('Development summaries cannot be revised after locking')
    manifest = pd.read_csv(RESULTS / 'manifest.csv')
    revised = []
    for row in manifest[(manifest.scope == 'dev') & (manifest.status == 'ready')].to_dict('records'):
        for tracker in ['lk', 'cotracker', 'keypoints']:
            folder = output_path(row, tracker)
            if not (folder / 'summary.json').exists():
                continue
            result = read_json(folder / 'summary.json')
            identity = result['identity']
            same_inputs = all(identity[key] == row[key] for key in ['pose_sha256', 'video_sha256', 'camera_start_s', 'camera_end_s'])
            same_tracking = all(identity['code'][key] == code_hashes()[key] for key in ['trunk_tracking.py', 'phase_tracking.py'])
            if not same_inputs or not same_tracking or identity['settings'] != SETTINGS:
                raise ValueError('Raw tracking inputs or settings differ; run tracking again')
            if not (folder / 'tracks.npz').exists():
                if result['status'] != 'failed_qc':
                    raise ValueError('Only unchanged input-QC failures can be reused without tracks')
                revised.append(dict(view_id=row['view_id'], tracker=tracker, previous_code=identity['code'], raw_tracks_sha256=None, unchanged_input_qc_failure=True))
                result['identity']['code'] = code_hashes()
                write_json(folder / 'summary.json', result)
                continue
            with np.load(folder / 'tracks.npz') as tracks:
                try:
                    displacement = signal_displacement(tracks, tracker)
                    metrics, signals = summarize_signals(tracks['camera_times'], displacement, tracks['xy'], tracks['usable'])
                    result.update(metrics, status='completed')
                    result.pop('error', None)
                    signals['uniform_times'] += row['camera_offset_s']
                    np.savez_compressed(folder / 'signals.npz', times=signals['uniform_times'], source_times=tracks['times'], **signals)
                except ValueError as error:
                    result.update(status='failed_qc', error=str(error))
            revised.append(dict(view_id=row['view_id'], tracker=tracker, previous_code=identity['code'], raw_tracks_sha256=digest(folder / 'tracks.npz')))
            result['identity']['code'] = code_hashes()
            result['summary_recomputed_from_unchanged_raw_tracks'] = True
            write_json(folder / 'summary.json', result)
    write_json(RESULTS / 'development_resummarization.json', dict(reason='Retain lean when feet/body height are unavailable; no tracking or correlation-based setting changes', code=code_hashes(), revised=revised))


def worker(arguments):
    row, tracker = arguments
    return process(row, tracker)


def validate_lock():
    lock = read_json(RESULTS / 'procedure_lock.json')
    if lock['provenance'] != provenance():
        raise ValueError('Settings, code, manifest, checkpoint, or upstream changed since the development lock')


def run(args):
    if args.scope == 'eval':
        validate_lock()
    if args.tracker == 'phase':
        gates = read_json(RESULTS / 'gate.json')['gates']
        previous = [gate for gate in gates if gate['scope'] == 'all' and gate['tracker'] in ['lk', 'cotracker']]
        if len(previous) != 2 or any(gate['status'] != 'fail' for gate in previous):
            raise ValueError('Phase tracking is allowed only after both complete A and B gates fail')
    table = pd.read_csv(RESULTS / 'manifest.csv').fillna('')
    table = table[(table.status == 'ready') & (table.scope == args.scope)]
    if args.subject:
        table = table[table.subject == args.subject]
    if args.camera:
        table = table[table.camera == args.camera]
    rows = table.to_dict('records')[args.shard::args.shards]
    if args.limit:
        rows = rows[:args.limit]
    predictor = None
    if args.tracker == 'cotracker':
        import torch
        sys.path.insert(0, str(UPSTREAM))
        from cotracker.predictor import CoTrackerPredictor

        torch.set_num_threads(2)
        torch.manual_seed(0)
        predictor = CoTrackerPredictor(checkpoint=str(OUT / 'scaled_offline.pth'), offline=True).to(args.device).eval()
        predictor.model.forward = partial(predictor.model.forward, fmaps_chunk_size=SETTINGS['cotracker_fmaps_chunk_size'])
        for row in rows:
            process(row, args.tracker, predictor, args.device)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(worker, [(row, args.tracker) for row in rows]))


def correlations(summaries, values):
    rows = []
    values = values[(values.task == 'sway') & values.feature.isin(FEATURES)]
    for scope in ['dev', 'eval', 'all']:
        selected = summaries if scope == 'all' else summaries[summaries.scope == scope]
        for (tracker, condition, camera), group in selected.groupby(['tracker', 'condition', 'camera']):
            for feature in FEATURES:
                real = values[(values.condition == condition) & (values.feature == feature)].groupby('subject', as_index=False).real.mean()
                for predictor in PREDICTORS:
                    # One value per participant; no pooling conditions or repeated clip pseudoreplication.
                    measured = group.groupby('subject', as_index=False)[predictor].mean()
                    paired = measured.merge(real, on='subject').replace([np.inf, -np.inf], np.nan).dropna()
                    n = len(paired)
                    rho, pvalue = np.nan, np.nan
                    if n >= 3 and paired[predictor].nunique() > 1 and paired.real.nunique() > 1:
                        rho, pvalue = spearmanr(paired[predictor], paired.real)
                    rows.append(dict(scope=scope, tracker=tracker, condition=condition, camera=camera, predictor=predictor, feature=feature, n=n, spearman=rho, pvalue=pvalue))
    return pd.DataFrame(rows)


def report():
    manifest = pd.read_csv(RESULTS / 'manifest.csv')
    records = [read_json(path) for path in sorted((OUT / 'tracks').glob('*/*/summary.json'))]
    summaries = pd.DataFrame([{key: value for key, value in record.items() if key != 'identity'} for record in records])
    summaries.to_csv(RESULTS / 'clip_summaries.csv', index=False)
    completed = summaries[summaries.status == 'completed']
    values = pd.read_csv(RESULTS / 'reference_values.csv')
    corr = correlations(completed, values)
    corr.to_csv(RESULTS / 'correlations.csv', index=False)
    comparisons = []
    for tracker in ['lk', 'cotracker'] + (['phase'] if 'phase' in completed.tracker.values else []):
        tracked = completed[completed.tracker == tracker]
        baseline = completed[(completed.tracker == 'keypoints') & completed.view_id.isin(tracked.view_id)]
        paired = tracked[tracked.view_id.isin(baseline.view_id)]
        common = correlations(pd.concat([paired, baseline]), values)
        common = common[common.predictor.isin(GATE_PREDICTORS)]
        comparison = common.pivot_table(index=['scope', 'condition', 'camera', 'feature', 'predictor'], columns='tracker', values=['spearman', 'n'])
        comparison.columns = ['_'.join(parts) for parts in comparison.columns]
        comparison = comparison.reset_index()
        comparison['tracker'] = tracker
        comparisons.append(comparison)
    pd.concat(comparisons, ignore_index=True).to_csv(RESULTS / 'keypoint_comparison.csv', index=False)
    gates = []
    for scope in ['dev', 'eval', 'all']:
        for tracker in ['lk', 'cotracker'] + (['phase'] if 'phase' in completed.tracker.values else []):
            eligible = corr[(corr.scope == scope) & (corr.tracker == tracker) & corr.feature.isin(FEATURES[:1] + FEATURES[2:3]) & corr.predictor.isin(GATE_PREDICTORS)]
            if scope != 'dev':
                eligible = eligible[eligible.n >= SETTINGS['minimum_correlation_n']]
            else:
                eligible = eligible[eligible.n >= 3]
            best = eligible.dropna(subset=['spearman']).sort_values('spearman', ascending=False).head(1)
            expected = manifest[(manifest.status == 'ready') & ((manifest.scope == scope) if scope != 'all' else True)]
            observed = summaries[(summaries.tracker == tracker) & ((summaries.scope == scope) if scope != 'all' else True)]
            complete = set(expected.view_id) <= set(observed.view_id)
            passed = bool(len(best) and best.iloc[0].spearman >= .7)
            result = dict(scope=scope, tracker=tracker, expected_views=len(expected), processed_views=len(observed), completed_views=int((observed.status == 'completed').sum()), complete=complete, status=('pass' if passed else 'fail') if complete else 'pending', threshold=.7)
            if len(best):
                winner = best.iloc[0]
                result.update(camera=winner.camera, condition=winner.condition, feature=winner.feature, predictor=winner.predictor, n=int(winner.n), spearman=float(winner.spearman))
            gates.append(result)
    write_json(RESULTS / 'gate.json', dict(gates=gates, criterion='Spearman >= 0.70 with AP or horizontal lumbar sway RMS on at least one camera, per condition.', gate_predictors=GATE_PREDICTORS, phase_tracker='Required only after both completed A and B gates fail.', note='The four predeclared RMS predictors cover lean and horizontal/vertical/vector pelvis displacement. Development n <= 5 is descriptive; evaluation and all-participant gates require n >= 10. P-values are unadjusted descriptive comparisons.'))
    combined = [gate for gate in gates if gate['scope'] == 'all']
    passing = [gate for gate in combined if gate['status'] == 'pass']
    pending = any(gate['status'] == 'pending' for gate in combined)
    decision = dict(status='pending' if pending else ('pass' if passing else 'fail'), next_step='Await complete A and B processing' if pending else ('Use the passing trunk-track observation in step 2' if passing else 'Keep sway at keypoint level; run step 2 for in-plane axes and chair rise; camera surrogate E1 is the eyes-closed fallback'), phase_executed='phase' in completed.tracker.values)
    if passing:
        decision['best_observation'] = max(passing, key=lambda gate: gate['spearman'])
    write_json(RESULTS / 'decision.json', decision)
    status = summaries.groupby(['scope', 'tracker', 'status']).size()
    lines = ['# Plan 1, step 1: sub-pixel trunk tracking', '', f'Updated {datetime.now(timezone.utc).isoformat()}.', '', 'The real IMU is used only for the final participant-level comparison. Each camera uses decoded source frames inside the frozen paired interval, shifted with recorder-clock evidence. Conditions are analysed separately. The requested atlas table contains the 34 evaluation participants; development references come from the five participants’ frozen real_features.csv files, pooled by participant and condition. `reference_values.csv` records both sources and hashes.', '', '## Coverage', '', 'Manifest eligibility (all requested views):', '', '```text', manifest.groupby(['scope', 'status']).size().to_string(), '```', '', 'Tracking QC:', '', '```text', status.to_string(), '```', '', '## Feasibility gate', '', '| Scope | Tracker | Processed / expected | Best camera | Condition | Signal | Feature | n | Spearman | Gate |', '|---|---|---:|---|---|---|---|---:|---:|---|']
    for gate in gates:
        rho = f"{gate['spearman']:.3f}" if 'spearman' in gate else '—'
        lines.append(f"| {gate['scope']} | {gate['tracker']} | {gate['processed_views']} / {gate['expected_views']} | {gate.get('camera', '—')} | {gate.get('condition', '—')} | {gate.get('predictor', '—')} | {gate.get('feature', '—')} | {gate.get('n', 0)} | {rho} | {gate['status']} |")
    lines += ['', 'The gate checks the four predeclared RMS signals: lean acceleration equivalent, pelvis horizontal displacement, pelvis vertical displacement and pelvis vector displacement. All must be compared separately by camera and condition; 0.1–1 Hz power is reported in `correlations.csv`. A pelvis-only pass does not establish accurate trunk lean. A failed track or unavailable clock is retained in the coverage tables; it is never silently replaced by keypoints.', '', '## Method', '', 'Lucas–Kanade: up to 300 Shi–Tomasi corners in the 5–6–12–11 torso polygon; 21 px windows; four pyramid levels including level zero; forward–backward error < 0.3 px; reseeding every 2 s. Shoulder and pelvis bands cover the top and bottom 35% of the trunk axis. Median frame displacements are chained through reseeds without resetting the accumulated displacement. This does not mathematically eliminate optical-flow integration drift.', '', 'CoTracker3: published scaled offline checkpoint, 20 × 20 points in the initial torso box, default six refinement iterations and confidence threshold. A fixed native-resolution torso crop is passed through the model’s standard 384 × 512 resize. The crop and outputs are recorded in `tracks.npz`. Full 900-frame inference exceeded 24 GB on a development clip, including after reducing feature batches. The fixed memory adaptation uses 120-frame offline windows sharing one boundary frame, carries the same query points forward without reseeding, and uses 16-frame convolution batches. Points invisible at a window boundary are excluded from subsequent windows. This limits the temporal context compared with whole-clip offline inference; precision, model weights, grid size, refinement iterations and visibility threshold remain at the defaults.', '', 'Lean = atan2(shoulder horizontal displacement minus pelvis horizontal displacement, median trunk length). Pelvis millimetres = pixels × 1600 / median nose-to-ankle pixel height, matching the earlier baseline’s height proxy; this is an approximate scale. If the nose is absent throughout a view, head position is estimated 0.6 trunk lengths above the shoulders using the existing frozen crop heuristic, and `body_height_estimated` is recorded. Both horizontal and vertical pelvis components are retained. When the ankles are unavailable, pelvis millimetres remain unavailable while usable lean is retained. The keypoint baseline retains the absolute shoulder–pelvis angle and uses the identical interval and filter. The plan cites earlier whole-clip eyes-closed AP correlations of 0.55 for camera 3 and 0.39 for camera 1; the matched baseline here is recomputed on the paired interval with raw-usability flags and may differ.', '', 'Signals are resampled onto a uniform decoded-PTS grid and filtered with a fourth-order zero-phase 0.1–3.5 Hz Butterworth filter. RMS is sqrt(mean(x²)); power integrates the Hann-window periodogram from 0.1 to 1 Hz. Only gaps <= 0.12 s are filled and at least 90% of observations must be valid. No detrending, correlation tuning, fall labels, simulator changes, or extractor changes.', '', '## Outputs', '', '- `manifest.csv`: requested views, exact paired bounds, source identities and clock evidence.', '- `missing_intervals.csv`: participant–condition pairs without an R0 interval.', '- `clip_summaries.csv`: metrics, tracking coverage, runtime and explicit failures.', '- `correlations.csv`: participant-level Spearman for all specified lumbar features and signal summaries.', '- `keypoint_comparison.csv`: RMS correlations beside keypoints on exactly the same participants and views.', '- `gate.json`: completion and gate results, separated into development, evaluation and all participants.', '- `procedure_lock.json`: code, settings, model and manifest hashes locked before evaluation.', '- `../../outputs/step1/tracks/`: per-frame tracks, masks, filtered observations and receipts.', '', 'CoTracker implementation and checkpoint: [Meta CoTracker](https://github.com/facebookresearch/co-tracker), [scaled offline checkpoint](https://huggingface.co/facebook/cotracker3).']
    lines += ['', '## Decision', '', decision['next_step'] + '.', '', 'Tracker C is executed only if both complete A/B gates fail. Its fixed implementation uses a two-scale, four-orientation complex steerable pyramid, amplitude-weighted phase-gradient flow and median torso-band increments. The synthetic translation check validates its sub-pixel units and sign. See `decision.json` for whether it ran.', '', 'The correlations inspect multiple predeclared signals, cameras and conditions. Their p-values are descriptive and unadjusted. A 0.70 correlation gate establishes feasibility for the identified observation; it does not establish agreement in absolute units or validate unobserved depth motion.']
    (RESULTS / 'REPORT.md').write_text('\n'.join(lines) + '\n')
    print(status.to_string(), flush=True)
    print(pd.DataFrame(gates).to_string(index=False), flush=True)


def lock():
    table = pd.read_csv(RESULTS / 'manifest.csv')
    dev = table[(table.scope == 'dev') & (table.status == 'ready')]
    for tracker in ['lk', 'cotracker', 'keypoints']:
        for row in dev.to_dict('records'):
            path = output_path(row, tracker) / 'summary.json'
            result = read_json(path)
            if result['identity']['code'] != code_hashes() or result['identity']['settings'] != SETTINGS:
                raise ValueError('Development results do not match the code/settings being locked')
    destination = RESULTS / 'procedure_lock.json'
    value = dict(created_utc=datetime.now(timezone.utc).isoformat(), provenance=provenance(), development_subjects=DEV, gate_threshold=.7, outcome_tuning=False, real_features_input_to_tracking=False)
    if destination.exists() and read_json(destination)['provenance'] != value['provenance']:
        raise ValueError('An existing procedure lock must not be overwritten')
    if not destination.exists():
        write_json(destination, value)
    print('Procedure locked before evaluation.', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('action', choices=['prepare', 'run', 'resummarize', 'lock', 'report'])
    parser.add_argument('--scope', choices=['dev', 'eval'], default='dev')
    parser.add_argument('--tracker', choices=['lk', 'cotracker', 'keypoints', 'phase'], default='lk')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--subject')
    parser.add_argument('--camera', choices=['ch1', 'ch2', 'ch3'])
    parser.add_argument('--limit', type=int)
    parser.add_argument('--shard', type=int, default=0)
    parser.add_argument('--shards', type=int, default=1)
    args = parser.parse_args()
    if args.action == 'run':
        run(args)
    else:
        {'prepare': prepare, 'resummarize': resummarize, 'lock': lock, 'report': report}[args.action]()


if __name__ == '__main__':
    main()
