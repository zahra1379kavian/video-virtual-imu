"""Run the Stage 1 lumbar standing experiment on the archived paired clips."""

from study_paths import TRACKING_CACHE

import argparse
from concurrent.futures import ProcessPoolExecutor
from fcntl import LOCK_EX, LOCK_NB, flock
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import socket
from types import SimpleNamespace

import h5py
import numpy as np
import pandas as pd

from shared.background import view_data
from shared.evaluation import BANDS as SIGNAL_BANDS
from shared.evaluation import CLIP_KEYS, FEATURE_KEYS, band, check_paired_samples, crop_video, feature_agreement, feature_rows, held_half_share, load_trial, longest, signal_scores, summarize_signals
from shared.inputs import ARCHIVE, RUN, STANDING, catalog
from shared.person_metrics import feature_matrix, matching, within_person
from shared.scoreboard import shared_validity

from .standing import BANDS, METHODS, SENSOR, SWEEP, TRACKERS, camera_agreement, fit_fold, heights, interpolate, predict, prepare_view, spectrum
from imu_feature_math import sway_signals
from run_standing import TARGETS, sway_rows
from standing import pendulum

HERE = Path(__file__).resolve().parent
WINNERS = ARCHIVE / 'Evaluation/step/results/standing'
COMPARISON = ('baseline', 'archived_winner', 'candidate')
TARGET_NAMES = dict(zip(TARGETS, ['ap', 'ml', 'horizontal', 'power']))


def lumbar_trial(trial, values=None, valid=None):
    sensor = trial['sensors'][SENSOR]
    return trial | dict(valid=trial['valid'] if valid is None else valid, sensors={SENSOR: sensor | dict(values=sensor['values'] | (values or {}))})


def read_trials(row, archived):
    start, end = archived['start_s'] - 1e-7, archived['end_s'] + 1e-7
    real, base = [lumbar_trial(crop_video(load_trial(row[key]), start, end)) for key in ['real_aligned_imu', 'simulated_imu']]
    path = WINNERS / f"{row['subject']}_{row['condition']}.npz"
    check_paired_samples(real, base, row['simulated_imu'])
    with np.load(path) as saved:
        np.testing.assert_allclose(base['video_t'], saved['video_t'], atol=1e-7, rtol=0, err_msg=str(path))
        np.testing.assert_allclose(real['t'], saved['t'], atol=1e-7, rtol=0, err_msg=str(path))
        for trial, key in [(real, 'real'), (base, 'current')]:
            if any(trial[k] != row[k] for k in ('subject', 'task', 'condition')):
                raise ValueError(f'Mismatched trial identity for {path}')
            values = trial['sensors'][SENSOR]['values']
            channels = np.column_stack([values['Accelerometer'], values['Gyroscope']])
            np.testing.assert_allclose(channels, saved[key], rtol=0, atol=1e-9, err_msg=str(path))
        mask = real['valid'] & base['valid'] & real['sensors'][SENSOR]['valid'] & base['sensors'][SENSOR]['valid']
        np.testing.assert_array_equal(mask, saved['valid'], err_msg=str(path))
        acc, gyro = saved['standing'][:, :3], saved['standing'][:, 3:]
    winner = lumbar_trial(base, dict(Accelerometer=acc, Gyroscope=gyro), mask)
    return shared_validity(dict(real=lumbar_trial(real, valid=mask), baseline=lumbar_trial(base, valid=mask), archived_winner=winner))


def prepare(job):
    row, archived, standing, inventory, stage_0 = job
    trials = read_trials(row, archived)
    real = trials['real']
    times, fs = real['video_t'], real['fs']
    height, lever, source = heights(row, times)
    background = {v['row'].camera: v for v in view_data(row, inventory, stage_0)}
    tracks = {tracker: {} for tracker in TRACKERS}
    audit = []
    for tracker in TRACKERS:
        for view in standing:
            status = view.status
            if status == 'ready' and view.camera not in background:
                status = 'missing_stage_0_background'
            if status == 'ready':
                bg = background[view.camera]
                np.testing.assert_allclose(view.camera_offset_s, bg['row'].camera_offset_s, rtol=0, atol=1e-6)
                try:
                    tracks[tracker][view.camera] = prepare_view(view, bg, tracker, times, height)
                    status = 'used'
                except ValueError as error:
                    status = str(error)
            audit.append(dict(view_id=view.view_id, subject=view.subject, condition=view.condition, camera=view.camera, tracker=tracker, status=status))
    common = set.intersection(*(set(v) for v in tracks.values()))
    matched = {tracker: {cam: value for cam, value in cameras.items() if cam in common} for tracker, cameras in tracks.items()}
    fallback = not tracks['lk']
    if fallback:
        for camera, bg in background.items():
            view = bg['row']
            try:
                tracks['lk'][camera] = prepare_view(view, bg, 'stage_0_lk', times, height)
                status = 'used'
            except ValueError as error:
                status = str(error)
            audit.append(dict(view_id=view.view_id, subject=view.subject, condition=view.condition, camera=camera, tracker='stage_0_lk', status=status))
    sets = dict(lk=tracks['lk'], lk_matched=matched['lk'], cotracker=matched['cotracker'], alltracker=matched['alltracker'])
    spectra = {tracker: spectrum(views, fs) for tracker, views in sets.items() if views}
    pairs = {tracker: camera_agreement(views, fs) for tracker, views in sets.items()}
    saved_features = {method: sway_rows(trial) for method, trial in trials.items()}
    for method, prefix in [('real', 'real_'), ('baseline', 'current_'), ('archived_winner', '')]:
        actual = saved_features[method].groupby('feature').value.mean().reindex(TARGETS)
        expected = [archived[prefix + TARGET_NAMES[key]] for key in TARGETS]
        np.testing.assert_allclose(actual, expected, rtol=1e-8, atol=1e-10, err_msg=f"{row['clip_id']} {method}")
    rms_rows = saved_features['real'].query("feature == 'sway_acceleration_rms_horizontal' and value.notna()")
    windows = [slice(i, i + int(ref.n)) for ref in rms_rows.itertuples() for i in [int(np.argmin(np.abs(real['t'] - ref.start_s)))]]
    coverage = dict(height_m=height, lever_m=lever, height_source=source, lk_source='stage_0_patch' if fallback else 'archived_pelvis')
    coverage.update(lk_cameras=','.join(sets['lk']), tracker_comparison_cameras=','.join(sets['lk_matched']))
    return dict(row=row, trials=trials, archived_features=saved_features, fs=fs, times=times, spectra=spectra, pairs=pairs, windows=windows, real_rms=rms_rows.value.mean(), audit=audit, **coverage)


def export_candidate(row, trial, details, output):
    dest = output / 'candidate_imu' / row['clip_id'] / 'simulation/simulated_imu.h5'
    dest.parent.mkdir(parents=True, exist_ok=True)
    temp = dest.with_suffix('.partial.h5')
    shutil.copyfile(row['simulated_imu'], temp)
    with h5py.File(temp, 'r+') as h:
        time = h['Native/Time'][:]
        idx = np.searchsorted(time, trial['time_us'])
        np.testing.assert_array_equal(time[idx], trial['time_us'])
        sensor = h[f'Native/Sensors/{SENSOR}']
        local = trial['sensors'][SENSOR]
        for name, data in local['values'].items():
            sensor[name][idx] = data
        valid = np.zeros(len(time), dtype=bool)
        valid[idx] = trial['valid'] & local['valid']
        sensor['valid'][:] = valid
        ref = 'Stage 1 clocked pelvis tracks with camera agreement and a small-angle pendulum'
        sensor.attrs['standing_ref_file'] = ref
        h.attrs['stage_1_lumbar_candidate'] = json.dumps(details)
    os.replace(temp, dest)
    return str(dest)


def score(clip, curves, gains, trained, output):
    row, trials = clip['row'], clip['trials'].copy()
    meta = {key: row[key] for key in CLIP_KEYS}
    frozen = clip['archived_features'].copy()
    for method, tracker in METHODS.items():
        motion = predict(clip, method, curves[tracker])
        if motion is not None:
            values = pendulum(clip['times'], gains[method] * motion)
            trials[method] = lumbar_trial(trials['baseline'], values)
            frozen[method] = sway_rows(trials[method])
    items = [feature_rows(rows.to_dict('records'), meta, method) for method, rows in frozen.items()]
    coverage = meta | {key: clip[key] for key in ['height_m', 'lever_m', 'height_source', 'lk_source', 'lk_cameras', 'tracker_comparison_cameras']} | dict(file=None)
    if 'candidate' in trials:
        details = coverage | dict(gain=gains['candidate'], training_subjects=trained)
        coverage['file'] = export_candidate(row, trials['candidate'], details, output)
    real = trials.pop('real')
    signals = signal_scores(meta, real, trials)
    waveforms = {}
    if 'candidate' in trials:
        for method, trial in (('real', real), *((method, trials[method]) for method in COMPARISON)):
            sensor = trial['sensors'][SENSOR]
            valid = longest(trial['valid'] & sensor['valid'])
            if valid.stop - valid.start >= 2.5 * clip['fs']:
                waveforms[method] = sensor['values']['Accelerometer'][valid]
    return pd.concat(items, ignore_index=True), signals, coverage, waveforms


def chance_waveforms(rows):
    rng = np.random.default_rng(0)
    result = []
    for row, fs, target in rows:
        peers = [(other, rate, values) for other, rate, values in rows if other['condition'] == row['condition'] and other['subject'] != row['subject']]
        for index in rng.choice(len(peers), min(len(peers), 8), replace=False):
            other, rate, values = peers[index]
            for method in COMPARISON:
                n = min(len(target['real']), int((len(values[method]) - 1) * fs / rate) + 1)
                if n < 2.5 * fs:
                    continue
                peer = interpolate(np.arange(n) / fs, np.arange(len(values[method])) / rate, values[method])
                lo, hi = SIGNAL_BANDS['sway_wave']
                share = held_half_share(band(peer, fs, lo, hi), band(target['real'][:n], fs, lo, hi))
                result.append({key: row[key] for key in CLIP_KEYS} | dict(method=method, other_subject=other['subject'], waveform_share=share))
    return pd.DataFrame(result)


def gate(features, signals, coverage):
    tests = []
    for condition, threshold in [('eyes_open', .70), ('eyes_closed', .65)]:
        selection = features.query("condition == @condition and feature == 'sway_acceleration_rms_horizontal'").set_index('method')
        val, reference = selection.loc[['candidate', 'archived_winner'], 'icc']
        tests.append(dict(condition=condition, endpoint='horizontal_rms_icc', candidate=val, reference=reference, target=max(threshold, reference), n=int(selection.at['candidate', 'n']), passed=bool(val >= max(threshold, reference))))
        wave = signals.query("condition == @condition and band == 'sway_wave' and signal == 'Accelerometer'").set_index('method')
        val, reference = wave.loc[['candidate', 'archived_winner'], 'waveform_share']
        tests.append(dict(condition=condition, endpoint='waveform_share_0.5_to_1_Hz', candidate=val, reference=reference, target=reference, n=int(wave.at['candidate', 'participants']), passed=bool(val > reference)))
    selection = features.query("condition == 'eyes_closed' and feature == 'sway_power_AP'").set_index('method')
    val, reference = selection.loc[['candidate', 'baseline'], 'icc']
    tests.append(dict(condition='eyes_closed', endpoint='ap_power_icc', candidate=val, reference=reference, target=max(.40, reference), n=int(selection.at['candidate', 'n']), passed=bool(val > max(.40, reference))))
    complete = bool(coverage.file.notna().all())
    passed = complete and all(row['passed'] for row in tests)
    return dict(passed=passed, decision='use_shared_candidate' if passed else 'retain_archived_winners', full_clip_coverage=complete, tests=tests)


def run(output, stage_0, workers):
    catalogued = catalog().query("task == 'sway'").sort_values(['subject', 'condition'])
    clips = catalogued.to_dict('records')
    archived = pd.read_csv(SWEEP / 'best_predictions.csv').set_index(['subject', 'condition'], verify_integrity=True)
    if set(archived.index) != {(row['subject'], row['condition']) for row in clips}:
        raise ValueError('The archived winners and current standing catalog contain different clips')
    legacy = {key: [SimpleNamespace(**row) for row in group.to_dict('records')] for key, group in pd.read_csv(STANDING).groupby(['subject', 'condition'])}
    manifest = pd.read_csv(stage_0 / 'manifest.csv').query("task == 'sway' and status == 'ready'")
    inventory = {key: [SimpleNamespace(**row) for row in group.to_dict('records')] for key, group in manifest.groupby('clip_id')}
    jobs = []
    for row in clips:
        key = row['subject'], row['condition']
        jobs.append((row, archived.loc[key], legacy[key], inventory.get(row['clip_id'], []), stage_0))
    people, audit = {}, []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, clip in enumerate(pool.map(prepare, jobs), 1):
            people.setdefault(clip['row']['subject'], []).append(clip)
            audit.extend(clip.pop('audit'))
            if i % 20 == 0 or i == len(jobs):
                print(f'Prepared {i}/{len(jobs)} standing clips', flush=True)
    settings = dict(host=socket.gethostname(), device='cpu', stage_0=str(stage_0), camera_bands_hz=BANDS, code_sha256={path.name: sha256(path.read_bytes()).hexdigest() for path in HERE.glob('*.py')}, folds={})
    features, signals, coverage, waveforms = [], [], [], []
    for i, (held, held_clips) in enumerate(people.items(), 1):
        curves, gains = fit_fold(held, people, sway_signals)
        peers = sorted(set(people) - {held})
        settings['folds'][held] = dict(training_subjects=peers, gains=gains, curves={tracker: dict(retain=retain.tolist(), camera_support={k: val.tolist() for k, val in support.items()}) for tracker, (retain, support) in curves.items()})
        for clip in held_clips:
            feat, signal, cover, wave = score(clip, curves, gains, peers, output)
            features.append(feat)
            signals.extend(signal)
            coverage.append(cover)
            if len(wave) == 1 + len(COMPARISON):
                waveforms.append((clip['row'], clip['fs'], wave))
        if i % 5 == 0 or i == len(people):
            print(f'Scored {i}/{len(people)} held-out participants', flush=True)
    features, signals, coverage = pd.concat(features, ignore_index=True), pd.DataFrame(signals), pd.DataFrame(coverage)
    matched_clips = coverage.loc[coverage.file.notna(), 'clip_id']
    available = features[features.clip_id.isin(matched_clips)].assign(cohort='all')
    core = available[available.method.isin(('real', *COMPARISON))]
    paired = core.groupby(CLIP_KEYS + FEATURE_KEYS).method.transform('nunique') == len(COMPARISON) + 1
    summaries = [feature_agreement(available), feature_agreement(core[paired])]
    feature_summary = pd.concat([summaries[0][~summaries[0].method.isin(COMPARISON)], summaries[1]], ignore_index=True)
    signal_summary = summarize_signals(signals[signals.clip_id.isin(matched_clips)].assign(cohort='all'))
    matrix = feature_matrix(core)
    match = matching(matrix, COMPARISON)
    match_summary = match.groupby(['condition', 'method'], as_index=False).agg(accuracy=('correct', 'mean'), chance=('chance', 'mean'), participants=('subject', 'nunique'))
    decision = gate(feature_summary, signal_summary, coverage)
    tables = dict(coverage=coverage, view_audit=pd.DataFrame(audit), features=features, feature_agreement=feature_summary, signal_clips=signals, signal_summary=signal_summary, another_person_waveform_control=chance_waveforms(waveforms), person_matching_summary=match_summary, within_person_eye_change=within_person(matrix, COMPARISON), gate=pd.DataFrame(decision['tests']))
    for name, table in tables.items():
        table.to_csv(output / f'{name}.csv', index=False)
    for name, data in [('settings', settings), ('decision', decision)]:
        (output / f'{name}.json').write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    print(tables['gate'].to_string(index=False))
    print(f"Stage 1 decision: {decision['decision']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage-0', type=Path, default=RUN)
    parser.add_argument('--output', type=Path, default=TRACKING_CACHE / 'stage_1/results')
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / 'run.lock').open('a') as lock:
        flock(lock, LOCK_EX | LOCK_NB)
        run(args.output.resolve(), args.stage_0.resolve(), args.workers)


if __name__ == '__main__':
    main()
