"""Score a folder of virtual IMUs on the frozen paired clips."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from fcntl import LOCK_EX, flock
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from .evaluation import CLIP_KEYS, SIG_KEYS, band, check_paired_samples, extract_features, feature_agreement, feature_rows, full_record, held_half_share, load_pair, load_paired_clip, longest, signal_scores, summarize_signals
from .inputs import PARTS, RUN, catalog
from .person_metrics import coordination_rows, feature_matrix, matching, within_person

METHODS = ('baseline', 'candidate')
SIGNALS = ('Accelerometer', 'Gyroscope')
SIGNAL_VALUES = ['method', 'seconds', 'real_rms', 'virtual_rms', 'size_ratio', 'waveform_share', 'aligned_correlation']
COORDINATION_VALUES = ['angular_speed_correlation', 'chest_to_lumbar_rate', 'arm_leg_lag_s', 'arm_leg_peak_correlation']


def find_inputs(folder, clips):
    paths = {}
    for clip_id in clips.clip_id:
        formats = [folder / clip_id / 'simulation/simulated_imu.h5', folder / f'{clip_id}.h5']
        found = [path for path in formats if path.is_file()]
        if len(found) > 1:
            raise ValueError(f'Multiple candidate files for {clip_id}')
        if found:
            paths[clip_id] = found[0]
    if not paths:
        raise ValueError(f'No catalogued virtual IMUs in {folder}')
    return paths


def shared_validity(trials):
    valid = np.logical_and.reduce([trial['valid'] for trial in trials.values()])
    sensors = {}
    for sensor in trials['real']['sensors'].keys() & trials['baseline']['sensors'].keys():
        data = [trial['sensors'][sensor] for trial in trials.values()]
        masks = [entry['valid'] & np.logical_and.reduce([np.isfinite(entry['values'][signal]).all(1) for signal in SIGNALS]) for entry in data]
        sensors[sensor] = valid & np.logical_and.reduce(masks)
    return {method: trial | dict(valid=valid, sensors={sid: data | dict(valid=sensors[sid]) for sid, data in trial['sensors'].items() if sid in sensors}) for method, trial in trials.items()}


def other_person_scores(meta, real, peers, other_subject):
    rows = []
    fs = real['fs']
    peer_fs = peers['baseline']['fs']
    common = np.logical_and.reduce([trial['valid'] for trial in peers.values()])
    sensors = set(PARTS).intersection(real['sensors'], *(trial['sensors'] for trial in peers.values()))
    for sensor in sorted(sensors):
        for signal in SIGNALS:
            ref = real['sensors'][sensor]
            target = ref['values'][signal][longest(ref['valid'])]
            entries = [trial['sensors'][sensor] for trial in peers.values()]
            values = [entry['values'][signal] for entry in entries]
            valid = common & np.logical_and.reduce([entry['valid'] & np.isfinite(x).all(1) for entry, x in zip(entries, values)])
            span = longest(valid)
            length = span.stop - span.start
            n = min(len(target), max(0, 1 + int((length - 1) * fs / peer_fs)))
            if n < 2.5 * fs:
                continue
            sample, source = np.arange(n) / fs, np.arange(length) / peer_fs
            aligned = [np.column_stack([np.interp(sample, source, column) for column in x[span].T]) for x in values]
            raw = np.stack([target[:n], *aligned], axis=1)
            for name, lo, hi in [('slow', .1, 1.), ('mid', 1., 3.), ('high', 3., 6.)]:
                reference, *estimates = band(raw, fs, lo, hi).transpose(1, 0, 2)
                for method, estimate in zip(peers, estimates):
                    share = held_half_share(estimate, reference)
                    rows.append(meta | dict(sensor=sensor, signal=signal, band=name, method=method, other_subject=other_subject, seconds=n / fs, waveform_share=share))
    return rows


def score_clip(job):
    row, path, peer, scratch = job
    meta = {key: row[key] for key in CLIP_KEYS}
    real, baseline = load_pair(row)
    candidate = load_paired_clip(row, path)
    check_paired_samples(real, candidate, path)
    for key in ['subject', 'task', 'condition']:
        if candidate[key] != baseline[key]:
            raise ValueError(f'{path} has {key}={candidate[key]!r}, expected {baseline[key]!r}')
    missing = set(baseline['sensors']) - set(candidate['sensors'])
    if missing:
        raise ValueError(f'{path} is missing sensor groups {sorted(missing)}')
    trials = shared_validity(dict(real=real, baseline=baseline, candidate=candidate))
    real = trials['real']
    scores = signal_scores(meta, real, {method: trials[method] for method in METHODS})
    features = []
    for method, trial in trials.items():
        rows, _ = extract_features(trial, scratch / row['clip_id'] / method)
        features.append(feature_rows(rows, meta, method))
    coordination = coordination_rows(meta, trials, real['valid'], include_timing=True)
    null = []
    if peer is not None:
        other, other_path = peer
        peers = {method: load_paired_clip(other, file) for method, file in zip(METHODS, [other['simulated_imu'], other_path])}
        check_paired_samples(peers['baseline'], peers['candidate'], other_path)
        null = other_person_scores(meta, real, peers, other['subject'])
    return scores, pd.concat(features, ignore_index=True), coordination, null


def jobs_for(clips, paths, scratch):
    for _, group in clips.groupby(['task', 'condition', 'cohort']):
        records = group.to_dict('records')
        for row in records:
            peers = [other for other in records if other['subject'] != row['subject']]
            other = min(peers, key=lambda x: abs(x['paired_duration_s'] - row['paired_duration_s']), default=None)
            peer = (other, paths[other['clip_id']]) if other else None
            yield row, paths[row['clip_id']], peer, scratch


def run_scoreboard(folder, output, workers):
    catalogued = catalog()
    paths = find_inputs(folder, catalogued)
    clips = catalogued[catalogued.clip_id.isin(paths)]
    scores, features, coordination, null = [], [], [], []
    variability_clips = clips[clips.task.isin(['sway', 'walk'])]
    recordings = variability_clips.drop_duplicates('real_aligned_imu')
    print(f'Scoring {len(clips)} of {len(catalogued)} catalogued clips', flush=True)
    with TemporaryDirectory() as directory, ProcessPoolExecutor(workers) as pool:
        scratch = Path(directory)
        for i, (signal, feature, coord, control) in enumerate(pool.map(score_clip, jobs_for(clips, paths, scratch)), 1):
            scores.extend(signal)
            features.append(feature)
            coordination.extend(coord)
            null.extend(control)
            if i % 40 == 0 or i == len(clips):
                print(f'Scored {i}/{len(clips)} clips', flush=True)
        full = list(pool.map(full_record, [(row, scratch) for row in recordings.to_dict('records')]))
    tables = {}
    tables['signal_clips'] = pd.DataFrame(scores, columns=SIG_KEYS + SIGNAL_VALUES)
    summary = summarize_signals(tables['signal_clips'])
    acceleration = summary[summary.signal.eq('Accelerometer')]
    tables['signal_summary'] = summary
    tables['acceleration_size_ratio'] = acceleration.loc[acceleration.band.eq('size'), ['task', 'condition', 'cohort', 'sensor', 'method', 'size_ratio', 'participants']]
    tables['acceleration_waveform_share'] = acceleration.loc[acceleration.band.isin(['slow', 'mid', 'high']), ['task', 'condition', 'cohort', 'sensor', 'method', 'band', 'waveform_share', 'participants']]
    tables['another_person_waveform_control'] = pd.DataFrame(null, columns=SIG_KEYS + ['method', 'other_subject', 'seconds', 'waveform_share']).sort_values(SIG_KEYS + ['method'])
    tables['features'] = feature_table = pd.concat(features, ignore_index=True)
    tables['feature_agreement'] = feature_agreement(feature_table)
    tables['person_matching'] = people = matching(feature_matrix(feature_table, by_clip=True), METHODS)
    tables['person_matching_summary'] = people.groupby(['task', 'condition', 'method'], as_index=False).agg(accuracy=('correct', 'mean'), chance=('chance', 'mean'), clips=('clip_id', 'size'), people=('subject', 'nunique'))
    tables['within_person_eye_change'] = within_person(feature_matrix(feature_table), METHODS)
    variability = feature_table
    if full:
        full = pd.concat(full, ignore_index=True).drop(columns='clip_id')
        full = full.merge(variability_clips[['clip_id', 'real_aligned_imu']], left_on='recording', right_on='real_aligned_imu').drop(columns=['recording', 'real_aligned_imu'])
        variability = pd.concat([feature_table, full], ignore_index=True)
    stride = variability.task.eq('walk') & variability.feature.isin(['stride_time_sd', 'stride_time_cv'])
    sway = variability.task.eq('sway') & variability.feature.str.contains(r'rms|variability|_sd$', case=False)
    tables['variability_agreement'] = feature_agreement(variability[stride | sway])
    lag_keys = CLIP_KEYS + ['sensor', 'other']
    coord_keys = lag_keys + ['method']
    metrics = COORDINATION_VALUES[:2]
    coord = pd.DataFrame([r for r in coordination if 'arm_leg_lag_s' not in r], columns=coord_keys + metrics)
    coord = coord.groupby(coord_keys, as_index=False)[metrics].first()
    ref = coord[coord.method.eq('real')].drop(columns='method').rename(columns={key: f'real_{key}' for key in metrics})
    tables['coordination'] = coord.merge(ref, on=lag_keys, how='left')
    tables['coordination_summary'] = coord.groupby(['task', 'condition', 'cohort', 'sensor', 'other', 'method'], as_index=False)[metrics].median()
    timing = pd.DataFrame([r for r in coordination if 'arm_leg_lag_s' in r], columns=coord_keys + COORDINATION_VALUES[2:])
    ref = timing[timing.method.eq('real')][lag_keys + ['arm_leg_lag_s']].rename(columns={'arm_leg_lag_s': 'real_lag_s'})
    timing = timing.merge(ref, on=lag_keys, how='left')
    tables['arm_leg_timing'] = timing.assign(lag_error_s=(timing.arm_leg_lag_s - timing.real_lag_s).abs())
    coverage = catalogued[CLIP_KEYS].assign(candidate_path=catalogued.clip_id.map(paths).fillna(''))
    tables['scoreboard_coverage'] = coverage.assign(status=np.where(coverage.candidate_path.ne(''), 'scored', 'no_candidate'), waveform_rows=coverage.clip_id.map(tables['signal_clips'].groupby('clip_id').size()).fillna(0).astype(int))
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as staging, (output / '.scoreboard.lock').open('a') as lock:
        for name, table in tables.items():
            table.to_csv(Path(staging) / f'{name}.csv', index=False)
        flock(lock, LOCK_EX)
        for path in Path(staging).iterdir():
            path.replace(output / path.name)
    print(f'Scoreboard written to {output}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('virtual_imus', type=Path, help='Folder containing files named by catalogued clip ID')
    parser.add_argument('--output', type=Path, default=RUN / 'scoreboard')
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    run_scoreboard(args.virtual_imus, args.output, args.workers)
