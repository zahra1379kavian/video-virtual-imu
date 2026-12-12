"""Export and score Stage 2 standing IMUs on the frozen paired clips."""

from study_paths import TRACKING_CACHE

import argparse
from concurrent.futures import ProcessPoolExecutor
from fcntl import LOCK_EX, LOCK_NB, flock
from hashlib import sha256
import json
from pathlib import Path
import socket

import numpy as np
import pandas as pd

from motion import FEET, standing_values
from simulate_track_imu import split_jobs, variant
from shared.evaluation import BANDS, CLIP_KEYS, agreement, band, load_pair, longest, rms
from shared.inputs import PARTS, RUN, catalog
from shared.person_metrics import coordination_rows
from shared.scoreboard import run_scoreboard, shared_validity
from tracker_benchmark.standing import CHEST, LUMBAR, SITES, calibration, camera_inputs, write_imu

HERE = Path(__file__).resolve().parent
STAGE_1 = TRACKING_CACHE / 'stage_1/results/decision.json'


def prepare(job):
    row, views, source = job
    real, base = load_pair(row)
    patches, _, levers, _ = camera_inputs(row, views, source, base['video_t'])
    return row, patches, levers, calibration(real, base, patches, levers)


def export(job):
    row, patches, levers, gains, output = job
    real, base = load_pair(row)
    path = output / 'virtual_imu' / row['clip_id'] / 'simulation/simulated_imu.h5'
    changes, lumbar_only = write_imu(path, row, base, real, patches, levers, gains)
    meta = {key: row[key] for key in CLIP_KEYS}
    stage_2 = variant(lumbar_only, changes)
    trials = shared_validity(dict(real=real, baseline=base, archived_lumbar_only=lumbar_only, candidate=stage_2))
    coordination = coordination_rows(meta, trials, trials['real']['valid'])
    rates = [entry for entry in coordination if 'chest_to_lumbar_rate' in entry]
    sensors = [meta | dict(sensor=sid, reconstructed=sid in changes or sid == LUMBAR, gain=gains.get(sid), lever_m=levers[sid]) for sid in PARTS]
    shared = shared_tilt_scores(meta, trials, patches[LUMBAR], levers[LUMBAR], gains.get(LUMBAR, 1.), changes)
    return sensors, rates, shared


def shared_tilt_scores(meta, trials, lumbar, lever, gain, changes):
    rows = []
    if lumbar is None:
        return rows
    real, base, candidate = [trials[method] for method in ['real', 'baseline', 'candidate']]
    dt, fs = np.diff(base['video_t']), base['fs']
    for sid in sorted(changes.keys() & real['sensors'].keys() - set(FEET.values())):
        sensors = [trial['sensors'][sid] for trial in [real, base, candidate]]
        sl = longest(sensors[0]['valid'])
        if sl.stop - sl.start < 2.5 * fs:
            continue
        names = ['real', 'baseline', 'independent_tilt', 'shared_tilt']
        values = [sensor['values']['Accelerometer'][sl] for sensor in sensors]
        control = standing_values(sensors[1]['values'], lumbar, lever, dt, gain)
        values.append(control['Accelerometer'][sl])
        rows.extend(meta | dict(sensor=sid, method=name, sway_rms=rms(band(value, fs, *BANDS['slow']))) for name, value in zip(names, values))
    return rows


def gates(output, coverage, rates):
    raw = pd.read_csv(output / 'scoreboard/signal_clips.csv', dtype={'sensor': str})
    raw = raw.query("band == 'slow' and signal == 'Accelerometer' and sensor in @SITES").merge(coverage[['clip_id', 'sensor', 'reconstructed']], on=['clip_id', 'sensor'], validate='many_to_one')
    tested = []
    for (condition, sensor), rows in raw.groupby(['condition', 'sensor']):
        matched = rows[rows.reconstructed].pivot(index='subject', columns='method', values='virtual_rms').dropna()
        actual = rows.groupby('subject').real_rms.first()
        real = actual.loc[matched.index]
        peer_mean = (actual.sum() - real) / (len(actual) - 1)
        baseline, candidate = [agreement(real, matched[method]) for method in ['baseline', 'candidate']]
        peer_error = float((real - peer_mean).abs().mean())
        passed = candidate['icc'] > baseline['icc'] and candidate['mae'] < peer_error
        tested.append(dict(condition=condition, sensor=sensor, site=SITES[sensor], n=len(matched), available_real=len(actual), baseline_icc=baseline['icc'], candidate_icc=candidate['icc'], candidate_mae=candidate['mae'], other_person_mae=peer_error, passed=passed))
    with_sternum = set(coverage.loc[coverage.sensor.eq(CHEST) & coverage.reconstructed, 'clip_id'])
    merged = rates[rates.clip_id.isin(with_sternum)].pivot(index=['condition', 'subject'], columns='method', values='chest_to_lumbar_rate').dropna()
    coordination = []
    for condition, values in merged.groupby('condition'):
        medians = values.median()
        errors = values.sub(values.real, axis=0).abs().mean()
        coordination.append(dict(condition=condition, n=len(values), real_median=medians.real, baseline_median=medians.baseline, lumbar_only_median=medians.archived_lumbar_only, candidate_median=medians.candidate, baseline_mae=errors.baseline, lumbar_only_mae=errors.archived_lumbar_only, candidate_mae=errors.candidate, passed=errors.candidate < errors.baseline))
    return pd.DataFrame(tested), pd.DataFrame(coordination)


def run(output, source, decision_path, workers):
    decision = json.loads(decision_path.read_text())
    if decision['decision'] != 'retain_archived_winners':
        raise ValueError('The Stage 2 protocol expects the archived eye-specific lumbar winners.')
    clips = catalog().query("task == 'sway'").sort_values(['subject', 'condition'])
    manifest = source / 'manifest.csv'
    jobs = split_jobs(clips, pd.read_csv(manifest), source)
    with ProcessPoolExecutor(workers) as pool:
        prepared = list(pool.map(prepare, jobs))
        samples = [dict(subject=row['subject'], sensor=sid, ratio=ratio) for row, _, _, ratios in prepared for sid, ratio in ratios.items()]
        person_ratios = pd.DataFrame(samples).groupby(['subject', 'sensor']).ratio.median().reset_index()
        fits = {subject: person_ratios[person_ratios.subject.ne(subject)].groupby('sensor').ratio.median().clip(.12, 2.).to_dict() for subject in sorted(clips.subject.unique())}
        exports = [(row, patches, levers, fits[row['subject']], output) for row, patches, levers, _ in prepared]
        coverage, rates, ablation = [], [], []
        print(f'Prepared {len(exports)} standing clips', flush=True)
        for sensors, ratios, shared in pool.map(export, exports):
            coverage.extend(sensors)
            rates.extend(ratios)
            ablation.extend(shared)
    coverage, rates = pd.DataFrame(coverage), pd.DataFrame(rates)
    coverage.to_csv(output / 'reconstruction_coverage.csv', index=False)
    rates.to_csv(output / 'chest_lumbar_clips.csv', index=False)
    rod = pd.DataFrame(ablation)
    rod.to_csv(output / 'shared_tilt_clips.csv', index=False)
    comparison = []
    for (condition, sensor), rows in rod.groupby(['condition', 'sensor']):
        matched = rows.pivot(index='subject', columns='method', values='sway_rms').dropna()
        for method in ['baseline', 'independent_tilt', 'shared_tilt']:
            comparison.append(dict(condition=condition, sensor=sensor, method=method) | agreement(matched.real, matched[method]))
    pd.DataFrame(comparison).to_csv(output / 'shared_tilt_summary.csv', index=False)
    print(f'Exported {len(exports)} native-clock all-sensor files', flush=True)
    run_scoreboard(output / 'virtual_imu', output / 'scoreboard', workers)
    sites, coordination = gates(output, coverage, rates)
    sites.to_csv(output / 'sensor_gate.csv', index=False)
    coordination.to_csv(output / 'coordination_gate.csv', index=False)
    passed = len(sites) == 2 * len(SITES) and sites.passed.all() and len(coordination) == 2 and coordination.passed.all()
    paths = [Path(__file__), HERE / 'standing.py', HERE.parent / 'motion.py', manifest, decision_path]
    hashes = {path.name: sha256(path.read_bytes()).hexdigest() for path in paths}
    settings = dict(lumbar=decision['decision'], clips=len(exports), participants=len(fits), host=socket.gethostname(), device='cpu', stage_0=str(source), sha256=hashes, cross_validation='leave_one_participant_out', gains=fits, passed=bool(passed))
    (output / 'settings.json').write_text(json.dumps(settings, indent=2, allow_nan=False) + '\n')
    print(sites.to_string(index=False), coordination.to_string(index=False), f'Stage 2 gate passed = {passed}', sep='\n', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage-0', type=Path, default=RUN)
    parser.add_argument('--stage-1-decision', type=Path, default=STAGE_1)
    parser.add_argument('--output', type=Path, default=TRACKING_CACHE / 'stage_2/results')
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / 'run.lock').open('a') as lock:
        flock(lock, LOCK_EX | LOCK_NB)
        run(args.output.resolve(), args.stage_0.resolve(), args.stage_1_decision.resolve(), args.workers)


if __name__ == '__main__':
    main()
