"""Compare the routed and simulated virtual IMUs on matched clips and held-out pairs."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from classification_predictio_task.algorithms.Claude_suggestion_FPF import evaluate as ev
from classification_predictio_task.algorithms.Claude_suggestion_FPF.paths import DATA_ROOT, RESULTS
from classification_predictio_task.algorithms.Claude_suggestion_FPF.signals import TASKS
from classification_predictio_task.algorithms.Claude_suggestion_FPF.virtual_IMU.paths import PACKAGE, ROOT
from reconstruct_sensors_by_camera.virtual_imu import SENSORS
from .verify import check_tables


ROUTER = ROOT.parents[1] / 'paper_alltracker'
SIM = ROUTER.parent / 'gvhmr_wimusim'
REPORTS = RESULTS / 'virtual_IMU'
SIGNALS = ['Accelerometer', 'Gyroscope', 'Orientation', 'Angles']
KEYS = ['clip_id', 'subject', 'task', 'condition', 'cohort']


def inventory(folder, suffix):
    local = PACKAGE / 'local' / suffix
    main = REPORTS / suffix / 'main_run'
    manifest = json.loads((local / 'manifest.json').read_text())
    protocol = json.loads((main / 'protocol.json').read_text())
    completion = json.loads((main / 'completion.json').read_text())
    assert Path(manifest['root']) == folder / 'virtual_imu' and manifest == protocol['virtual_inputs']
    assert completion['signature'] == protocol['signature'] and completion['status'] == 'complete'
    for root, files in [(folder, manifest['input_sha256']), (local, manifest['files']), (main, completion['reports']), (DATA_ROOT, protocol['original_inputs'])]:
        for name, digest in files.items():
            assert ev.sha256(root / name) == digest, root / name
    clips = pd.read_csv(folder / 'virtual_imu_catalog.csv', float_precision='round_trip')
    files = pd.read_csv(local / 'recordings.csv')
    assert set(map(Path, clips.virtual_imu)) == set((folder / 'virtual_imu').rglob('*.h5'))
    files['task'] = files.task.map({k: v[0] for k, v in TASKS.items()})
    rows = clips.merge(files[KEYS + ['path', 'sha256', 'windows']], on=KEYS, validate='one_to_one')
    assert len(rows) == len(clips) == len(files) and rows.path.equals(rows.virtual_imu)
    return rows.drop(columns='path').set_index('clip_id').sort_index()


def check_clip(job):
    row, choices, replay = job
    name = row['clip_id']
    # The reconstruction project's trusted local cache contains all four candidates before routing.
    candidates, _, _ = pd.read_pickle(ROUTER / 'work' / (name + '.pkl'))
    assert set(choices) == {(sid, signal) for sid in SENSORS for signal in SIGNALS[:2]}
    data = []
    with ExitStack() as stack:
        a, b = [stack.enter_context(h5py.File(row['virtual_imu' + suffix])) for suffix in ['_a', '_b']]
        assert a.attrs['reconstruction'] == 'AllTracker four-candidate waveform-loss router'
        assert b.attrs['reconstruction'] == 'GVHMR + WIMUSim'
        for file, suffix in [(a, '_a'), (b, '_b')]:
            assert ev.sha256(file.filename) == row['sha256' + suffix]
            assert file.attrs['imu_source'] == file.filename and file.attrs['source_body'] == row['source_body']
            assert file.attrs['clip_id'] == name and set(file['Native/Sensors']) == set(SENSORS)
            alignment = json.loads(file.attrs['alignment_metadata'])
            assert all(alignment[key] == row[key] for key in ['subject', 'task', 'condition'])
        settings = json.loads(b.attrs['simulation_provenance'])
        assert ev.sha256(settings['motion']) == settings['motion_sha256']
        assert ev.sha256(row['source_body']) == b.attrs['source_body_sha256']
        fresh = None
        if replay:
            relative = Path(b.filename).relative_to(SIM)
            fresh = stack.enter_context(h5py.File(replay / relative))
            assert not Path(fresh.filename).samefile(b.filename)
            assert fresh.attrs['clip_id'] == name and fresh.attrs['reconstruction'] == b.attrs['reconstruction']
        for clock in ['Time', 'timestamps', 'u', 'valid']:
            key = 'Native/' + clock
            t = a[key][:]
            assert len(t) == row['samples'] and (t.all() if clock == 'valid' else np.all(np.diff(t) > 0))
            np.testing.assert_array_equal(t, b[key][:])
            if fresh:
                np.testing.assert_array_equal(t, fresh[key][:])
        indices_match = np.array_equal(a['Native/source_sample_index'][:], b['Native/source_sample_index'][:])
        if not indices_match:
            with h5py.File(row['source_body']) as body:
                valid = body['Native/valid'][:]
                np.testing.assert_array_equal(b['Native/source_sample_index'][:], np.flatnonzero(valid))
                np.testing.assert_array_equal(b['Native/Time'][:], body['Native/Time'][:][valid])
        for sid, (site, *_) in SENSORS.items():
            key = 'Native/Sensors/' + sid
            left, right = a[key], b[key]
            assert left.attrs['position'] == right.attrs['position'] == site
            assert left['valid'][:].all() and right['valid'][:].all()
            for signal in SIGNALS:
                route = signal if signal == 'Accelerometer' else 'Gyroscope'
                attr = route.lower() + '_pathway'
                path = choices[sid, route]
                assert left.attrs[attr] == path and attr not in right.attrs
                x, y = left[signal][:], right[signal][:]
                assert np.isfinite(x).all() and np.isfinite(y).all()
                np.testing.assert_array_equal(x, candidates[path][sid][signal])
                if fresh:
                    np.testing.assert_array_equal(y, fresh[key][signal][:])
                error = np.abs(y - candidates['body'][sid][signal]).max()
                diff = x - y
                peaks = [np.linalg.norm(v, axis=1).max() for v in (x, y)] if signal == 'Accelerometer' else [np.nan, np.nan]
                data.append((name, sid, site, signal, path, indices_match, error, np.abs(diff).max(), np.sqrt(np.mean(diff**2)), *peaks))
    return data


def signals(workers, replay):
    if replay and replay.resolve() == SIM.resolve():
        raise ValueError('Use a separate simulation replay directory.')
    a, b = inventory(ROUTER, ''), inventory(SIM, SIM.name)
    shared = b.columns.difference(['virtual_imu', 'sha256'])
    pd.testing.assert_frame_equal(a[shared], b[shared], check_exact=True)
    pairs = a.join(b[['virtual_imu', 'sha256']], lsuffix='_a', rsuffix='_b').reset_index()
    routes = pd.read_csv(ROUTER / 'routes.csv.gz', dtype={'sensor': str})
    assert len(routes) == len(pairs) * 2 * len(SENSORS)
    assert len(routes.merge(pairs[KEYS], on=KEYS, validate='many_to_one')) == len(routes)
    evaluation = set(pairs.loc[pairs.cohort.eq('evaluation'), 'subject'])
    for row in routes.itertuples():
        if row.router == 'insufficient track support':
            assert row.pathway == 'body' and pd.isna(row.training_subjects)
        else:
            assert set(row.training_subjects.split(',')) == evaluation - {row.subject}
    choices = {k: g.set_index(['sensor', 'signal']).pathway.to_dict() for k, g in routes.groupby('clip_id')}
    jobs = [(row, choices[row['clip_id']], replay) for row in pairs.to_dict('records')]
    with ProcessPoolExecutor(workers) as pool:
        data = [item for batch in pool.map(check_clip, jobs) for item in batch]
    cols = ['clip_id', 'sensor', 'site', 'signal', 'route', 'same_source_indices', 'body_replay_error', 'max_abs_diff', 'rmse']
    cols += ['routed_peak_acceleration', 'simulated_peak_acceleration']
    table = pd.DataFrame(data, columns=cols)
    errors = table.groupby(['clip_id', 'signal']).body_replay_error.max().unstack()
    reference = pd.read_csv(SIM / 'verified_signal_files.csv', float_precision='round_trip').set_index('clip_id')
    for signal in SIGNALS:
        np.testing.assert_array_equal(errors[signal], reference.loc[errors.index, 'max_delta_' + signal])
    return table.merge(pairs[KEYS + ['samples', 'windows']], on='clip_id', validate='many_to_one')


def rankings(folder):
    check_tables(folder)
    table = pd.read_csv(folder / 'pairs.csv', float_precision='round_trip')
    observed = table.query("analysis == 'paired' and label == 'prior2' and arm == 'embedding+features'").copy()
    counts = pd.read_csv(DATA_ROOT / 'labels.csv').set_index('subject').previous_count
    assert counts.loc[observed.case].ge(2).all() and counts.loc[observed.control].lt(2).all()
    score = np.sign(observed.p_case - observed.p_control) * .5 + .5
    np.testing.assert_array_equal(score, observed.correct)
    return observed.set_index(['task', 'modality', 'case', 'control']).sort_index()


def comparison(table):
    a, b = rankings(REPORTS / 'main_run'), rankings(REPORTS / SIM.name / 'main_run')
    pd.testing.assert_index_equal(a.index, b.index)
    video = a.index.get_level_values('modality') == 'video'
    pd.testing.assert_frame_equal(a[video], b[video], check_exact=True)
    results = []
    for task, (movement, condition) in TASKS.items():
        clips = table[table.task.eq(movement) & table.condition.eq(condition) & table.signal.eq('Accelerometer')]
        for modality in ['imu', 'video', 'combined']:
            left, right = a.loc[task, modality, :, :], b.loc[task, modality, :, :]
            cases = set(left.index.get_level_values('case'))
            controls = set(left.index.get_level_values('control'))
            assert len(cases) == 6 and len(left) == len(cases) * len(controls)
            used = clips[clips.subject.isin(cases | controls) & clips.windows.gt(0)]
            assert set(used.subject) == cases | controls
            row = dict(task=task, modality=modality, participants=len(cases | controls), pairs=len(left))
            row.update(encoder_traces=len(used), body=int(used.route.eq('body').sum()), identical=int(used.max_abs_diff.eq(0).sum()))
            row.update(routed_auc=left.correct.mean(), simulated_auc=right.correct.mean(), changed_pairs=int(left.correct.ne(right.correct).sum()))
            results.append(row)
    return pd.DataFrame(results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--replay', type=Path, help='Optional new output from gvhmr_wimusim.py for exact signal comparison')
    parser.add_argument('--output', type=Path, default=REPORTS / 'source_audit')
    args = parser.parse_args()
    table = signals(args.workers, args.replay)
    outcomes = comparison(table)
    args.output.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output / 'signals.csv.gz', index=False)
    outcomes.to_csv(args.output / 'prior2.csv', index=False)
    table['body'] = table.route.eq('body')
    table['equal'] = table.max_abs_diff.eq(0)
    print(table.groupby(['task', 'condition', 'signal']).agg(traces=('route', 'size'), body=('body', 'sum'), identical=('equal', 'sum'), max_error=('body_replay_error', 'max')))
    peaks = table[table.task.eq('sway') & table.routed_peak_acceleration.gt(20)]
    print(peaks[['clip_id', 'site', 'route', 'routed_peak_acceleration', 'simulated_peak_acceleration']].to_string(index=False))


if __name__ == '__main__':
    main()
