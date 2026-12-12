"""Phase 1, step 5 (Gate 1): the shared converter, extraction and pooling must reproduce R0.

Part 1  R0's saved virtual IMU files are sent through `converter.to_native` + `export_unit`,
        then through the frozen extraction, pooling and classifier. Every saved number must come
        back with a difference of at most 1e-12.
Part 2  A synthetic band-limited signal at 30 Hz goes through the converter. It must come out
        unchanged except for interpolation error, and survive the file round trip exactly.

Usage:  $PY -m route_comparison.gate1 --scope dev --workers 24
        $PY -m route_comparison.gate1 --scope eval --workers 24
"""
import argparse
import shutil
import tempfile

import numpy as np
import pandas as pd

from . import converter, harness, manifest, paths

ROUTE = 'R0_check'
TOLERANCE = 1e-12


def build_units(scope):
    clips = manifest.load('clips', scope)
    folders = []
    for row in clips.itertuples():
        folder = harness.unit_folder(ROUTE, scope, 'clips', row.clip_id)
        folders.append(folder)
        if (folder / 'simulation/simulated_imu.h5').is_file():
            continue
        if folder.exists():
            shutil.rmtree(folder)
        r0 = paths.Path(row.r0_folder)
        times, sensors, provenance = converter.read_exported(r0 / 'simulation/simulated_imu.h5')
        native = converter.to_native(times, sensors, times)       # same time base: passes through unchanged
        converter.export_unit(folder, paths.read_json(r0 / 'clip.json'), times, native,
                              dict(route=ROUTE, unit=row.clip_id, source=str(r0), r0_provenance=provenance), edge_guard=.25)
    return clips, folders


def table_difference(saved, new, label):
    """Largest absolute difference between two CSV tables; text cells must be identical."""
    a, b = pd.read_csv(saved, low_memory=False), pd.read_csv(new, low_memory=False)
    if a.shape != b.shape or list(a.columns) != list(b.columns):
        return dict(table=label, identical_shape=False, max_abs_difference=np.inf, text_mismatches=-1)
    worst, text = 0.0, 0
    for column in a.columns:
        if column in ('clip', 'source'):                          # folder and file paths differ by design
            continue
        if a[column].dtype == bool or b[column].dtype == bool:    # flags such as detection_counts_match
            text += int((a[column].astype(str) != b[column].astype(str)).sum())
            continue
        x, y = pd.to_numeric(a[column], errors='coerce'), pd.to_numeric(b[column], errors='coerce')
        numeric = x.notna() & y.notna()
        if numeric.any():
            worst = max(worst, float(np.max(np.abs(x[numeric].to_numpy(float) - y[numeric].to_numpy(float)))))
        other = ~numeric
        text += int((a.loc[other, column].astype(str) != b.loc[other, column].astype(str)).sum())
    return dict(table=label, identical_shape=True, max_abs_difference=worst, text_mismatches=text)


def regression(scope, workers):
    clips, folders = build_units(scope)
    results = harness.extract_all(folders, workers)
    seconds = [r['seconds'] for r in results if 'seconds' in r]
    rows = []
    for row, folder in zip(clips.itertuples(), folders):
        r0 = paths.Path(row.r0_folder)
        for name in ['simulated_features', 'real_features', 'feature_comparison', 'signal_comparison',
                     'simulated_temporal', 'simulated_strides', 'real_temporal', 'real_strides']:
            rows.append(dict(clip_id=row.clip_id, **table_difference(r0 / f'comparison/{name}.csv', folder / f'comparison/{name}.csv', name)))
    per_clip = pd.DataFrame(rows)
    output = harness.route_root(ROUTE, scope) / 'clips_pooled'
    harness.pool(folders, output, scope)
    saved = paths.scope_root(scope)
    pooled = [table_difference(saved / 'report/primary_by_participant.csv', output / 'report/primary_by_participant.csv', 'primary_by_participant'),
              table_difference(saved / 'report/primary_agreement.csv', output / 'report/primary_agreement.csv', 'primary_agreement')]
    if (saved / 'secondary_agreement.csv').is_file():
        pooled.append(table_difference(saved / 'secondary_agreement.csv', output / 'secondary_agreement.csv', 'secondary_agreement'))
    if scope == 'eval':
        pooled.append(table_difference(saved / 'classification/predictions.csv', output / 'classification/predictions.csv', 'classifier_predictions'))
        a, b = paths.read_json(saved / 'classification/results.json'), paths.read_json(output / 'classification/results.json')
        difference = max(abs(a['experiments'][k]['auc'] - b['experiments'][k]['auc']) for k in a['experiments'])
        pooled.append(dict(table='classifier_auc', identical_shape=True, max_abs_difference=difference, text_mismatches=0))
    pooled = pd.DataFrame(pooled)
    return per_clip, pooled, seconds


def synthetic_round_trip():
    """30 Hz band-limited test signal -> 128 Hz: only interpolation error; file round trip exact."""
    rng = np.random.default_rng(20261110)
    duration, source_rate = 10.0, 30.0
    frequencies = np.array([0.4, 1.1, 2.3, 3.7, 5.2])              # all below the 6 Hz motion band
    amplitudes, phases = rng.uniform(.2, 1, (3, 5)), rng.uniform(0, 2 * np.pi, (3, 5))

    def signal(t):
        return np.stack([(amplitudes[axis] * np.sin(2 * np.pi * frequencies * t[:, None] + phases[axis])).sum(1) for axis in range(3)], axis=1)

    source = np.arange(int(duration * source_rate) + 1) / source_rate
    target = np.arange(.25, duration - .25, 1 / paths.NATIVE_RATE_HZ)
    angle = .3 * np.sin(2 * np.pi * .5 * source)
    quaternion = np.column_stack([np.cos(angle / 2), np.zeros_like(angle), np.zeros_like(angle), np.sin(angle / 2)])
    sensors = {sid: dict(acceleration=signal(source) + [0, 0, 9.80665], gyroscope=signal(source + .1), orientation=quaternion) for sid in paths.SENSOR_SITES}
    native = converter.to_native(source, sensors, target)
    truth_angle = .3 * np.sin(2 * np.pi * .5 * target)
    truth_q = np.column_stack([np.cos(truth_angle / 2), np.zeros_like(truth_angle), np.zeros_like(truth_angle), np.sin(truth_angle / 2)])
    errors = dict(acceleration=float(np.max(np.abs(native['6360']['acceleration'] - signal(target) - [0, 0, 9.80665]))),
                  gyroscope=float(np.max(np.abs(native['6360']['gyroscope'] - signal(target + .1)))),
                  orientation=float(np.max(np.abs(native['6360']['orientation'] - truth_q))),
                  quaternion_norm=float(np.max(np.abs(np.linalg.norm(native['6360']['orientation'], axis=1) - 1))))
    # The same data must come back from the file bit for bit, on real recorded timestamps.
    clip = manifest.load('clips', 'dev').iloc[0]
    base = paths.read_json(paths.Path(clip.r0_folder) / 'clip.json')
    times = converter.native_times(clip.aligned, clip.paired_start_s, clip.paired_start_s + 4.0)
    source = np.linspace(times[0], times[-1], 121)
    sensors = {sid: dict(acceleration=signal(source) + [0, 0, 9.80665], gyroscope=signal(source + .1),
                         orientation=np.tile([1., 0, 0, 0], (len(source), 1))) for sid in paths.SENSOR_SITES}
    native = converter.to_native(source, sensors, times)
    with tempfile.TemporaryDirectory(dir=paths.STORAGE / 'tmp') as scratch:
        folder = converter.export_unit(paths.Path(scratch) / 'unit', base, times, native, dict(route='synthetic', unit='round_trip'))
        read_times, read_sensors, _ = converter.read_exported(folder / 'simulation/simulated_imu.h5')
    errors['file_round_trip'] = float(max(np.max(np.abs(read_times - times)), *[np.max(np.abs(read_sensors[sid][k] - native[sid][k])) for sid in native for k in native[sid]]))
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--scope', choices=['dev', 'eval'], required=True)
    parser.add_argument('--workers', type=int, default=24)
    args = parser.parse_args()
    (paths.STORAGE / 'tmp').mkdir(exist_ok=True)
    output = paths.RESULTS / 'gate1'
    output.mkdir(parents=True, exist_ok=True)
    synthetic = synthetic_round_trip()
    per_clip, pooled, seconds = regression(args.scope, args.workers)
    per_clip.to_csv(output / f'{args.scope}_per_clip.csv', index=False)
    pooled.to_csv(output / f'{args.scope}_pooled.csv', index=False)
    worst_clip = float(per_clip.max_abs_difference.max())
    worst_pooled = float(pooled.max_abs_difference.max())
    text = int(per_clip.text_mismatches.sum() + pooled.text_mismatches.sum())
    passed = bool(worst_clip <= TOLERANCE and worst_pooled <= TOLERANCE and text == 0 and per_clip.identical_shape.all() and pooled.identical_shape.all()
                  and synthetic['file_round_trip'] == 0 and max(synthetic['acceleration'], synthetic['gyroscope']) < 5e-3 and synthetic['orientation'] < 1e-5)
    summary = dict(scope=args.scope, clips=int(per_clip.clip_id.nunique()), tolerance=TOLERANCE, worst_per_clip_difference=worst_clip,
                   worst_pooled_difference=worst_pooled, text_mismatches=text, synthetic_round_trip=synthetic,
                   synthetic_note='30 Hz sum of sines up to 5.2 Hz, cubic interpolation to 128 Hz; errors are interpolation error only',
                   extraction_seconds_per_clip_median=float(np.median(seconds)) if seconds else None, passed=passed)
    paths.write_json(output / f'{args.scope}_summary.json', summary)
    print(pooled.to_string(index=False))
    print(summary)
    raise SystemExit(0 if passed else 1)


if __name__ == '__main__':
    main()
