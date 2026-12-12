"""Use the existing extractor on identical paired coverage; never recover raw prefixes."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from .common import PROJECT, sha256, write_csv, write_json
from .reference import crop_trial
from extract_imu_features import Features, analyze_freezing_index, analyze_head_posture, analyze_imu_sway, analyze_motion, analyze_six_minute, analyze_spatial, analyze_sway, analyze_temporal, analyze_transitions, analyze_tug, analyze_turn_coordination, analyze_turns, analyze_walking_signals, load_trial
from imu_feature_math import SPATIAL_PARAMETERS, lowpass
from preprocessing.imu.movement_phase.algorithms import extract
from preprocessing.imu.movement_phase.extract_phases import event_rows, phase_intervals


def extract_features(trial, output):
    phase = extract(trial)
    results = Features(trial, phase)
    details = dict(strides=[], rejected_strides=[], temporal=[], events=event_rows(trial, phase), phases=phase_intervals(trial, phase), turn_steps=[])
    if trial['task'] == 'walk':
        observations = analyze_temporal(results)
        strides, rejected, _ = analyze_spatial(results, SPATIAL_PARAMETERS)
        analyze_walking_signals(results, observations)
        analyze_six_minute(results, strides, {})
        details.update(strides=strides, rejected_strides=rejected, temporal=observations)
    if trial['task'] == 'sway':
        analyze_sway(results)
    analyze_motion(results)
    analyze_head_posture(results)
    if trial['task'] in ['walk', 'turn_360', 'tug']:
        analyze_freezing_index(results)
        details['turn_steps'] = analyze_turns(results)
        analyze_turn_coordination(results)
    if trial['task'] in ['sit_to_stand', 'tug']:
        analyze_transitions(results)
    if trial['task'] == 'tug':
        analyze_tug(results)
    if trial['task'] == 'sway':
        analyze_imu_sway(results, {}, output)
    return results.rows, details


def crop_video(trial, start, end):
    indices = np.flatnonzero((trial['video_t'] >= start) & (trial['video_t'] <= end))
    if not len(indices):
        raise ValueError('No native samples in requested paired interval')
    return crop_trial(trial, trial['time_us'][indices[0]], trial['time_us'][indices[-1]] + 1)


def feature_comparison(real, simulated):
    groups = [defaultdict(list), defaultdict(list)]
    keys = ['task', 'feature', 'measure', 'side', 'axis', 'unit', 'signal_domain', 'signal_source', 'sway_feature_id']
    for group, rows in zip(groups, [real, simulated]):
        for row in rows:
            group[tuple(row.get(key) or '' for key in keys)].append(row)
    result = []
    for key in sorted(set(groups[0]) | set(groups[1])):
        values, counts = [], []
        for group in groups:
            finite = [r['value'] for r in group[key] if r['value'] is not None and np.isfinite(r['value'])]
            values.append(float(np.mean(finite)) if finite else None)
            counts.append(sum(r.get('n', 0) for r in group[key]))
        a, b = values
        difference = b - a if a is not None and b is not None else None
        row = dict(zip(keys, key))
        row.update(real=a, simulated=b, difference=difference, real_n=counts[0], simulated_n=counts[1], status='available_same_interval' if difference is not None else 'unavailable', detection_counts_match=counts[0] == counts[1])
        result.append(row)
    return result


def signal_comparison(real, simulated):
    if len(real['video_t']) != len(simulated['video_t']) or not np.allclose(real['video_t'], simulated['video_t'], atol=1e-7, rtol=0):
        raise ValueError('Signal comparison requires simulation at the exact aligned native timestamps')
    rows = []
    for sid in sorted(set(real['sensors']) & set(simulated['sensors'])):
        a, b = real['sensors'][sid], simulated['sensors'][sid]
        for signal, unit in [('Accelerometer', 'm/s^2'), ('Gyroscope', 'rad/s')]:
            actual, estimated = a['values'][signal], b['values'][signal]
            valid = real['valid'] & simulated['valid'] & a['valid'] & b['valid'] & np.isfinite(actual).all(1) & np.isfinite(estimated).all(1)
            for bandwidth in ['native', 'both_lowpass_6Hz']:
                if bandwidth != 'native':
                    if not valid.all():
                        continue
                    actual, estimated = lowpass(actual, real['fs'], 6), lowpass(estimated, simulated['fs'], 6)
                for axis in range(3):
                    x, y = actual[valid, axis], estimated[valid, axis]
                    if not len(x):
                        continue
                    difference = y - x
                    corr = float(np.corrcoef(x, y)[0, 1]) if min(x.std(), y.std()) > 1e-10 else None
                    rows.append(dict(sensor=sid, position=a['attrs']['position'], signal=signal, axis='XYZ'[axis], bandwidth=bandwidth, unit=unit, samples=len(x), bias=float(np.mean(difference)), rmse=float(np.sqrt(np.mean(difference ** 2))), correlation=corr, posthoc_time_shift_s=0, calibration='no real-IMU fitted scale or orientation'))
    return rows


def compare(folder):
    code_files = sorted((PROJECT / 'movement_features/main_code').glob('*.py')) + sorted((PROJECT / 'preprocessing/imu/movement_phase').glob('*.py'))
    code = {str(path.relative_to(PROJECT)): sha256(path) for path in code_files}
    clip = json.loads((folder / 'clip.json').read_text())
    simulation = folder / 'simulation/simulated_imu.h5'
    real, simulated = load_trial(clip['aligned']), load_trial(simulation)
    if sha256(clip['aligned']) != clip['input_sha256'][clip['aligned']]:
        raise ValueError('Real aligned source changed since clip preparation')
    times = simulated['video_t'][simulated['valid']]
    start, end = float(times[0]), float(times[-1])
    real, simulated = crop_video(real, start, end), crop_video(simulated, start, end)
    output = folder / 'comparison'
    output.mkdir(exist_ok=False)
    features = []
    for name, trial in [('real', real), ('simulated', simulated)]:
        rows, details = extract_features(trial, output / (name + '_details'))
        write_csv(output / f'{name}_features.csv', rows)
        for kind, items in details.items():
            write_csv(output / f'{name}_{kind}.csv', items, None if items else ['status'])
        features.append(rows)
    signals = signal_comparison(real, simulated)
    agreement = feature_comparison(*features)
    write_csv(output / 'signal_comparison.csv', signals)
    write_csv(output / 'feature_comparison.csv', agreement)
    report = dict(subject=clip['subject'], task=clip['task'], video_interval_s=[start, end], real_samples=len(real['t']), simulated_samples=len(simulated['t']), real_sha256=sha256(clip['aligned']), simulated_sha256=sha256(simulation), feature_definitions='existing extract_imu_features analyze functions and unchanged SPATIAL_PARAMETERS', raw_prefix_recovery=False, clinical_or_vendor_reference_substitution=False, posthoc_time_shift=False, available_features=sum(r['status'] == 'available_same_interval' for r in agreement), interpretation='Development pilot only; nominal placement and monocular metric scale remain under evaluation. Short clips cannot establish gait variability or clinical replacement.')
    if code != {str(path.relative_to(PROJECT)): sha256(path) for path in code_files}:
        raise ValueError('Feature-extractor source changed during comparison')
    report.update(extractor_source_sha256=code, feature_scope='All native IMU analyze functions, including head/turn coordination and extended sway; measurement-dependent fields remain unavailable without supplied review/configuration')
    if clip.get('scope') == 'main_evaluation':
        report['interpretation'] = 'Held-out reconstruction with frozen procedure; nominal placement, metric scale and missing features remain explicit limitations.'
    write_json(output / 'report.json', report)
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('clip', type=Path)
    args = parser.parse_args()
    compare(args.clip.resolve())


if __name__ == '__main__':
    main()
