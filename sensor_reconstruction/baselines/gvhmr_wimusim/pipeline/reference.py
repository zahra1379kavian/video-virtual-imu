"""Recompute the five native IMU targets, compare APDM, and audit the start trim."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np

from .common import TARGETS, code_manifest, number, read_csv, sha256, subject_ids, write_csv, write_json
from .snapshot import Snapshot
from extract_imu_features import Features, analyze_spatial, analyze_temporal, analyze_turns, load_trial, recover_turn_prefix
from imu_feature_math import SPATIAL_PARAMETERS
from preprocessing.imu.movement_phase.algorithms import PARAMETERS, extract
from vendor_features import vendor_field_issue


def target_rows(trial, phase=None):
    phase = extract(trial) if phase is None else phase
    result = Features(trial, phase)
    if trial['task'] == 'walk':
        analyze_temporal(result)
        analyze_spatial(result, SPATIAL_PARAMETERS)
    elif trial['task'] == 'turn_360':
        analyze_turns(result)
    return [row for row in result.rows if row['feature'] in TARGETS]


def trim_audit(trial, recovered, before, after):
    turns = after['turns']
    prefix = recovered.get('raw_prefix_recovery')
    first = min(turns, key=lambda item: item['start']) if turns else None
    start = float(recovered['t'][first['start']]) if first else None
    end = float(recovered['t'][min(first['end'], len(recovered['t']) - 1)]) if first else None
    cut = start < float(trial['t'][0]) if start is not None else None
    status = 'complete_after_recovery' if prefix and first and 'boundary_truncated' not in first['flags'] else 'unresolved'
    if status == 'complete_after_recovery' and not cut:
        status = 'first_turn_not_cut'
    return dict(subject=trial['subject'], trial=trial['clean_path'].stem, raw_prefix_recovered=bool(prefix), recovered_s=prefix['recovered_s'] if prefix else None, clean_turns=len(before['turns']), raw_recovered_turns=len(turns), first_start_on_clean_clock_s=start, first_end_on_clean_clock_s=end, first_turn_cut_by_trim=cut, first_turn_flags=';'.join(first['flags']) if first else '', status=status)


def native_trial(snapshot, record):
    path = snapshot.get(record['clean'])
    trial = load_trial(path)
    if trial['task'] != 'turn_360':
        return trial, extract(trial), None
    before = extract(trial)
    if record['raw'] in snapshot.entries:
        snapshot.get(record['raw'])
        recovered = recover_turn_prefix(trial)
    else:
        recovered = trial
    after = extract(recovered)
    audit = trim_audit(trial, recovered, before, after)
    return recovered, after, audit


def crop_trial(trial, start_us, end_us):
    """Keep only samples in a half-open camera interval; never extend a trial."""
    a, b = np.searchsorted(trial['time_us'], [start_us, end_us], side='left')
    if b - a < 32:
        raise ValueError('Matched segment is too short for native feature extraction.')
    cropped = trial.copy()
    for key in ('t', 'video_t', 'time_us', 'source_index', 'valid'):
        cropped[key] = trial[key][a:b].copy()
    cropped['sensors'] = {sid: sensor | dict(values={name: values[a:b].copy() for name, values in sensor['values'].items()}, valid=sensor['valid'][a:b].copy()) for sid, sensor in trial['sensors'].items()}
    return cropped


def vendor_value(vendor, feature, side):
    letter = {'left': 'l', 'right': 'r'}.get(side)
    if feature == 'gait_speed':
        field = f'lower_limb_gait_speed_{letter}_mean'
    elif feature == 'stride_time_cv':
        field = f'lower_limb_gait_cycle_duration_{letter}_std'
        mean = number(vendor.get(f'lower_limb_gait_cycle_duration_{letter}_mean'))
        sd = number(vendor.get(field))
        return (100 * sd / mean if sd is not None and mean is not None and mean > 0 else None), field + ' / side mean * 100'
    elif feature == 'cadence':
        fields = ['lower_limb_cadence_l_mean', 'lower_limb_cadence_r_mean']
        values = [number(vendor.get(field)) for field in fields]
        return (float(np.mean(values)) if all(value is not None for value in values) else None), ';'.join(fields)
    else:
        field = 'turns_duration_mean' if feature == 'turn_duration' else 'turns_turn_velocity_mean'
    return number(vendor.get(field)), field


def comparisons(record, rows, vendor, log, trim=None):
    grouped = defaultdict(list)
    for row in rows:
        side = row.get('side', '') if row['feature'] in ('gait_speed', 'stride_time_cv') else ''
        grouped[row['feature'], side].append(row)
    result = []
    expected = [('gait_speed', 'left'), ('gait_speed', 'right'), ('cadence', ''), ('stride_time_cv', 'left'), ('stride_time_cv', 'right')] if record['task'] == 'walk' else [('turn_duration', ''), ('turn_peak_angular_speed', '')]
    for feature, side in expected:
        selected = grouped[feature, side]
        values = [number(row['value']) for row in selected]
        finite = [value for value in values if value is not None]
        actual = float(np.mean(finite)) if finite else None
        reference, field = vendor_value(vendor or {}, feature, side)
        status = vendor.get('status', 'missing').lower() if vendor else 'missing'
        issue = vendor_field_issue(field.split(' / ')[0], status, log) if vendor else 'No APDM row for this exact recording.'
        reasons = [issue] if issue else []
        if actual is None:
            reasons.append('Actual-sensor feature unavailable.')
        if reference is None:
            reasons.append('APDM feature unavailable.')
        if record['task'] == 'turn_360':
            vendor_count = number(vendor.get('turns_n')) if vendor else None
            if len(finite) != len(selected) or vendor_count != len(finite):
                reasons.append('Incomplete turn or actual/APDM turn counts differ.')
            if not trim or trim['status'] == 'unresolved':
                reasons.append('Raw first-turn completeness is unresolved.')
        delta = actual - reference if actual is not None and reference is not None else None
        percent = 100 * delta / reference if delta is not None and reference != 0 else None
        unit = next((row['unit'] for row in selected), {'gait_speed': 'm/s', 'cadence': 'steps/min', 'stride_time_cv': '%', 'turn_duration': 's', 'turn_peak_angular_speed': 'degree/s'}[feature])
        result.append(dict(subject=record['subject'], session=record['session'], trial=record['trial'], task=record['task'], feature=feature, side=side, unit=unit, actual=actual, vendor=reference, difference=delta, percent_difference=percent, actual_observations=sum(row.get('n', 0) for row in selected), actual_turns=len(finite) if record['task'] == 'turn_360' else None, vendor_turns=number(vendor.get('turns_n')) if vendor and record['task'] == 'turn_360' else None, vendor_field=field, vendor_status=status, comparable=not reasons, reasons='; '.join(reasons), scope='native_full_recording_vs_vendor_full_recording'))
    return result


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        if row['comparable']:
            groups[row['feature'], row['subject']].append(row)
    participants = []
    for (feature, subject), items in sorted(groups.items()):
        # Equal weight to each trial, then each participant; sides are paired within trial.
        by_trial = defaultdict(list)
        for row in items:
            by_trial[row['trial']].append(row)
        actual = float(np.mean([np.mean([row['actual'] for row in trial]) for trial in by_trial.values()]))
        vendor = float(np.mean([np.mean([row['vendor'] for row in trial]) for trial in by_trial.values()]))
        participants.append(dict(subject=subject, feature=feature, unit=items[0]['unit'], actual=actual, vendor=vendor, difference=actual - vendor, percent_difference=100 * (actual - vendor) / vendor if vendor else None, trials=len(by_trial)))
    summaries = []
    for feature in TARGETS:
        selected = [row for row in participants if row['feature'] == feature]
        delta = [row['difference'] for row in selected]
        percent = [row['percent_difference'] for row in selected if row['percent_difference'] is not None]
        summaries.append(dict(feature=feature, participants=len(selected), mean_bias=float(np.mean(delta)) if delta else None, median_percent_bias=float(np.median(percent)) if percent else None, mean_absolute_error=float(np.mean(np.abs(delta))) if delta else None))
    return participants, summaries


def run(snapshot, output, subjects=None):
    subjects = subject_ids(subjects)
    if subjects and set(subjects) - set(snapshot.manifest['subjects']):
        raise ValueError('Requested participants are absent from the frozen snapshot.')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    rows, trims, features, issues = [], [], [], []
    vendors, logs = {}, {}
    for entry in snapshot.files('vendor_summary'):
        vendors[entry['subject'], Path(entry['path']).stem] = read_csv(snapshot.get(entry['path']))
    for entry in snapshot.files('vendor'):
        if Path(entry['path']).name == 'SubjectMetadata.xml':
            root = ET.parse(snapshot.get(entry['path'])).getroot()
            logs[entry['subject']] = {trial.get('fileName'): trial.findtext('log', '') for trial in root.iter('trial')}
    for record in snapshot.manifest['trials']:
        if record['task'] not in ('walk', 'turn_360') or subjects and record['subject'] not in subjects:
            continue
        print(f'Reference {record["subject"]}/{record["trial"]}', flush=True)
        candidates = [row for row in vendors.get((record['subject'], record['task']), []) if Path(row['h5_file']).stem == record['trial']]
        if len(candidates) > 1:
            raise ValueError(f'Ambiguous APDM trial: {record["trial"]}')
        vendor = candidates[0] if candidates else None
        snapshot.get(record['clean'])
        if record['raw'] in snapshot.entries:
            snapshot.get(record['raw'])
        try:
            trial, phase, trim = native_trial(snapshot, record)
            native = target_rows(trial, phase)
            features.extend(native)
            if trim:
                trims.append(trim)
        except (ValueError, KeyError, OSError) as error:
            native, trim = [], None
            issues.append(dict(subject=record['subject'], trial=record['trial'], error=str(error)))
        log = logs.get(record['subject'], {}).get(record['trial'] + '.h5', '')
        rows.extend(comparisons(record, native, vendor, log, trim))
    participants, summary = summarize(rows)
    write_csv(output / 'features.csv', features)
    write_csv(output / 'vendor_comparison.csv', rows)
    write_csv(output / 'participant_comparison.csv', participants)
    write_csv(output / 'summary.csv', summary)
    write_csv(output / 'turn_trim_audit.csv', trims)
    write_csv(output / 'issues.csv', issues, ['subject', 'trial', 'error'])
    report = dict(snapshot=str(snapshot.path), snapshot_sha256=sha256(snapshot.path), code_sha256=code_manifest(), summary=summary, trim_status=dict(Counter(row['status'] for row in trims)), first_turn_cut_by_trim=sum(row['first_turn_cut_by_trim'] is True for row in trims), issues=len(issues), phase_parameters=PARAMETERS, spatial_parameters=SPATIAL_PARAMETERS, interpretation='Descriptive full-recording reference audit, not camera-matched agreement or clinical validation. Stride variability is side-specific CV (100 * sample SD / mean); rounded APDM summaries limit precision. Cadence averages the two vendor side means. No bias correction is fitted. Invalid vendor fields and unequal or incomplete turn counts are retained but excluded from aggregate comparisons.')
    write_json(output / 'report.json', report)
    return report


def main():
    from .preprocessed import SCHEMA, audit_reference
    parser = argparse.ArgumentParser(description='Check native aligned IMU features against APDM cycles inside the paired coverage.')
    parser.add_argument('snapshot', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--paired', type=Path, required=True, help='Existing preprocessed pair-audit directory')
    args = parser.parse_args()
    snapshot = Snapshot(args.snapshot)
    if snapshot.manifest['schema_version'] != SCHEMA:
        parser.error('Create a preprocessed aligned-pair snapshot for this workflow.')
    audit_reference(snapshot, args.paired, args.output)


if __name__ == '__main__':
    main()
