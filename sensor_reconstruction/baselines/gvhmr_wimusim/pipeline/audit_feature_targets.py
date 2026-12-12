"""Read current feature exports and write aggregate inventories for research planning."""

from study_paths import DATA_ROOT

import argparse
import csv
import hashlib
import io
import json
import math
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path


DATA = DATA_ROOT
ROOT = DATA / 'Extracted_features/all_subjects'
OUTPUT = Path(__file__).resolve().parents[3] / 'Results/GVHMR_WIMUSim/input_feature_audit'
IDENTITY = ['feature', 'measure', 'task', 'condition', 'side', 'axis', 'unit', 'analysis_scope', 'signal_domain', 'signal_source', 'source_stage']
MEASUREMENT = ['subject', 'modality', 'task', 'trial', 'feature', 'measure', 'condition', 'side', 'axis', 'unit', 'start_s', 'end_s', 'source', 'method', 'source_stage', 'analysis_scope', 'signal_domain', 'signal_source']


def numeric(value):
    try:
        return math.isfinite(float(value))
    except (ValueError, TypeError):
        return False


def reference_role(row):
    if row['modality'] == 'clinical_record':
        return 'clinical_reference'
    if row['modality'] != 'imu':
        return 'existing_video_feature'
    if row.get('source_stage') == 'vendor_summary' or row.get('analysis_scope') == 'vendor_reference':
        return 'vendor_reference'
    if row.get('source_stage') == 'aligned' and row.get('analysis_scope') == 'aligned_imu':
        return 'paired_sensor_target'
    if row.get('source_stage') == 'clean':
        return 'sensor_feature_requires_paired_coverage'
    return 'unclassified_sensor_source'


def measurement_key(row):
    values = {key: row.get(key, '') for key in MEASUREMENT}
    values['trial'] = values['trial'].removeprefix(values['subject'] + '_')
    for key in ['start_s', 'end_s']:
        if numeric(values[key]):
            values[key] = float(values[key])
    if '/preprocessed/' in values['source']:
        values['source'] = 'preprocessed/' + values['source'].split('/preprocessed/', 1)[1]
    return tuple(values[key] for key in MEASUREMENT)


def compare_saved(row, candidates):
    value = row['value']
    saved_value = candidates[0]['value'] if len(candidates) == 1 else ''
    if not numeric(value):
        status = 'unavailable_in_paired_audit'
    elif not candidates:
        status = 'missing_saved_measurement'
    elif len(candidates) != 1:
        status = 'ambiguous_saved_measurement'
    elif not numeric(saved_value):
        status = 'saved_value_unavailable'
    else:
        status = 'matches_saved' if math.isclose(float(value), float(saved_value), rel_tol=1e-10, abs_tol=1e-10) else 'value_differs'
    return {key: row.get(key, '') for key in MEASUREMENT} | dict(paired_audit_value=value, saved_value=saved_value, saved_rows=len(candidates), status=status, notes=row.get('notes', ''))


def write_csv(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--features-root', type=Path, default=ROOT)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--reference-audit', type=Path, help='Existing paired reference/features.csv to check against saved sensor features')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    reference = list(csv.DictReader(io.StringIO(args.reference_audit.read_text(encoding='utf-8-sig')))) if args.reference_audit else []
    reference_keys = {measurement_key(row) for row in reference}
    saved = defaultdict(list)
    inventory = defaultdict(lambda: {'rows': 0, 'numeric_rows': 0, 'subjects': set(), 'numeric_subjects': set(), 'statuses': Counter()})
    coverage = defaultdict(lambda: {'rows': 0, 'numeric_rows': 0, 'features': set(), 'trials': set(), 'channels': set()})
    sources = defaultdict(lambda: {'rows': 0, 'numeric_rows': 0, 'subjects': set(), 'features': set()})

    def record_source(row):
        key = (reference_role(row), row['modality'], row.get('task', ''), row.get('source_stage', ''), row.get('analysis_scope', ''))
        item = sources[key]
        item['rows'] += 1
        item['numeric_rows'] += numeric(row['value'])
        item['subjects'].add(row['subject'])
        item['features'].add(row['feature'])

    modality_counts, statuses, inputs = Counter(), defaultdict(Counter), []
    for path in sorted(args.features_root.glob('Sub*/features.csv')):
        content = path.read_bytes()
        inputs.append(dict(path=str(path), bytes=len(content), sha256=hashlib.sha256(content).hexdigest(), modified_utc=datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat()))
        for row in csv.DictReader(io.StringIO(content.decode('utf-8-sig'))):
            modality, subject = row['modality'], row['subject']
            assert subject == path.parent.name, f'Subject mismatch in {path}'
            finite = numeric(row['value'])
            record_source(row)
            modality_counts[modality] += 1
            statuses[modality][row['status']] += 1
            task = coverage[(subject, modality, row['task'])]
            task['rows'] += 1
            task['numeric_rows'] += finite
            task['features'].add(row['feature'])
            task['trials'].add(row['trial'])
            task['channels'].add(row['channel'])
            if modality != 'imu':
                continue
            key = measurement_key(row)
            if key in reference_keys:
                saved[key].append(row)
            item = inventory[tuple(row.get(key, '') for key in IDENTITY)]
            item['rows'] += 1
            item['numeric_rows'] += finite
            item['subjects'].add(subject)
            if finite:
                item['numeric_subjects'].add(subject)
            item['statuses'][row['status']] += 1
    targets = []
    for key, value in sorted(inventory.items()):
        definition = dict(zip(IDENTITY, key), modality='imu')
        targets.append(dict(zip(IDENTITY, key), reference_role=reference_role(definition), rows=value['rows'], numeric_rows=value['numeric_rows'], subjects=len(value['subjects']), numeric_subjects=len(value['numeric_subjects']), status_counts=json.dumps(value['statuses'], sort_keys=True)))
    task_rows = []
    for (subject, modality, task), value in sorted(coverage.items()):
        task_rows.append(dict(subject=subject, modality=modality, task=task, rows=value['rows'], numeric_rows=value['numeric_rows'], feature_names=len(value['features']), trial_labels=len(value['trials'] - {''}), channels=';'.join(sorted(value['channels'] - {''}))))
    clinical_path = args.features_root / 'clinical_reference.csv'
    clinical = []
    if clinical_path.is_file():
        content = clinical_path.read_bytes()
        inputs.append(dict(path=str(clinical_path), bytes=len(content), sha256=hashlib.sha256(content).hexdigest(), modified_utc=datetime.fromtimestamp(clinical_path.stat().st_mtime, timezone.utc).isoformat()))
        clinical = list(csv.DictReader(io.StringIO(content.decode('utf-8-sig'))))
        for row in clinical:
            record_source(row)
    source_rows = []
    for key, value in sorted(sources.items()):
        fields = ['reference_role', 'modality', 'task', 'source_stage', 'analysis_scope']
        source_rows.append(dict(zip(fields, key), rows=value['rows'], numeric_rows=value['numeric_rows'], subjects=len(value['subjects']), feature_names=len(value['features'])))
    comparisons = [compare_saved(row, saved[measurement_key(row)]) for row in reference]
    if comparisons:
        write_csv(args.output / 'saved_reference_check.csv', comparisons)
    if args.reference_audit:
        content = args.reference_audit.read_bytes()
        inputs.append(dict(path=str(args.reference_audit), bytes=len(content), sha256=hashlib.sha256(content).hexdigest(), modified_utc=datetime.fromtimestamp(args.reference_audit.stat().st_mtime, timezone.utc).isoformat()))
    write_csv(args.output / 'reference_sources.csv', source_rows)
    write_csv(args.output / 'imu_target_inventory.csv', targets)
    write_csv(args.output / 'subject_task_coverage.csv', task_rows)
    write_csv(args.output / 'input_manifest.csv', inputs)
    labels = DATA / 'preprocessed/Demographic_files/Data sheet_summary final-2026-Apr-2.csv'
    label_bytes = labels.read_bytes()
    table = list(csv.DictReader(io.StringIO(label_bytes.decode('utf-8-sig'))))
    feature_subjects = {path.parent.name for path in args.features_root.glob('Sub*/features.csv')}
    label_summary = {}
    for column in ['num.falls', '1-year f/u']:
        observed = [row for row in table if numeric(row.get('subject.num')) and f"Sub{int(float(row['subject.num'])):03d}" in feature_subjects and numeric(row.get(column))]
        counts = Counter(float(row[column]) for row in observed)
        label_summary[column] = dict(observed=len(observed), missing_among_feature_subjects=len(feature_subjects) - len(observed), zero=counts[0.0], one=counts[1.0], recurrent=sum(n for count, n in counts.items() if count >= 2), counts=dict(sorted(counts.items())))
    names = {key[0] for key in inventory}
    numeric_names = {key[0] for key, value in inventory.items() if value['numeric_rows']}
    checks = dict(subject_identity_matches_folder=True, imu_inventory_rows_match=sum(row['rows'] for row in targets) == modality_counts['imu'], task_rows_match=sum(row['rows'] for row in task_rows) == sum(modality_counts.values()))
    if comparisons:
        checks['saved_reference_values_match'] = all(row['status'] in ('matches_saved', 'unavailable_in_paired_audit') for row in comparisons)
    assert all(checks.values())
    summary = dict(generated_utc=datetime.now(timezone.utc).isoformat(), data_root=str(args.features_root), subject_files=len(feature_subjects), feature_rows=sum(modality_counts.values()), modality_rows=modality_counts, statuses=statuses, imu_unique_feature_names=len(names), imu_sway_feature_names=sum(name.startswith('sway_') for name in names), imu_window_aggregate_feature_names=sum('_window_' in name for name in names), imu_feature_names_with_numeric_values=len(numeric_names), imu_measurement_definitions=len(targets), imu_definitions_with_numeric_values=sum(row['numeric_rows'] > 0 for row in targets), checks=checks, label_file=dict(path=str(labels), sha256=hashlib.sha256(label_bytes).hexdigest()), label_coverage=label_summary, unit_of_inventory='Feature, measure, task, condition, side, axis, unit, scope, signal domain/source and source stage; camera/window repetitions are counted as rows, never independent participants.', label_caution='Counts audit the existing summary CSV only; they do not independently verify forms, follow-up ascertainment, or missingness.')
    summary.update(clinical_reference_found=clinical_path.is_file(), clinical_reference_rows=len(clinical), reference_roles={role: sum(value['rows'] for key, value in sources.items() if key[0] == role) for role in sorted({key[0] for key in sources})}, saved_reference_audit=str(args.reference_audit) if args.reference_audit else None, saved_reference_status_counts=dict(Counter(row['status'] for row in comparisons)), comparison_policy='Use the same moevemnt_features IMU extractor on paired real and simulated signals. Clinical forms and vendor summaries are additional references; an APDM discrepancy does not block the reconstruction pilot. Reuse saved sensor features only for matching source, task, interval, definition and extractor version; crops or changed settings require recomputation.')
    (args.output / 'audit_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2))
    print('IMU feature names outside sway:', sorted(name for name in names if not name.startswith('sway_')))


if __name__ == '__main__':
    main()
