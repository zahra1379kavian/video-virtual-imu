"""Verify consolidated native sway, original inputs, participant counts and existing figures."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import tarfile

import h5py
import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
from preprocessing.imu.audit_sway_recordings import sha256


def same_table(original, current):
    if set(original.columns) != set(current.columns) or len(original) != len(current):
        return False
    columns = sorted(original.columns)
    original = original[columns].sort_values(columns).reset_index(drop=True)
    current = current[columns].sort_values(columns).reset_index(drop=True)
    try:
        pd.testing.assert_frame_equal(original, current, check_dtype=False, check_exact=False, atol=1e-12, rtol=1e-12)
    except AssertionError:
        return False
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=PROJECT / 'moevemnt_features/paired_results/all_subjects')
    parser.add_argument('--comparison', type=Path, default=PROJECT / 'moevemnt_features/comparsion/results/all_subjects')
    args = parser.parse_args()
    root, comparison = args.run.resolve(), args.comparison.resolve()
    checks = []

    def check(name, passed):
        checks.append(dict(check=name, passed=bool(passed)))

    audit = pd.read_csv(root / 'imu_sway_recording_audit.csv')
    sensors = pd.read_csv(root / 'imu_sway_sensor_audit.csv')
    source_hashes = pd.concat([pd.read_csv(root / 'imu_sway_input_hashes.csv'), pd.read_csv(root / 'imu_sway_alignment_input_hashes.csv')]).drop_duplicates('path')
    changed = [row.path for row in source_hashes.itertuples() if sha256(row.path) != row.sha256]
    check('Raw, cleaned, vendor label and saved alignment sources are unchanged', not changed)
    check('Every raw-to-clean numerical and timestamp check passed', audit['checks_passed'].all() and sensors['passed'].all())
    lumbar_labels = []
    for row in audit.itertuples():
        with h5py.File(row.raw_path, 'r') as handle:
            label = handle['Sensors/6360/Configuration'].attrs['Label 0']
            lumbar_labels.append((label.decode() if isinstance(label, bytes) else label) == 'Lumbar')
    check('Sway uses the original lumbar sensor 6360 for every recording', all(lumbar_labels))
    run = json.loads((root / 'native_sway_manifest.json').read_text())
    check('Native extraction completed without failures', run['status'] == 'complete' and not run['failures'])
    check('Native extraction code matches its saved provenance', all(sha256(PROJECT / path) == digest for path, digest in run['source_code_sha256'].items()))
    combined = pd.read_csv(root / 'features_long.csv', dtype=str, keep_default_na=False)
    features = combined.loc[combined['analysis_scope'].eq('native_imu_only')]
    rms = features.loc[features['feature'].eq('sway_acceleration_rms_horizontal')].copy()
    check('Consolidated feature identifiers are unique', not combined['record_id'].duplicated().any())
    check('Subjects 001–026 have native sway measurements', set(features['subject']) == {f'Sub{number:03d}' for number in range(1, 27)})
    check('Every audited recording was processed exactly once', len(run['summary']) == len(audit) and len({row['source'] for row in run['summary']}) == len(audit))
    empty_video_times, native_only, within_bounds, exact_hashes, evidence_hashes = True, True, True, True, True
    for row in run['summary']:
        folder = Path(row['output'])
        manifest = json.loads((folder / 'manifest.json').read_text())
        native_only &= folder.is_relative_to(root / row['subject'] / 'imu') and manifest['source_stage'] == 'clean' and manifest['analysis_scope'] == 'native_imu_only' and not manifest['alignment'] and not manifest['video_alignment_required']
        exact_hashes &= sha256(manifest['source']) == manifest['source_sha256']
        for evidence in (manifest.get('condition_review') or {}).get('evidence', []):
            if isinstance(evidence, dict):
                evidence_hashes &= sha256(evidence['path']) == evidence['sha256']
        events = pd.read_csv(folder / 'events.csv', keep_default_na=False)
        phases = pd.read_csv(folder / 'phases.csv', keep_default_na=False)
        empty_video_times &= events['video_time_s'].eq('').all() and phases['video_start_s'].eq('').all() and phases['video_end_s'].eq('').all()
        windows = rms.loc[rms['source'].eq(manifest['source'])]
        within_bounds &= windows['start_s'].astype(float).ge(manifest['clean_clock_start_s'] - 1e-9).all() and windows['end_s'].astype(float).le(manifest['clean_clock_end_s'] + 1e-9).all()
    check('Native measurements use canonical paths and invent no video timestamps', native_only and empty_video_times)
    check('Native feature sources match their saved hashes', exact_hashes)
    check('Condition review evidence is unchanged', evidence_hashes)
    check('Every sway window lies within its native recording', within_bounds)
    pairs = pd.read_csv(comparison / '05_balance/eyes_closed_vs_open.csv')
    availability = pd.read_csv(comparison / '05_balance/imu_sway_availability_audit.csv')
    native_pairs = pairs.loc[pairs['modality'].eq('imu') & pairs['sensitivity'].eq('all source estimates')]
    video_pairs = pairs.loc[pairs['modality'].eq('video_pose') & pairs['sensitivity'].eq('all source estimates')]
    check('Each condition pair counts one participant', not pairs.duplicated(['subject', 'modality', 'sensitivity']).any())
    check('Native pair counts equal the availability table', set(native_pairs['subject']) == set(availability.loc[availability['current_imu_pair'], 'subject']))
    source_windows = pd.read_csv(comparison / '05_balance/imu_source_windows.csv')
    check('Unresolved conditions are excluded from condition comparisons', not source_windows['condition_status'].eq('unresolved').any())
    weighted_values_match = True
    for row in native_pairs.itertuples():
        for condition, value in [('eyes_open', row.eyes_open), ('eyes_closed', row.eyes_closed)]:
            selected = rms.loc[rms['subject'].eq(row.subject) & rms['condition'].eq(condition) & rms['condition_status'].isin(['recorded', 'corrected'])]
            weights = selected['end_s'].astype(float) - selected['start_s'].astype(float)
            expected = np.sqrt(np.average(selected['value'].astype(float) ** 2, weights=weights))
            weighted_values_match &= np.isclose(value, expected, atol=1e-12, rtol=1e-12)
    check('Participant RMS values reproduce duration-weighted native windows', weighted_values_match)
    history = json.loads((root / 'output_reorganization.json').read_text())
    with tarfile.open(history['archive']) as archive:
        baseline = pd.read_csv(archive.extractfile('canonical_before_update/features_long.csv'), dtype=str, keep_default_na=False)
        columns = [column for column in baseline if column not in ['source_stage', 'analysis_scope']]
        current = combined.loc[combined['record_id'].isin(baseline['record_id']), columns]
        check('Every pre-existing paired feature value is preserved', same_table(baseline[columns], current))
        previous_hashes = pd.read_csv(archive.extractfile('comparison_before_update/00_inputs/input_hashes.csv'))
        immutable = previous_hashes.loc[previous_hashes['path'].str.contains('/paired_results/all_subjects/Sub', regex=False)]
        immutable = immutable.loc[immutable['path'].map(lambda value: len(Path(value).relative_to(root).parts) > 2)]
        check('Pre-existing per-trial paired files are unchanged', all(sha256(row.path) == row.sha256 for row in immutable.itertuples()))
        agreement_files = sorted(name for name in archive.getnames() if name.startswith('comparison_before_update/03_agreement/') and name.endswith('.csv'))
        unchanged_agreement = all(same_table(pd.read_csv(archive.extractfile(name)), pd.read_csv(comparison / '03_agreement' / Path(name).name)) for name in agreement_files)
        check('Synchronized agreement table values are unchanged', unchanged_agreement)
    expected_figures = set(json.loads((root / 'comparison_existing_figures.json').read_text()))
    current_figures = {str(path.relative_to(comparison)) for path in comparison.glob('*/figures/*') if path.suffix in ['.png', '.pdf', '.svg']}
    check('Only the existing scientific figure filenames and formats remain', current_figures == expected_figures)
    comparison_validation = json.loads((comparison / 'validation.json').read_text())
    check('Full comparison validation passed', comparison_validation['status'] == 'passed')
    recordings = pd.read_csv(root / 'subjects_001_026_availability.csv')
    check('Recording availability covers each subject 001–026 once', len(recordings) == 26 and set(recordings['subject']) == set(features['subject']))
    check('Every original-video decode check passed', recordings['original_video_first_file_decodes'].all())
    check('The report availability copy matches canonical availability', same_table(recordings, pd.read_csv(comparison / '01_coverage/subjects_001_026_availability.csv')))
    counts = dict(cohort_subjects=availability['subject'].nunique(), raw_sway_recordings=len(audit), checked_sensor_recordings=len(sensors), native_feature_rows=len(features), preserved_feature_rows=len(baseline), native_condition_pairs=len(native_pairs), native_quality_sensitivity_pairs=pairs.loc[pairs['modality'].eq('imu') & pairs['sensitivity'].ne('all source estimates'), 'subject'].nunique(), video_condition_pairs=len(video_pairs), shared_participant_condition_pairs=len(set(native_pairs['subject']) & set(video_pairs['subject'])), aligned_export_condition_pairs=int(availability['aligned_imu_pair'].sum()), missing_original_imu=int(recordings['imu_recording_missing'].sum()), missing_original_video=int(recordings['original_video_missing'].sum()), missing_converted_video=int(recordings['task_video_missing'].sum()), missing_pose=int(recordings['pose_missing'].sum()), missing_alignment=int(recordings['alignment_missing'].sum()), existing_scientific_figure_files=len(current_figures))
    result = dict(status='passed' if all(item['passed'] for item in checks) else 'failed', created_utc=datetime.now(timezone.utc).isoformat(), checks=checks, counts=counts, changed_sources=changed, source_files_checked=len(source_hashes), preserved_paired_files_checked=len(immutable), agreement_tables_checked=len(agreement_files), arguments={key: str(value.resolve()) for key, value in vars(args).items()}, verification_code_sha256=sha256(Path(__file__)))
    targets = [root / 'imu_sway_verification.json', comparison / '01_coverage/imu_sway_verification.json']
    previous = [path for path in targets if path.exists()]
    if previous:
        prefix = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
        with tarfile.open(comparison / '.backups/analysis_history.tar', 'a') as archive:
            for path in previous:
                archive.add(path, arcname=str(Path(prefix) / path.parent.name / path.name))
    for path in targets:
        path.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(dict(status=result['status'], counts=counts, failed=[item['check'] for item in checks if not item['passed']]), indent=2))
    return result['status'] != 'passed'


if __name__ == '__main__':
    raise SystemExit(main())
