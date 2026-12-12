#!/usr/bin/env python3
"""Audit all subjects without changing recordings, poses, manifests or alignments."""

from study_paths import DATA_ROOT

import argparse
import csv
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import h5py
import numpy as np

if __package__:
    from .alignment_conditions import reviewed_condition
else:
    from alignment_conditions import reviewed_condition

HERE = Path(__file__).resolve().parent
DATA_ROOT = (DATA_ROOT / 'preprocessed')
TASKS = ('walking', 'tug', 'sway_open', 'sway_close', '360_turn', 'sit_to_stand')
TASK_NAMES = {'walk': 'walking', 'turn_360': '360_turn'}


def task_name(task, condition):
    if task == 'sway':
        return {'eyes_open': 'sway_open', 'eyes_closed': 'sway_close'}.get(condition, 'sway_unknown_condition')
    return TASK_NAMES.get(task, task)


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def inspect_export(path):
    row = dict(path=str(path), modified_at_utc=datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat())
    problems, newer, missing = [], [], []
    try:
        with h5py.File(path, 'r') as handle:
            metadata = json.loads(handle.attrs['alignment_metadata'])
            row.update(subject=metadata['subject'], trial=metadata['id'], task=task_name(metadata['task'], metadata.get('condition', '')))
            row.update(stage=str(handle.attrs['stage']), independently_validated=bool(metadata.get('independently_validated', False)))
            mapping = metadata.get('imu_map', {})
            row.update(timing_method=mapping.get('method', ''), timing_approximate=bool(mapping.get('approximate', False)), estimated_gap_s=mapping.get('estimated_gap_s', ''))
            row.update(imu_source=str(handle.attrs['imu_source']), reference_camera=str(handle.attrs['reference_camera']))
            if row['stage'] not in ('aligned', 'aligned_estimated'):
                problems.append('unexpected HDF5 stage')
            sensor_sets = []
            for group_name in ('Native', 'Frames'):
                group = handle[group_name]
                times, valid = group['timestamps'][:], group['valid'][:]
                row[f'{group_name.lower()}_samples'] = len(times)
                row[f'{group_name.lower()}_valid_samples'] = int(valid.sum())
                if len(times) < 3 or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
                    problems.append(f'{group_name} timestamps are not finite and strictly increasing')
                if valid.shape != times.shape or not valid.any():
                    problems.append(f'{group_name} validity mask is empty or has the wrong shape')
                sensors = group['Sensors']
                sensor_sets.append(set(sensors))
                if len(sensors) != 15:
                    problems.append(f'{group_name} does not contain 15 sensors')
                for sensor in sensors.values():
                    if any(sensor[name].shape != (len(times), 3) for name in ('Accelerometer', 'Gyroscope')):
                        problems.append(f'{sensor.name} signal shape differs from timestamps')
            if sensor_sets[0] != sensor_sets[1]:
                problems.append('Native and Frames sensor IDs differ')
            for source in (Path(row['imu_source']), Path(str(handle.attrs['pose_source']))):
                if not source.is_file():
                    missing.append(str(source))
                elif source.stat().st_mtime_ns > path.stat().st_mtime_ns:
                    newer.append(str(source))
            row['pose_publication_in_progress'] = (Path(str(handle.attrs['pose_source'])).parent / '.pose_publish.json').exists()
    except (OSError, KeyError, ValueError) as error:
        problems.append(str(error))
    row.update(structure_ok=not problems, problems='; '.join(problems), inputs_newer_than_export='; '.join(newer), missing_inputs='; '.join(missing))
    return row


def audit_subject(subject, condition_reviews):
    clean, reports, exports = [], [], []
    for path in sorted((subject / 'imu/cleanData').glob('*.h5')):
        with h5py.File(path, 'r') as handle:
            attrs = dict(task=str(handle.attrs['task']), condition=str(handle.attrs.get('condition', '')))
            task = task_name(attrs['task'], attrs['condition'])
        clean.append(dict(path=str(path), task=task, recorded_task=task, attrs=attrs))
    aligned = subject / 'imu/alignedData'
    for path in sorted(aligned.glob('**/alignment.json')):
        report = json.loads(path.read_text())
        configuration = report.get('configuration', {})
        source = report.get('imu_source') or str(subject.parent / configuration.get('imu_file', ''))
        row = dict(subject=subject.name, trial=report['id'], task=task_name(report['task'], report.get('condition', '')))
        row.update(status=report['status'], reasons='; '.join(report.get('reasons', [])), report=str(path), imu_source=source)
        row['condition_review'] = configuration.get('condition_review')
        row['modified_ns'] = path.stat().st_mtime_ns
        reports.append(row)
    for path in sorted(aligned.glob('**/imu_aligned*.h5')):
        exports.append(inspect_export(path))
    for trial in clean:
        matching = [row for row in reports if Path(row['imu_source']) == Path(trial['path'])]
        latest = max(matching, key=lambda row: row['modified_ns'], default={})
        if latest.get('condition_review'):
            condition = reviewed_condition(trial['path'], trial['attrs'], latest['condition_review'])
            trial['task'] = task_name(trial['attrs']['task'], condition)
            if trial['task'] != latest['task']:
                raise ValueError('alignment report task differs from its reviewed condition')
    clips = [path for path in subject.glob('ch*/*.mp4') if path.stem.lower() in TASKS]
    poses = [path for path in subject.glob('video_pose/ch*/*/pose_clean.h5') if path.parent.name.lower() in TASKS]
    rows = []
    for task in TASKS:
        task_clips = [path for path in clips if path.stem.lower() == task]
        task_poses = [path for path in poses if path.parent.name.lower() == task]
        task_clean = [row for row in clean if row['task'] == task]
        task_reports = [row for row in reports if row['task'] == task]
        reviewed = condition_reviews.get(subject.name, {})
        corrections = [name for name, review in reviewed.items() if review.get('status') == 'corrected' and task_name('sway', review['condition']) == task]
        usable = [row for row in exports if row.get('task') == task and row['structure_ok']]
        best = max(usable, key=lambda row: row['modified_at_utc'], default={})
        if best:
            status = 'estimated'
            if best['missing_inputs'] or best['inputs_newer_than_export'] or best['pose_publication_in_progress']:
                status = 'estimated_inputs_need_review'
            if best['independently_validated']:
                status = 'validated' if status == 'estimated' else 'validated_inputs_need_review'
        elif not task_clips:
            status = 'missing_task_video'
        elif not task_clean:
            status = 'condition_correction_not_applied' if corrections else 'missing_clean_imu_task_or_condition'
        elif not task_poses:
            status = 'missing_pose'
        elif any(row.get('task') == task for row in exports):
            status = 'invalid_export'
        elif task_reports:
            status = 'unresolved' if any(row['status'] == 'unresolved' for row in task_reports) else 'unmatched'
        else:
            status = 'not_run'
        selected_report = max(task_reports, key=lambda row: row['modified_ns'], default={})
        row = dict(subject=subject.name, task=task, status=status, task_video_channels=len(task_clips), pose_channels=len(task_poses))
        row.update(clean_imu_attempts=len(task_clean), saved_export_files=len(usable), selected_export=best.get('path', ''))
        row.update(independently_validated=best.get('independently_validated', False), inputs_newer_than_export=best.get('inputs_newer_than_export', ''))
        row.update(timing_method=best.get('timing_method', ''), timing_approximate=best.get('timing_approximate', False), estimated_gap_s=best.get('estimated_gap_s', ''))
        row.update(latest_report=selected_report.get('report', ''), report_reasons=selected_report.get('reasons', ''))
        row['saved_condition_corrections'] = '; '.join(corrections)
        rows.append(row)
    trial_rows = []
    for trial in clean:
        matching = [row for row in reports if Path(row['imu_source']) == Path(trial['path'])]
        latest = max(matching, key=lambda row: row['modified_ns'], default={})
        trial_exports = [row for row in exports if row.get('imu_source') == trial['path'] and row['structure_ok']]
        row = dict(subject=subject.name, imu_file=trial['path'], task=trial['task'], recorded_task=trial['recorded_task'], latest_report_status=latest.get('status', 'not_run'))
        row.update(readable_export_files=len(trial_exports), report=latest.get('report', ''), reasons=latest.get('reasons', ''))
        trial_rows.append(row)
    estimated = [row for row in rows if row['selected_export']]
    summary = dict(subject=subject.name, clean_imu_trials=len(clean), task_video_clips=len(clips), pose_clips=len(poses))
    summary.update(tasks_with_exports=len(estimated), protocol_tasks=len(TASKS), all_six_tasks_exported=len(estimated) == len(TASKS))
    summary.update(independently_validated_tasks=sum(row['independently_validated'] for row in rows))
    summary.update(tasks_without_exports='; '.join(row['task'] for row in rows if not row['selected_export']))
    summary.update(tasks_with_newer_or_missing_inputs='; '.join(row['task'] for row in rows if 'inputs_need_review' in row['status']))
    summary.update(saved_hdf5_files=len(exports), distinct_exported_imu_trials=len({row.get('imu_source') for row in exports if row['structure_ok']}))
    return summary, rows, trial_rows, exports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=DATA_ROOT)
    parser.add_argument('--output', type=Path, default=HERE.parents[2] / 'tmp/data_information/outputs/imu_video_alignment_audit_2026-10-19')
    parser.add_argument('--condition-reviews', type=Path, default=HERE.parents[2] / 'moevemnt_features/tmp/paired_results/all_subjects/imu_sway_condition_reviews.json')
    args = parser.parse_args()
    data_root = args.data_root.resolve(strict=True)
    output = args.output.resolve()
    if output == data_root or data_root in output.parents:
        parser.error('Save audit reports outside the dataset.')
    subjects = sorted(path for path in data_root.glob('Sub[0-9][0-9][0-9]') if path.is_dir())
    if not subjects:
        parser.error('No subject directories found; check the data root and TeamShare mount.')
    tables = dict(subjects=[], tasks=[], trials=[], exports=[])
    condition_reviews = json.loads(args.condition_reviews.read_text()) if args.condition_reviews.is_file() else {}
    for subject in subjects:
        result = audit_subject(subject, condition_reviews)
        for name, rows in zip(tables, result):
            tables[name].extend([rows] if isinstance(rows, dict) else rows)
        row = result[0]
        print(f"{subject.name}: {row['tasks_with_exports']}/6 tasks exported; {row['independently_validated_tasks']} independently validated", flush=True)
    output.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        write_csv(output / f'{name}.csv', rows)
    summary = dict(audited_at_utc=datetime.now(timezone.utc).isoformat(), data_root=str(data_root), subjects=len(subjects))
    summary['subjects_with_all_six_exports'] = [row['subject'] for row in tables['subjects'] if row['all_six_tasks_exported']]
    summary['subjects_with_some_exports'] = [row['subject'] for row in tables['subjects'] if 0 < row['tasks_with_exports'] < 6]
    summary['subjects_without_exports'] = [row['subject'] for row in tables['subjects'] if not row['tasks_with_exports']]
    summary.update(task_status_counts=dict(Counter(row['status'] for row in tables['tasks'])))
    summary.update(saved_hdf5_files=len(tables['exports']), structurally_readable_exports=sum(row['structure_ok'] for row in tables['exports']))
    summary['independently_validated_tasks'] = sum(row['independently_validated'] for row in tables['tasks'])
    summary['condition_review_file'] = str(args.condition_reviews.resolve()) if condition_reviews else None
    summary['scope'] = 'alignedData exports only; six protocol tasks per subject; repeat attempts and historical exports do not add tasks. Checks HDF5 structure, timestamp axes, valid sample counts, 15-sensor shapes and stored validation flags. Input modification times flag review needs; they do not prove source identity or timing accuracy. Clean-trial counts use source-hash-checked condition reviews in the latest alignment reports; trials.csv retains recorded_task. External native-sway reviews are listed without applying them to alignment or revalidating their visual evidence. Does not decode video, refit alignment, or measure independent physical timing error. Running pose jobs can change availability during the scan.'
    (output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2), flush=True)
    print(f'Reports: {output}', flush=True)


if __name__ == '__main__':
    main()
