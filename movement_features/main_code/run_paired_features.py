#!/usr/bin/env python3
"""Run both extractors for subjects with paired inputs and export workbooks."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys

import h5py
import numpy as np
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill
from openpyxl.utils import get_column_letter

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from clinical_features import read_anthropometry, read_clinical, sha256
from extract_imu_features import DEFAULT_DATA
from feature_paths import ARCHIVE_OUTPUT, PAIRED_OUTPUT
from muscle_features import DEFAULT_CONFIG, merge_anthropometry
from preprocessing.imu.movement_phase.data import discover_trials


HERE = Path(__file__).resolve().parent
TASKS = {'walk': 'walking', 'turn_360': '360_turn', 'sit_to_stand': 'sit_to_stand', 'tug': 'tug'}
FIELDS = ['feature', 'value', 'unit', 'measure', 'subject', 'modality', 'task', 'condition', 'channel', 'trial', 'side', 'axis', 'window', 'status', 'n', 'sample_sd', 'cv_percent', 'coverage', 'interpolated_fraction', 'start_s', 'end_s', 'time_base', 'record_id', 'category', 'sensors', 'quality', 'pose_review_status', 'boundary_uncertainty_s', 'frame_index', 'frame_time_s', 'frame_example', 'details_file', 'events_file', 'phases_file', 'trajectories_file', 'source_pose', 'source_video', 'source', 'source_table', 'method', 'definition', 'requirements', 'publication', 'notes']
FIELDS += ['source_stage', 'analysis_scope', 'condition_status', 'recorded_condition', 'source_status']
FIELDS += ['sensitivity_lower', 'sensitivity_upper']
FIELDS += ['sway_feature_id', 'sway_feature', 'signal_domain', 'signal_source']
NUMERIC = {'value', 'n', 'sample_sd', 'cv_percent', 'coverage', 'interpolated_fraction', 'start_s', 'end_s', 'boundary_uncertainty_s', 'frame_index', 'frame_time_s'}
NUMERIC.update(['sensitivity_lower', 'sensitivity_upper'])


def write_csv(path, rows, fields=None):
    fields = fields or list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path):
    with path.open(newline='', encoding='utf-8') as handle:
        return list(csv.DictReader(handle))


def video_task(metadata):
    if metadata['task'] == 'sway':
        return {'eyes_open': 'sway_open', 'eyes_closed': 'sway_close'}.get(metadata.get('condition'), 'sway')
    return TASKS.get(metadata['task'])


def select_subjects(root, count, excluded=(), subjects=None):
    selected, inventory = [], []
    for subject in sorted(root.glob('Sub[0-9][0-9][0-9]')):
        clips = sorted(p.parent for p in (subject / 'video_pose').glob('ch*/*/pose_clean.h5') if (p.parent / 'metadata.json').is_file() and not (p.parent / '.pose_publish.json').exists())
        pose_tasks = sorted({p.name for p in clips})
        trials = []
        for path in discover_trials(subject):
            with h5py.File(path, 'r') as handle:
                metadata = json.loads(handle.attrs.get('alignment_metadata', '{}'))
                task = video_task(metadata)
                trials.append(dict(path=str(path), task=metadata['task'], condition=metadata.get('condition', ''), video_task=task, id=metadata.get('id'), samples=len(handle['Native/u'])))
        shared_tasks = sorted(set(pose_tasks) & {trial['video_task'] for trial in trials if trial['samples'] >= 3})
        requested = subjects is None or subject.name in subjects
        eligible = bool(shared_tasks) and subject.name not in excluded and requested
        if subject.name in excluded:
            reason = 'already processed in excluded run'
        elif not requested:
            reason = 'outside requested subjects'
        elif not clips and not trials:
            reason = 'missing completed pose and aligned IMU data'
        elif not clips:
            reason = 'missing completed pose data'
        elif not trials:
            reason = 'missing aligned IMU data'
        else:
            reason = 'paired inputs present' if shared_tasks else 'no common completed task'
        inventory.append(dict(subject=subject.name, selected=eligible, pose_clips=len(clips), pose_tasks=';'.join(pose_tasks), imu_trials=len(trials), imu_tasks=';'.join(sorted({trial['video_task'] or trial['task'] for trial in trials})), shared_tasks=';'.join(shared_tasks), reason=reason))
        if eligible:
            selected.append(dict(subject=subject.name, pose_folders=[str(p) for p in clips], imu_trials=trials))
        if count is not None and len(selected) == count:
            break
    if count is not None and len(selected) < count:
        raise ValueError(f'Only {len(selected)} subjects have paired inputs; {count} requested')
    if not selected:
        raise ValueError('No remaining subjects have paired inputs')
    return selected, inventory


def run_extractor(command, log):
    with log.open('w') as handle:
        result = subprocess.run(command, stdout=handle, stderr=subprocess.STDOUT)
    return dict(command=command, log=str(log), returncode=result.returncode)


def sway_annotations(selected, annotations):
    resolved = deepcopy(annotations)
    for subject in selected:
        clips = resolved.setdefault(subject['subject'], {}).setdefault('clips', {})
        pending = {}
        for folder in subject['pose_folders']:
            folder = Path(folder)
            if folder.name in ('sway_open', 'sway_close'):
                key = f'{folder.parent.name}/{folder.name}'
                config = clips.setdefault(key, {})
                if config.get('scored_interval_s') is None:
                    pending[key] = (folder, config)
        intervals = {}
        for trial in subject['imu_trials']:
            task = trial['video_task']
            if task not in ('sway_open', 'sway_close') or not any(key.endswith('/' + task) for key in pending):
                continue
            path = Path(trial['path'])
            with h5py.File(path, 'r') as handle:
                metadata = json.loads(handle.attrs['alignment_metadata'])
                times = handle['Native/timestamps'][:]
                mapping = metadata.get('imu_map', {})
                if metadata.get('subject') != subject['subject'] or video_task(metadata) != task:
                    raise ValueError(f'Sway trial identity does not match {path}')
                if len(times) < 2 or not np.isfinite(times).all() or np.any(np.diff(times) <= 0) or mapping.get('status') not in ('accepted', 'estimated'):
                    raise ValueError(f'Sway trial needs a usable video clock map: {path}')
                cameras = metadata.get('synchronized_cameras', []) if handle.attrs.get('shared_camera_timeline', False) else [metadata['reference_camera']]
            bounds = [float(times[0]), float(times[-1] + np.median(np.diff(times)))]
            source = dict(path=str(path), sha256=sha256(path), trial=metadata['id'], alignment_status=mapping['status'], independently_validated=metadata.get('independently_validated', False), time_base='source_video_presentation_seconds', method='Mapped paired trial extent; final sample plus one native sample period; timing only, feature values remain video-derived.')
            for camera in cameras:
                intervals.setdefault(f'{camera}/{task}', []).append(dict(scored_interval_s=bounds, scored_interval_source=source))
        for key, (folder, config) in pending.items():
            matches = intervals.get(key, [])
            if len(matches) != 1:
                raise ValueError(f'{subject["subject"]}/{key} needs one mapped sway trial or an explicit scored_interval_s in --annotations; found {len(matches)} trials')
            matched = deepcopy(matches[0])
            with h5py.File(folder / 'pose_clean.h5', 'r') as handle:
                times = handle['timestamps'][:]
            if len(times) < 2 or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
                raise ValueError(f'Sway clip needs a usable pose clock: {folder}')
            pose_bounds = [float(times[0]), float(times[-1] + np.median(np.diff(times)))]
            mapped_bounds = matched['scored_interval_s']
            bounds = [max(mapped_bounds[0], pose_bounds[0]), min(mapped_bounds[1], pose_bounds[1])]
            if bounds[0] >= bounds[1]:
                raise ValueError(f'{subject["subject"]}/{key} has no overlap with its mapped sway trial')
            if bounds != mapped_bounds:
                matched['scored_interval_s'] = bounds
                matched['scored_interval_source'].update(mapped_interval_s=mapped_bounds, pose_interval_s=pose_bounds, clipped_to_pose=True)
                matched['scored_interval_source']['method'] += ' Scoring interval intersected with this camera pose extent; no missing video duration is extrapolated.'
            config.update(matched)
    return resolved


def normalize(row, modality, table, output, number):
    result = row.copy()
    if modality == 'video_pose':
        result['feature'] = result.pop('metric')
        source_root = table.parent
        for field in ('details_file', 'frame_example'):
            if result.get(field):
                result[field] = str((source_root / result[field]).relative_to(output))
        channel, task = row.get('channel'), row.get('task')
        if channel and task:
            for field, suffix in [('trajectories_file', 'trajectories'), ('events_file', 'events')]:
                path = source_root / 'details' / f'{channel}_{task}_{suffix}.csv'
                if path.is_file():
                    result[field] = str(path.relative_to(output))
    else:
        if result.get('details_file'):
            result['details_file'] = str((table.parent / result['details_file']).relative_to(output))
        result['events_file'] = str((table.parent / 'events.csv').relative_to(output)) if (table.parent / 'events.csv').is_file() else ''
        result['phases_file'] = str((table.parent / 'phases.csv').relative_to(output)) if (table.parent / 'phases.csv').is_file() else ''
    result.update(modality=modality, source_table=str(table.relative_to(output)), record_id=f'{row["subject"]}:{modality}:{number:05d}', time_base='source_video_presentation_seconds' if modality == 'video_pose' else 'imu_clean_task_seconds')
    if row.get('analysis_scope') == 'vendor_reference':
        result['time_base'] = 'vendor_trial_summary'
    for field in NUMERIC:
        value = result.get(field)
        if value not in (None, ''):
            result[field] = float(value)
    return result


def write_workbook(path, rows):
    workbook = Workbook()
    workbook.remove(workbook.active)
    for sheet, modality in [('video', 'video_pose'), ('imu', 'imu')]:
        worksheet = workbook.create_sheet(sheet)
        worksheet.append(FIELDS)
        for row in rows:
            if row['modality'] == modality:
                worksheet.append([row.get(field) for field in FIELDS])
        worksheet.freeze_panes = 'C2'
        worksheet.auto_filter.ref = worksheet.dimensions
        worksheet.row_dimensions[1].height = 24
        for cell in worksheet[1]:
            cell.font = Font(color='FFFFFF', bold=True)
            cell.fill = PatternFill('solid', fgColor='24445C')
        for index, field in enumerate(FIELDS, 1):
            worksheet.column_dimensions[get_column_letter(index)].width = 48 if field in ('feature', 'measure', 'notes') else 22
        for cells in worksheet.iter_rows(min_row=2):
            cells[1].number_format = '0.#########'
            for cell in cells:
                if isinstance(cell.value, str):
                    cell.data_type = 's'
    workbook.save(path)


def export_run(output, selected, imu_root, clinical_root):
    all_rows, clinical, clinical_provenance, summary, keyframe_sources = [], [], {}, [], []
    for subject in selected:
        name = subject['subject']
        rows = []
        video_root = output / 'video' / name
        video_manifest = json.loads((video_root / 'manifest.json').read_text())
        for table in sorted(video_root.glob('[0-9][0-9]_*.csv')):
            for row in read_csv(table):
                rows.append(normalize(row, 'video_pose', table, output, len(rows) + 1))
        for table in sorted((imu_root / name).glob('*/features.csv')):
            for row in read_csv(table):
                rows.append(normalize(row, 'imu', table, output, len(rows) + 1))
            trial_manifest = json.loads((table.parent / 'manifest.json').read_text())
            if trial_manifest.get('analysis_scope') == 'vendor_reference':
                continue
            alignment = trial_manifest['alignment']
            for kind in ['events', 'phases', 'temporal_observations', 'strides', 'rejected_strides', 'turn_step_events']:
                path = table.parent / f'{kind}.csv'
                if not path.is_file():
                    continue
                keyframe_sources.append(dict(subject=name, modality='imu', task=trial_manifest['task'], condition=trial_manifest['condition'], trial=alignment.get('id'), kind=kind, path=str(path.relative_to(output)), time_base='imu_clean_task_seconds; events/phases also contain mapped video seconds', source=trial_manifest['source'], alignment_validated=alignment.get('independently_validated', False), reference_camera=alignment.get('reference_camera', ''), alignment_manifest=str((table.parent / 'manifest.json').relative_to(output))))
        for item in video_manifest['inputs']:
            channel, task = item['clip'].split('/')
            for path in sorted((video_root / 'details').glob(f'{channel}_{task}_*.csv')):
                keyframe_sources.append(dict(subject=name, modality='video_pose', task=task, channel=channel, kind=path.stem.removeprefix(f'{channel}_{task}_'), path=str(path.relative_to(output)), time_base='source_video_presentation_seconds; normalized waveforms use phase_percent', source=item['source_video'], pose_review_status=item.get('pose_review_status', 'unknown')))
        for modality in ['video_pose', 'imu']:
            values = [row for row in rows if row['modality'] == modality]
            if not values or not any(row.get('value') is not None and row.get('value') != '' for row in values):
                raise ValueError(f'{name} has no numeric {modality} features; inspect extractor logs')
            summary.append(dict(subject=name, modality=modality, rows=len(values), numeric_rows=sum(row.get('value') is not None and row.get('value') != '' for row in values), status_counts=json.dumps(dict(Counter(row['status'] for row in values)), sort_keys=True)))
        clinical_rows, provenance = read_clinical(name, clinical_root)
        clinical.extend(clinical_rows)
        clinical_provenance[name] = provenance
        write_workbook(output / f'{name}.xlsx', rows)
        write_csv(output / f'{name}_features.csv', rows, FIELDS)
        all_rows.extend(rows)
        print(f'{name}: exported {len(rows)} feature rows to {name}.xlsx', flush=True)
    write_csv(output / 'features_long.csv', all_rows, FIELDS)
    write_csv(output / 'clinical_reference.csv', clinical)
    write_csv(output / 'feature_summary.csv', summary)
    write_csv(output / 'keyframe_sources.csv', keyframe_sources)
    return summary, clinical_provenance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument('--count', type=int, default=10)
    selection.add_argument('--all', action='store_true', help='Select every eligible subject')
    selection.add_argument('--subjects', nargs='+', help='Process exactly these subjects, e.g. 021 022 Sub024')
    parser.add_argument('--exclude-run', nargs='+', type=Path, default=[], help='Completed run directories whose subjects should be skipped')
    parser.add_argument('--data-root', type=Path, default=DEFAULT_DATA)
    parser.add_argument('--output', type=Path, default=PAIRED_OUTPUT, help='Persistent subject folder; new subjects are added and selected subjects are updated')
    parser.add_argument('--archive', type=Path, default=ARCHIVE_OUTPUT, help='Extraction history and previous subject versions')
    parser.add_argument('--frames', choices=['none', 'best', 'all'], default='none')
    parser.add_argument('--annotations', type=Path)
    parser.add_argument('--imu-config', type=Path, help='Optional native IMU feature configuration, including reviewed_rises and measured body_mass_kg')
    parser.add_argument('--muscle-config', type=Path, default=DEFAULT_CONFIG, help='Shared functional power inputs; loaded automatically by both extractors')
    args = parser.parse_args()
    if args.count < 1:
        parser.error('--count must be positive')
    excluded = set()
    for run in args.exclude_run:
        previous = json.loads((run / 'run.json').read_text())
        if previous['status'] != 'complete':
            parser.error(f'Only completed runs can be excluded: {run}')
        excluded.update(subject['subject'] for subject in previous['selected'])
    requested = list(dict.fromkeys(f'Sub{int(value.lower().removeprefix("sub")):03d}' for value in args.subjects)) if args.subjects else None
    count = None if args.all or requested else args.count
    selected, inventory = select_subjects(args.data_root, count, excluded, requested)
    missing = set(requested or []) - {subject['subject'] for subject in selected}
    if missing:
        parser.error('Requested subjects lack paired inputs or were excluded: ' + ', '.join(sorted(missing)))
    output = args.archive.resolve() / 'runs' / datetime.now(timezone.utc).strftime('run_%Y%m%dT%H%M%S_%fZ')
    output.mkdir(parents=True, exist_ok=False)
    write_csv(output / 'subject_availability.csv', inventory)
    selection_note = 'Eligible subjects in numeric order, excluding subjects from the specified completed runs; at least one completed pose task with aligned native IMU data. Partial task coverage is retained.'
    manifest = dict(created_utc=datetime.now(timezone.utc).isoformat(), selection=selection_note, requested_count=count, requested_subjects=requested, excluded_subjects=sorted(excluded), excluded_runs=[str(run.resolve()) for run in args.exclude_run], data_root=str(args.data_root), selected=selected, status='running', frames=args.frames, source_code_sha256={path.name: sha256(path) for path in HERE.glob('*.py')}, package_versions={})
    for package in ['numpy', 'scipy', 'h5py', 'openpyxl']:
        from importlib.metadata import version
        manifest['package_versions'][package] = version(package)
    manifest_path = output / 'run.json'
    manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')
    subjects = [subject['subject'] for subject in selected]
    muscle_config = json.loads(args.muscle_config.read_text())
    for subject in subjects:
        anthropometry = read_anthropometry(subject, args.data_root / 'Demographic_files')
        muscle_config[subject] = merge_anthropometry(muscle_config.get('defaults', {}) | muscle_config.get(subject, {}), anthropometry)
    resolved_config = output / 'muscle_feature_config.json'
    resolved_config.write_text(json.dumps(muscle_config, indent=2) + '\n')
    manifest.update(muscle_config_file=str(args.muscle_config.resolve()), muscle_config_sha256=sha256(args.muscle_config), resolved_muscle_config=str(resolved_config.relative_to(output)))
    common = ['--subjects', *subjects, '--data-root', str(args.data_root)]
    common.extend(['--muscle-config', str(resolved_config)])
    video_command = [sys.executable, str(HERE / 'extract_movement_features.py'), *common, '--no-clinical', '--output', str(output / 'video'), '--frames', args.frames]
    annotations = json.loads(args.annotations.read_text()) if args.annotations else {}
    resolved_annotations = output / 'video_annotations.json'
    resolved_annotations.write_text(json.dumps(sway_annotations(selected, annotations), indent=2) + '\n')
    manifest.update(video_annotations_file=resolved_annotations.name, video_annotations_sha256=sha256(resolved_annotations), annotations_file=str(args.annotations.resolve()) if args.annotations else None)
    video_command.extend(['--annotations', str(resolved_annotations)])
    imu_command = [sys.executable, str(HERE / 'extract_imu_features.py'), *common, '--stage', 'aligned', '--output', str(output / 'imu')]
    if args.imu_config:
        imu_command.extend(['--config', str(args.imu_config.resolve())])
    print(f'Selected {", ".join(subjects)}; output: {output}', flush=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(run_extractor, video_command, output / 'video.log'), pool.submit(run_extractor, imu_command, output / 'imu.log')]
        manifest['commands'] = [future.result() for future in futures]
    if any(command['returncode'] for command in manifest['commands']):
        manifest['status'] = 'failed'
        manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')
        raise RuntimeError(f'Extractor failed; see {output}/video.log and imu.log')
    imu_root, = (output / 'imu').glob('run_*')
    manifest['feature_summary'], manifest['clinical_provenance'] = export_run(output, selected, imu_root, args.data_root / 'Demographic_files')
    manifest.update(status='complete', completed_utc=datetime.now(timezone.utc).isoformat(), imu_run=str(imu_root.relative_to(output)))
    manifest['export_sha256'] = {path.name: sha256(path) for path in output.iterdir() if path.suffix in ('.xlsx', '.csv')}
    manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')
    print(f'Complete: {output}', flush=True)
    from consolidate_paired_results import consolidate
    consolidate([output], args.output, args.archive)


if __name__ == '__main__':
    main()
