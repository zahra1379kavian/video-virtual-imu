"""Freeze and audit existing trimmed-video/aligned-IMU pairs without recutting."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import csv
import json
from pathlib import Path
import shutil
from xml.etree import ElementTree as ET

import av
import h5py
import numpy as np

from .common import DATA, POSE_TASKS, PROJECT, TARGETS, TASKS, code_manifest, fall_group, number, read_csv, sha256, subject_ids, write_csv, write_json
from .reference import comparisons, crop_trial, summarize
from .snapshot import Snapshot
from extract_imu_features import Features, analyze_spatial, analyze_temporal, analyze_turns, load_trial
from imu_feature_math import SPATIAL_PARAMETERS
from preprocessing.imu.movement_phase.algorithms import extract
from preprocessing.imu.movement_phase.data import discover_trials


SCHEMA = 'preprocessed_aligned_v1'
VIDEO_NAMES = dict(walk='Walking', turn_360='360_turn', sit_to_stand='Sit_to_Stand')


def dataset_path(value, root):
    path = Path(value)
    if 'preprocessed' in path.parts:
        path = root.joinpath(*path.parts[path.parts.index('preprocessed') + 1:])
    elif not path.is_absolute():
        path = root / path
    path = path.resolve()
    if not path.is_relative_to(root) or {'rawData', 'N882A6'} & set(path.parts):
        raise ValueError(f'Expected a preprocessed input, received {value}')
    return path


def freeze_pairs(data, output, subjects, cameras, workers=2, copy_all=False, alignment_run='latest'):
    data, output = Path(data).resolve(), Path(output).resolve()
    if (data / 'preprocessed').is_dir():
        data /= 'preprocessed'
    selected = subject_ids(subjects) or sorted(p.name for p in data.glob('Sub[0-9][0-9][0-9]') if p.is_dir())
    files, trials, missing = {}, [], []

    def add(path, role, subject=None):
        path = Path(path).resolve(strict=True)
        if path != PROJECT / 'data_information/moveo_metric_data_dictionary.csv':
            dataset_path(path, data)
        row = files.setdefault(str(path), dict(path=str(path), subject=subject, roles=[]))
        if role not in row['roles']:
            row['roles'].append(role)

    add(data / 'Demographic_files/Data sheet_summary final-2026-Apr-2.csv', 'labels')
    add(PROJECT / 'data_information/moveo_metric_data_dictionary.csv', 'dictionary')
    for subject in selected:
        folder, found = data / subject, set()
        add(folder / 'subject_info.json', 'subject', subject)
        for path in discover_trials(folder, alignment_run=alignment_run):
            with h5py.File(path, 'r') as handle:
                meta = json.loads(handle.attrs['alignment_metadata'])
                task = meta['task']
                if task not in TASKS:
                    continue
                if meta['subject'] != subject:
                    raise ValueError(f'Aligned subject mismatch: {path}')
                reference = meta['reference_camera']
                available = meta.get('synchronized_cameras', [reference]) if handle.attrs.get('shared_camera_timeline', False) else [reference]
                chosen = [reference] if cameras == ['reference'] else available if cameras == ['all'] else [c for c in cameras if c in available]
                clean = dataset_path(handle.attrs['imu_source'], data)
                record = dict(subject=subject, session=meta['session'], task=task, trial=clean.stem, aligned=str(path.resolve()), clean=str(clean), reference_camera=reference, cameras=chosen, alignment_run=path.relative_to(folder / 'imu/alignedData').parts[0], videos={}, poses={})
            if not chosen:
                continue
            add(path, 'aligned', subject)
            add(clean, 'clean_metadata', subject)
            report = path.parent / 'alignment.json'
            if report.exists():
                add(report, 'alignment_metadata', subject)
            for camera in sorted(set(chosen + [reference])):
                video = folder / camera / (VIDEO_NAMES[task] + '.mp4')
                pose = folder / 'video_pose' / camera / POSE_TASKS[task] / 'pose_clean.h5'
                record['videos'][camera], record['poses'][camera] = str(video), str(pose)
                add(video, 'trimmed_video', subject)
                add(pose, 'pose', subject)
                add(pose.parent / 'metadata.json', 'pose_metadata', subject)
            trials.append(record)
            found.add(task)
        for task in TASKS:
            summary = folder / 'imu' / (task + '.csv')
            if summary.exists():
                add(summary, 'vendor_summary', subject)
            if task not in found:
                missing.append(dict(subject=subject, task=task, decision='unavailable', reason='No exported aligned pair for the requested cameras in the selected alignment run.'))
        for path in (folder / 'imu/vendor').glob('*'):
            if path.name.endswith('_Trial.csv') or path.name == 'SubjectMetadata.xml':
                add(path, 'vendor', subject)
    if not trials:
        raise ValueError('No exported aligned pairs found in the requested preprocessed dataset.')
    output.mkdir(parents=True, exist_ok=False)
    print(f'Freezing {len(trials)} existing aligned trials and {len(files)} inputs; {sum(Path(p).stat().st_size for p in files) / 1e9:.2f} GB', flush=True)

    def capture(row):
        path = Path(row['path'])
        before = path.stat()
        digest = sha256(path)
        after = path.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise ValueError(f'Input changed while freezing: {path}')
        row = row | dict(size=before.st_size, mtime_ns=before.st_mtime_ns, sha256=digest)
        if copy_all or path.suffix.lower() in ('.csv', '.json', '.xml'):
            relative = Path('preprocessed') / path.relative_to(data) if path.is_relative_to(data) else Path('project') / path.relative_to(PROJECT)
            target = output / 'inputs' / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
            if sha256(target) != digest:
                raise ValueError(f'Input changed while copying: {path}')
            row['copy'] = str(target.relative_to(output))
        return row

    captured = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for row in pool.map(capture, files.values()):
            captured.append(row)
            if len(captured) % 50 == 0:
                print(f'Frozen {len(captured)}/{len(files)} inputs', flush=True)
    manifest = dict(schema_version=SCHEMA, created_utc=datetime.now(timezone.utc).isoformat(), data_root=str(data), subjects=selected, cameras=cameras, alignment_run=alignment_run, files=captured, trials=trials, exclusions=missing, code_sha256=code_manifest())
    write_json(output / 'snapshot.json', manifest)
    write_csv(output / 'exclusions.csv', missing, ['subject', 'task', 'decision', 'reason'])
    snapshot = Snapshot(output)
    labels = {f'Sub{int(float(row["subject.num"])):03d}': row for row in read_csv(snapshot.get(snapshot.files('labels')[0]['path'])) if number(row.get('subject.num')) is not None}
    cohort = []
    for subject in selected:
        label = labels.get(subject, {})
        tasks = {r['task'] for r in trials if r['subject'] == subject}
        cohort.append(dict(subject=subject, previous_falls=label.get('num.falls', ''), future_falls=label.get('1-year f/u', ''), group=fall_group(label.get('num.falls'), label.get('1-year f/u')), walking_pair='walk' in tasks, turning_pair='turn_360' in tasks, walking_and_turning_pairs={'walk', 'turn_360'} <= tasks))
    write_csv(output / 'cohort.csv', cohort)
    return manifest


def check_timestamps(native, elapsed, frames, query, indices, pose, mapping):
    for values in (native, elapsed, frames, query, pose):
        if len(values) < 2 or not np.isfinite(values).all() or np.any(np.diff(values) <= 0):
            raise ValueError('Stored timestamps must be finite and strictly increasing.')
    if len(native) != len(elapsed) or len(frames) != len(query) or len(frames) != len(indices):
        raise ValueError('Aligned timestamp dimensions disagree.')
    if np.any(indices < 0) or np.any(indices >= len(pose)) or np.any(np.diff(indices) <= 0):
        raise ValueError('Aligned frame indices are outside the trimmed pose timeline.')
    native_error = float(np.max(np.abs(native - (mapping['offset_s'] + mapping['rate'] * elapsed))))
    frame_error = float(np.max(np.abs(frames - (mapping['offset_s'] + mapping['rate'] * query))))
    pose_error = float(np.max(np.abs(frames - pose[indices])))
    if max(native_error, frame_error, pose_error) > 1e-6:
        raise ValueError('Aligned timestamps disagree with the stored map or decoded pose timestamps.')
    return dict(native_map_error_s=native_error, frame_map_error_s=frame_error, frame_pose_error_s=pose_error)


def audit_pairs(snapshot, output):
    if snapshot.manifest['schema_version'] != SCHEMA:
        raise ValueError('Create a preprocessed aligned-pair snapshot; raw-source snapshots are not supported here.')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    rows, issues = [], []
    for record in snapshot.manifest['trials']:
        try:
            with h5py.File(snapshot.get(record['aligned']), 'r') as handle:
                meta = json.loads(handle.attrs['alignment_metadata'])
                if (meta['subject'], meta['task'], meta['reference_camera']) != (record['subject'], record['task'], record['reference_camera']):
                    raise ValueError('Aligned identity differs from the frozen pair manifest.')
                if meta['imu_map']['status'] not in ('accepted', 'estimated'):
                    raise ValueError('The existing alignment has no usable clock map.')
                ref = record['reference_camera']
                with h5py.File(snapshot.get(record['poses'][ref]), 'r') as pose:
                    pose_t = pose['timestamps'][:]
                native = handle['Native/timestamps'][:]
                checks = check_timestamps(native, handle['Native/u'][:], handle['Frames/timestamps'][:], handle['Frames/imu_query_u'][:], handle['Frames/frame_index'][:], pose_t, meta['imu_map'])
                for camera in record['cameras']:
                    video = snapshot.get(record['videos'][camera])
                    with h5py.File(snapshot.get(record['poses'][camera]), 'r') as pose:
                        timestamps = pose['timestamps'][:]
                    metadata = json.loads(snapshot.get(Path(record['poses'][camera]).parent / 'metadata.json').read_text())
                    if dataset_path(metadata['source_video'], Path(snapshot.manifest['data_root'])) != Path(record['videos'][camera]):
                        raise ValueError('Pose metadata identifies a different trimmed video.')
                    source_stat = metadata.get('source_video_stat', {})
                    if source_stat.get('size') is not None and video.stat().st_size != source_stat['size']:
                        raise ValueError('Trimmed video size changed since pose extraction.')
                    with av.open(str(video)) as container:
                        stream = container.streams.video[0]
                        if stream.frames and stream.frames != len(timestamps):
                            raise ValueError('Trimmed video frame count differs from the stored decoded pose timestamps.')
                    if len(timestamps) < 2 or not np.isfinite(timestamps).all() or np.any(np.diff(timestamps) <= 0):
                        raise ValueError('Camera pose timestamps are not strictly increasing.')
                    start, end = max(float(native[0]), float(timestamps[0])), min(float(native[-1]), float(timestamps[-1]))
                    if end <= start:
                        raise ValueError('Trimmed video and aligned native samples do not overlap.')
                    rows.append(record | checks | dict(camera=camera, video=str(video), video_start_s=start, video_end_s=end, native_samples=len(native), alignment_status=meta['imu_map']['status'], independently_validated=meta.get('independently_validated', False), camera_synchronization_basis=meta.get('camera_synchronization_basis', 'reference_camera_only'), status='usable_estimated' if not meta.get('independently_validated') else 'usable_validated'))
        except (OSError, ValueError, KeyError, IndexError) as error:
            issues.append(dict(subject=record['subject'], trial=record['trial'], reason=str(error)))
    write_json(output / 'pairs.json', rows)
    fields = ['subject', 'session', 'task', 'trial', 'alignment_run', 'camera', 'reference_camera', 'aligned', 'video', 'video_start_s', 'video_end_s', 'native_samples', 'alignment_status', 'independently_validated', 'camera_synchronization_basis', 'native_map_error_s', 'frame_map_error_s', 'frame_pose_error_s', 'status']
    write_csv(output / 'pairs.csv', [{k: r.get(k) for k in fields} for r in rows], fields)
    write_csv(output / 'issues.csv', issues, ['subject', 'trial', 'reason'])
    report = dict(trials=len(snapshot.manifest['trials']), pairs=len(rows), tasks=dict(Counter(r['task'] for r in snapshot.manifest['trials'])), issues=len(issues), independently_validated_pairs=sum(bool(r['independently_validated']) for r in rows), timestamp_check='Stored decoded pose timestamps and existing aligned clock maps; video header checked, video not fully redecoded.', exclusions=snapshot.manifest['exclusions'])
    write_json(output / 'report.json', report)
    return report


def vendor_cycles(path, task):
    with Path(path).open(encoding='utf-8-sig', newline='') as handle:
        table = {r[0]: r[5:] for r in csv.reader(handle) if r}
    cycles = []
    for side, letter in [('left', 'L'), ('right', 'R')] if task == 'walk' else [('', '')]:
        prefix = 'Gait - Lower Limb - '
        labels = dict(end_s=f'{prefix}Initial Contact Next {letter} (s)', duration_s=f'{prefix}Gait Cycle Duration {letter} (s)', gait_speed=f'{prefix}Gait Speed {letter} (m/s)', stride_length=f'{prefix}Stride Length {letter} (m)', cadence=f'{prefix}Cadence {letter} (steps/min)') if task == 'walk' else dict(start_s='Turns - Turn (s)', duration_s='Turns - Duration (s)', peak='Turns - Turn Velocity (degrees/s)')
        count = len(table.get(labels['duration_s'], []))
        for index in range(count):
            row = {key: number(table.get(label, [])[index]) if index < len(table.get(label, [])) else None for key, label in labels.items()}
            if row['duration_s'] is None or row['duration_s'] <= 0:
                continue
            clock = row['end_s'] if task == 'walk' else row['start_s']
            if clock is None:
                continue
            row['start_s' if task == 'walk' else 'end_s'] = clock - row['duration_s'] if task == 'walk' else clock + row['duration_s']
            cycles.append(row | dict(side=side, cycle=index + 1))
    return cycles


def window_vendor(vendor, cycles, elapsed, valid, task):
    selected = []
    for row in cycles:
        a, b = np.searchsorted(elapsed, [row['start_s'], row['end_s']])
        if row['start_s'] >= elapsed[0] and row['end_s'] <= elapsed[-1] and b > a and valid[a:b + 1].all() and np.max(np.diff(elapsed[max(0, a - 1):min(len(elapsed), b + 1)])) <= .1:
            selected.append(row)
    result = {'status': vendor.get('status', 'missing')}
    if task == 'walk':
        for side, letter in [('left', 'l'), ('right', 'r')]:
            rows = [r for r in selected if r['side'] == side]
            for name, key in [('gait_speed', 'gait_speed'), ('cadence', 'cadence'), ('gait_cycle_duration', 'duration_s')]:
                values = [r[key] for r in rows if r.get(key) is not None]
                result[f'lower_limb_{name}_{letter}_mean'] = float(np.mean(values)) if values else None
                if name == 'gait_cycle_duration':
                    result[f'lower_limb_{name}_{letter}_std'] = float(np.std(values, ddof=1)) if len(values) > 1 else None
    else:
        result['turns_n'] = len(selected)
        for field, key in [('turns_duration_mean', 'duration_s'), ('turns_turn_velocity_mean', 'peak')]:
            values = [r[key] for r in selected if r.get(key) is not None]
            result[field] = float(np.mean(values)) if values and len(values) == len(selected) else None
    return result, selected


def audit_reference(snapshot, paired, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    pairs = json.loads((Path(paired) / 'pairs.json').read_text())
    accepted = {r['aligned'] for r in pairs}
    vendors, tables, logs = {}, {}, {}
    for entry in snapshot.files('vendor_summary'):
        vendors[entry['subject'], Path(entry['path']).stem] = read_csv(snapshot.get(entry['path']))
    for entry in snapshot.files('vendor'):
        path = snapshot.get(entry['path'])
        if path.name == 'SubjectMetadata.xml':
            logs[entry['subject']] = {t.get('fileName'): t.findtext('log', '') for t in ET.parse(path).getroot().iter('trial')}
        else:
            with path.open(encoding='utf-8-sig', newline='') as handle:
                identity = next((r[1] for r in csv.reader(handle) if len(r) > 1 and r[0] == 'File Name'), None)
            if identity:
                key = (entry['subject'], Path(identity).stem)
                if key in tables:
                    raise ValueError(f'Ambiguous APDM per-cycle table: {key}')
                tables[key] = path
    features, rows, boundaries, issues, cycles_out = [], [], [], [], []
    for record in snapshot.manifest['trials']:
        if record['task'] not in ('walk', 'turn_360') or record['aligned'] not in accepted:
            continue
        print(f'Aligned reference {record["subject"]}/{record["trial"]}', flush=True)
        try:
            snapshot.get(record['clean'])
            trial = load_trial(snapshot.get(record['aligned']))
            windows = [r for r in pairs if r['aligned'] == record['aligned']]
            start, end = max(r['video_start_s'] for r in windows), min(r['video_end_s'] for r in windows)
            a = np.searchsorted(trial['video_t'], start, side='left')
            b = np.searchsorted(trial['video_t'], end, side='right')
            if b <= a:
                raise ValueError('Requested cameras have no shared aligned interval.')
            trial = crop_trial(trial, int(trial['time_us'][a]), int(trial['time_us'][b - 1]) + 1)
            phase = extract(trial)
            result = Features(trial, phase)
            details = output / record['subject'] / record['trial']
            details.mkdir(parents=True)
            if record['task'] == 'walk':
                observations = analyze_temporal(result)
                strides, rejected, _ = analyze_spatial(result, SPATIAL_PARAMETERS)
                write_csv(details / 'strides.csv', strides, ['side', 'sensor', 'block', 'start_index', 'end_index', 'start_s', 'end_s', 'duration_s', 'length_m', 'speed_m_s', 'velocity_correction_m_s', 'height_change_m', 'straight'])
                write_csv(details / 'rejected_strides.csv', rejected, ['side', 'sensor', 'block', 'start_index', 'end_index', 'start_s', 'end_s', 'duration_s', 'reason', 'length_m', 'velocity_correction_m_s', 'height_change_m'])
                write_csv(details / 'temporal_observations.csv', observations, ['feature', 'side', 'value', 'unit', 'start_s', 'end_s'])
            else:
                analyze_turns(result)
            native = [r for r in result.rows if r['feature'] in TARGETS]
            features.extend(native)
            matching = [r for r in vendors.get((record['subject'], record['task']), []) if Path(r['h5_file']).stem == record['trial']]
            if len(matching) > 1:
                raise ValueError('Ambiguous APDM recording summary.')
            vendor = matching[0] if matching else {}
            table = tables.get((record['subject'], record['trial']))
            cycles = vendor_cycles(table, record['task']) if table else []
            elapsed = (trial['time_us'].astype(np.int64) - int(trial['attrs']['recording_start_us'])) / 1e6
            valid = trial['valid'].copy()
            for sensor in trial['sensors'].values():
                valid &= sensor['valid']
            matched, selected = window_vendor(vendor, cycles, elapsed, valid, record['task'])
            selected_ids = {(r['side'], r['cycle']) for r in selected}
            cycles_out.extend(r | dict(subject=record['subject'], trial=record['trial'], task=record['task'], included=(r['side'], r['cycle']) in selected_ids) for r in cycles)
            if record['task'] == 'turn_360':
                first = min(cycles, key=lambda r: r['start_s']) if cycles else None
                first_complete = bool(first and ('', first['cycle']) in selected_ids)
                boundaries.append(dict(subject=record['subject'], trial=record['trial'], aligned_start_elapsed_s=float(elapsed[0]), aligned_end_elapsed_s=float(elapsed[-1]), apdm_first_turn_start_s=first['start_s'] if first else None, apdm_first_turn_end_s=first['end_s'] if first else None, first_turn_in_aligned_coverage=first_complete, boundary_truncated_turns=sum('boundary_truncated' in t['flags'] for t in phase['turns']), prefix_recovery=False))
            log = logs.get(record['subject'], {}).get(record['trial'] + '.h5', '')
            comparison = comparisons(record, native, matched if vendor else None, log, dict(status='aligned_boundaries_checked'))
            for row in comparison:
                row.update(scope='aligned_native_vs_APDM_cycles_within_aligned_coverage', vendor_cycles=len([r for r in selected if not row['side'] or r['side'] == row['side']]), exact_cycle_matching=False, alignment_independently_validated=trial['alignment'].get('independently_validated', False))
            rows.extend(comparison)
            write_json(details / 'timing.json', dict(aligned_file=record['aligned'], native_time_base='clean task seconds', vendor_time_base='recording origin elapsed seconds', clean_trim_s=float(trial['attrs']['cut_elapsed_s']), alignment=trial['alignment']['imu_map'], prefix_recovery=False))
        except (ValueError, KeyError, OSError) as error:
            issues.append(dict(subject=record['subject'], trial=record['trial'], reason=str(error)))
    participants, summary = summarize(rows)
    write_csv(output / 'features.csv', features)
    write_csv(output / 'vendor_comparison.csv', rows)
    write_csv(output / 'participant_comparison.csv', participants)
    write_csv(output / 'summary.csv', summary)
    cycle_fields = ['subject', 'trial', 'task', 'side', 'cycle', 'start_s', 'end_s', 'duration_s', 'gait_speed', 'stride_length', 'cadence', 'peak', 'included']
    write_csv(output / 'apdm_cycles.csv', [{k: r.get(k) for k in cycle_fields} for r in cycles_out], cycle_fields)
    write_csv(output / 'turn_boundary_audit.csv', boundaries)
    write_csv(output / 'issues.csv', issues, ['subject', 'trial', 'reason'])
    report = dict(summary=summary, issues=len(issues), extraction='Native/Sensors from existing alignedData; original trimmed clips and maps retained.', reference_validated=False, interpretation='APDM cycles are restricted to aligned native coverage. Event detection and cycle inclusion can still differ; this is a descriptive check, not exact-cycle or independent reference validation. Rounded vendor cycle values limit precision. No calibration, raw input access, prefix recovery or recutting.')
    write_json(output / 'report.json', report)
    return report
