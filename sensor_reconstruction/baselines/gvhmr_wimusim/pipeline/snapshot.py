"""Freeze content identities; preserve small inputs and verify external large files."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import shutil

import h5py

from .common import DATA, POSE_TASKS, PROJECT, TASKS, code_manifest, fall_group, number, read_csv, sha256, write_csv, write_json


class Snapshot:
    def __init__(self, folder):
        self.folder = Path(folder).resolve()
        self.path = self.folder / 'snapshot.json'
        self.manifest = json.loads(self.path.read_text())
        self.entries = {row['path']: row for row in self.manifest['files']}
        self.checked = {}

    def get(self, path):
        row = self.entries[str(path)]
        source = self.folder / row['copy'] if row.get('copy') else Path(path)
        stat = source.stat()
        identity = (stat.st_size, stat.st_mtime_ns)
        if self.checked.get(str(source)) != identity:
            if stat.st_size != row['size'] or sha256(source) != row['sha256']:
                raise ValueError(f'Frozen input changed: {source}')
            after = source.stat()
            if identity != (after.st_size, after.st_mtime_ns):
                raise ValueError(f'Input changed during verification: {source}')
            self.checked[str(source)] = identity
        return source

    def files(self, role, subject=None):
        return [row for row in self.manifest['files'] if role in row['roles'] and (subject is None or row.get('subject') == subject)]


def inventory(data, subjects, cameras):
    files, trials = {}, []

    def add(path, role, subject=None):
        path = path.resolve(strict=True)
        item = files.setdefault(str(path), dict(path=str(path), roles=[], subject=subject))
        if role not in item['roles']:
            item['roles'].append(role)

    labels = data / 'preprocessed/Demographic_files/Data sheet_summary final-2026-Apr-2.csv'
    add(labels, 'labels')
    add(PROJECT / 'data_information/moveo_metric_data_dictionary.csv', 'dictionary')
    add(PROJECT / 'video_segmentation_tool/video_prepdro_timing.txt', 'timing')
    for subject in subjects:
        folder = data / 'preprocessed' / subject
        add(folder / 'subject_info.json', 'subject', subject)
        feature = data / 'Extracted_features/all_subjects' / subject / 'features.csv'
        if feature.is_file():
            add(feature, 'existing_features', subject)
        for path in sorted((folder / 'imu/cleanData').glob('*.h5')):
            with h5py.File(path, 'r') as handle:
                attrs = handle.attrs
                if attrs['task'] not in TASKS:
                    continue
                if attrs['subject'] != subject:
                    raise ValueError(f'Subject identity mismatch: {path}')
                times = handle['Time'][:].reshape(-1)
                trial = dict(subject=subject, session=str(attrs['session']), task=str(attrs['task']), condition=str(attrs['condition']), trial=path.stem, clean=str(path.resolve()), raw=str((folder / 'imu/rawData' / path.name).resolve()), origin_us=int(attrs['recording_start_us']), clean_start_us=int(times[0]), end_us=int(times[-1]), status=str(attrs['status']))
                trials.append(trial)
            add(path, 'clean', subject)
            if Path(trial['raw']).is_file():
                add(Path(trial['raw']), 'raw', subject)
        for task in TASKS:
            path = folder / 'imu' / (task + '.csv')
            if path.is_file():
                add(path, 'vendor_summary', subject)
        for path in sorted((folder / 'imu/vendor').glob('*')):
            if path.suffix.lower() in ('.csv', '.xml'):
                add(path, 'vendor', subject)
        for path in sorted((data / 'N882A6' / subject / 'Video').glob('*')):
            match = re.search(r'(?:^|_)(ch\d+)(?:_|\.)', path.name, re.I)
            if path.suffix.lower() in ('.dav', '.avi', '.mp4', '.mov', '.mkv') and match and ('all' in cameras or match[1].lower() in cameras):
                add(path, 'source_video', subject)
        for path in sorted((folder / 'video_pose').glob('ch*/*/pose_clean.h5')):
            camera, task = path.parent.parent.name, path.parent.name
            if task not in POSE_TASKS.values() or ('all' not in cameras and camera not in cameras):
                continue
            add(path, 'pose', subject)
            for name in ('metadata.json', 'qc.json'):
                if (path.parent / name).is_file():
                    add(path.parent / name, 'pose_metadata', subject)
        for path in sorted(folder.glob('ch*/*.mp4')):
            if path.stem.lower() in POSE_TASKS.values() and ('all' in cameras or path.parent.name in cameras):
                add(path, 'old_clip', subject)
    return list(files.values()), trials


def freeze(data, output, subjects, cameras, workers=2, copy_all=False):
    data, output = Path(data).resolve(), Path(output).resolve()
    if subjects == ['all']:
        subjects = sorted(path.parent.name for path in (data / 'Extracted_features/all_subjects').glob('Sub*/features.csv'))
    subjects = sorted({f'Sub{int(str(value).removeprefix("Sub")):03d}' for value in subjects})
    if not subjects:
        raise ValueError('The snapshot must contain at least one participant.')
    files, trials = inventory(data, subjects, cameras)
    output.mkdir(parents=True, exist_ok=False)
    (output / 'inputs').mkdir()
    print(f'Freezing {len(files)} inputs, {sum(Path(row["path"]).stat().st_size for row in files) / 1e9:.2f} GB', flush=True)

    def capture(row):
        source = Path(row['path'])
        before = source.stat()
        digest = sha256(source)
        after = source.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise ValueError(f'Input changed while freezing: {source}')
        row = row | dict(size=before.st_size, mtime_ns=before.st_mtime_ns, sha256=digest)
        if copy_all or source.suffix.lower() in ('.csv', '.xml', '.json', '.txt'):
            relative = Path('data') / source.relative_to(data) if source.is_relative_to(data) else Path('project') / source.relative_to(PROJECT)
            destination = output / 'inputs' / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, destination)
            if sha256(destination) != digest:
                raise ValueError(f'Input changed while copying: {source}')
            row['copy'] = str(destination.relative_to(output))
        return row

    with ThreadPoolExecutor(max_workers=workers) as pool:
        captured = []
        for row in pool.map(capture, files):
            captured.append(row)
            if len(captured) % 50 == 0:
                print(f'Frozen {len(captured)}/{len(files)} inputs', flush=True)
    manifest = dict(schema_version=1, created_utc=datetime.now(timezone.utc).isoformat(), data_root=str(data), subjects=subjects, cameras=cameras, storage='Copies of metadata; large inputs are content-locked external references unless --copy-all was selected. Every consumer verifies SHA-256 before use.', files=captured, trials=trials, code_sha256=code_manifest())
    write_json(output / 'snapshot.json', manifest)
    write_cohort(Snapshot(output))
    return manifest


def write_cohort(snapshot):
    labels = read_csv(snapshot.get(snapshot.files('labels')[0]['path']))
    groups = {}
    for row in labels:
        value = number(row.get('subject.num'))
        if value is not None:
            subject = f'Sub{int(value):03d}'
            if subject in groups:
                raise ValueError(f'Duplicate clinical participant: {subject}')
            groups[subject] = row
    cohort = []
    for subject in snapshot.manifest['subjects']:
        row = groups.get(subject, {})
        tasks = {trial['task'] for trial in snapshot.manifest['trials'] if trial['subject'] == subject}
        entries = snapshot.files('existing_features', subject)
        features = read_csv(snapshot.get(entries[0]['path'])) if entries else []
        available = {item['task'] for item in features if item['modality'] == 'imu' and number(item['value']) is not None}
        cohort.append(dict(subject=subject, previous_falls=row.get('num.falls', ''), future_falls=row.get('1-year f/u', ''), group=fall_group(row.get('num.falls'), row.get('1-year f/u')), has_walk_recording='walk' in tasks, has_turn_recording='turn_360' in tasks, existing_walking_and_turning_features={'walk', 'turn_360'} <= available))
    write_csv(snapshot.folder / 'cohort.csv', cohort)


def main():
    from .preprocessed import freeze_pairs
    parser = argparse.ArgumentParser(description='Freeze existing trimmed videos and aligned IMUs under preprocessed.')
    parser.add_argument('--data-root', type=Path, default=DATA / 'preprocessed')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--subjects', nargs='+', default=['all'])
    parser.add_argument('--cameras', nargs='+', default=['reference'])
    parser.add_argument('--alignment-run', default='latest')
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--copy-all', action='store_true')
    parser.add_argument('--verify', action='store_true', help='Verify an existing snapshot instead of creating one')
    args = parser.parse_args()
    if args.verify:
        snapshot = Snapshot(args.output)
        for path in snapshot.entries:
            snapshot.get(path)
        print(f'Verified {len(snapshot.entries)} frozen inputs')
    else:
        freeze_pairs(args.data_root, args.output, args.subjects, args.cameras, args.workers, args.copy_all, args.alignment_run)


if __name__ == '__main__':
    main()
