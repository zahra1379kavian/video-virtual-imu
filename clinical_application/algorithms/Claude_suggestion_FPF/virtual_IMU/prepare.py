"""Build frozen UniMTS inputs and movement features from the same verified virtual clips."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import numpy as np
import pandas as pd
import torch

from reconstruct_sensors_by_camera.compare_pilot import extract_features, load_trial
from ...tabpfn_3_5 import dataset
from .. import signals
from ..embed import COLUMNS
from ..encoder import embed, load_encoder, sha256
from ..paths import CHECKPOINT_SHA256, DATA_ROOT
from .paths import LOCAL, METHOD, PACKAGE, ROOT


# Shanks share the ankle node with feet, hands share the wrist node with wrists.
# Place each pair of colliding sites in different passes of the frozen graph.
GROUPS = [['Lumbar', 'Left Foot', 'Right Foot', 'Left Wrist', 'Right Wrist'], ['Sternum', 'Left Upper Arm', 'Right Upper Arm', 'Left Hand', 'Right Hand'], ['Forehead', 'Left Upper Leg', 'Right Upper Leg', 'Left Lower Leg', 'Right Lower Leg']]
JOINTS = signals.SITE_TO_JOINT.copy()
for side in ['Left', 'Right']:
    JOINTS[side + ' Lower Leg'] = JOINTS[side + ' Foot']
    JOINTS[side + ' Hand'] = JOINTS[side + ' Wrist']
SITES = sum(GROUPS, [])
TASK = {pair: key for key, pair in signals.TASKS.items()}


def catalog(root):
    fields = ['subject', 'task', 'condition', 'clip_id', 'cohort', 'samples', 'sensors']
    clips = pd.read_csv(root.parent / 'virtual_imu_catalog.csv', usecols=fields)
    audit = pd.read_csv(root.parent / 'verified_signal_files.csv', usecols=fields + ['sha256'])
    matched = clips.merge(audit, on=fields, validate='one_to_one')
    matched['path'] = [root / r.subject / r.task / r.condition / (r.clip_id + '.h5') for r in matched.itertuples()]
    if len(matched) != len(clips) or not matched.clip_id.is_unique or set(matched.path) != set(root.rglob('*.h5')):
        raise ValueError('The virtual exports and verified clip inventory disagree.')
    subjects = pd.read_csv(DATA_ROOT / 'labels.csv', usecols=['subject'])
    if set(subjects.subject) != set(matched.subject) or not matched.sensors.eq(15).all():
        raise ValueError('Incomplete participant or site coverage.')
    # Only rescue a sub-3-second window when the entire test has no longer clip.
    longest = matched.groupby(['subject', 'task', 'condition']).samples.transform('max')
    matched['fallback'] = (longest < 3 * signals.NATIVE_HZ) & matched.samples.eq(longest)
    return matched.sort_values(['subject', 'task', 'condition', 'clip_id'])


def windows(acceleration, hz, fallback):
    block = signals.to_model_rate(acceleration, hz)
    if fallback and len(block) < signals.MINIMUM:
        block = np.pad(block, [(0, signals.WINDOW - len(block)), (0, 0), (0, 0)], mode='wrap')
    pieces = signals.cut_windows(block)
    # One extra lumbar-only pass for the existing external walking check.
    frames = np.zeros((len(pieces), 4, signals.WINDOW, signals.JOINTS, 3), dtype=np.float32)
    for i, piece in enumerate(pieces):
        for group, sites in enumerate(GROUPS):
            for site in sites:
                frames[i, group, :, JOINTS[site]] = piece[:, SITES.index(site)]
        frames[i, 3, :, JOINTS['Lumbar']] = piece[:, SITES.index('Lumbar')]
    return frames.transpose(0, 1, 4, 2, 3)[..., None]


def extract(row):
    path = row['path']
    if sha256(path) != row['sha256']:
        raise ValueError(f'Virtual clip differs from the verified export at {path}')
    with h5py.File(path) as source:
        attrs = source.attrs
        if attrs['reconstruction'] != METHOD:
            raise ValueError(f'Expected {METHOD} at {path}. Check FPF_VIRTUAL_SOURCE.')
        if attrs['status'] != 'virtual_imu' or Path(attrs['imu_source']).resolve() != path or not json.loads(attrs['alignment_metadata'])['simulated']:
            raise ValueError(f'Expected a self-contained virtual recording at {path}')
        alignment = json.loads(attrs['alignment_metadata'])
        recorded = attrs.get('recorded_condition', attrs['condition'])
        if attrs['clip_id'] != row['clip_id'] or any(attrs[key] != row[key] for key in ['subject', 'task']):
            raise ValueError(f'Clip identity mismatch at {path}')
        if any(alignment[key] != row[key] for key in ['subject', 'task', 'condition']):
            raise ValueError(f'Clip identity mismatch at {path}')
        cutoff = json.loads(attrs['simulation_provenance']).get('cutoff_hz', np.nan)
    trial = load_trial(path)
    # Reviewed eye conditions documented in tabpfn_3_5/README.md. The export retains the raw attribute.
    if recorded != row['condition']:
        assert alignment['id'] in ['Sub014_20251217-104112_Sway', 'Sub015_20251219-114411_Sway']
        assert recorded == 'eyes_closed' and row['condition'] == 'eyes_open'
        trial.update(condition=row['condition'], condition_status='corrected')
    sensors = {s['attrs']['position']: s for s in trial['sensors'].values()}
    if set(sensors) != set(SITES) or len(trial['t']) != row['samples'] or signals.valid_blocks(trial['t'], trial['valid']) != [(0, row['samples'])]:
        raise ValueError(f'Unexpected site coverage or discontinuous virtual clip at {path}')
    for sensor in sensors.values():
        if not sensor['valid'].all() or not sensor['attrs']['frame_ok'] or sensor['attrs']['acceleration_unit'] != 'm/s^2':
            raise ValueError(f'Invalid sensor at {path}')
        sensor['acceleration_unfiltered'] = False
        sensor['attrs']['acc_cutoff_hz'] = cutoff
    acceleration = np.stack([sensors[site]['values']['Accelerometer'] for site in SITES], axis=1)
    if not np.isfinite(acceleration).all():
        raise ValueError(f'Nonfinite virtual acceleration at {path}')
    frames = windows(acceleration, trial['fs'], row['fallback'])
    with TemporaryDirectory() as tmp:
        measurements, _ = extract_features(trial, Path(tmp))
    table = pd.DataFrame(measurements).reindex(columns=dataset.COLUMNS)
    dataset.check_imu_estimators(table)
    dataset.check_sway_windows(table)
    values = dataset.movement_rows(table)
    assert values.modality.eq('imu').all()
    values['modality'] = 'virtual_imu'
    values['clip_id'] = row['clip_id']
    info = dict(row, recorded_condition=recorded, task=TASK[row['task'], row['condition']], windows=len(frames), seconds=len(acceleration) / trial['fs'], feature_rows=len(values))
    return info, frames, values


def save_features(tables, output):
    features = pd.concat(tables, ignore_index=True)
    keys = dataset.IDENTITY
    features[keys] = features[keys].fillna('').astype(str)
    features.to_csv(output / 'clip_features.csv', index=False)
    values = features.groupby(['subject'] + keys, sort=True).value.median().reset_index()
    catalog = values[keys].drop_duplicates().copy()
    catalog['feature_id'] = [hashlib.sha256(json.dumps(row).encode()).hexdigest()[:20] for row in catalog.values.tolist()]
    catalog['movement_group'] = catalog.apply(dataset.movement_group, axis=1)
    assert catalog.feature_id.is_unique
    matrix = values.merge(catalog, on=keys, validate='many_to_one').pivot(index='subject', columns='feature_id', values='value')
    matrix.to_csv(output / 'subject_features.csv')
    catalog.sort_values('feature_id').to_csv(output / 'feature_catalog.csv', index=False)
    print('Virtual movement features', catalog.groupby('movement_group').size().to_dict())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    root = args.root.resolve()
    clips = catalog(root)
    LOCAL.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = False
    receipts, tables, batches = [], [], []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = pool.map(extract, clips.to_dict('records'), chunksize=4)
        model = load_encoder(device=args.device)
        pending = []
        for i, (info, frames, values) in enumerate(jobs, 1):
            receipts.append(info)
            tables.append(values)
            pending.extend(frames)
            if len(pending) >= 32 or i == len(clips):
                data = np.concatenate(pending)
                batches.append(embed(model, data).reshape(len(pending), 4, -1))
                pending.clear()
            if i % 100 == 0:
                print(f'{i}/{len(clips)} clips', flush=True)
    records = pd.DataFrame(receipts)
    records.to_csv(LOCAL / 'recordings.csv', index=False)
    vectors = np.concatenate(batches)
    index = records.index.repeat(records.windows)
    windows_by_person = records.loc[index].groupby(['subject', 'task']).indices
    for name, array in [('all15', vectors[:, :3].mean(1)), ('lumbar', vectors[:, 3])]:
        rows = []
        for (subject, task), take in windows_by_person.items():
            clips_used = records.loc[index[take].unique()]
            info = dict(subject=subject, task=task, source='virtual_imu', recordings=len(clips_used), windows=len(take), seconds=clips_used.seconds.sum(), fallback=clips_used.fallback.any())
            rows.append(info | dict(zip(COLUMNS, array[take].mean(0).astype(float))))
        result = pd.DataFrame(rows)
        assert len(result) == records.groupby(['subject', 'task']).ngroups
        result.to_csv(LOCAL / f'embeddings_imu_{name}.csv', index=False)
    save_features(tables, LOCAL)
    files = {p.name: sha256(p) for p in LOCAL.glob('*.csv')}
    code = [Path(__file__), PACKAGE / 'paths.py', PACKAGE.parent / 'signals.py', PACKAGE.parent / 'encoder.py', PACKAGE.parent / 'third_party/unimts_model.py', Path(dataset.__file__)]
    code += [Path(extract_features.__code__.co_filename), *sorted(Path(load_trial.__code__.co_filename).parent.glob('*.py'))]
    sources = {name: sha256(root.parent / name) for name in ['virtual_imu_catalog.csv', 'verified_signal_files.csv']}
    manifest = dict(root=str(root), input_sha256=sources, files=files, code={str(p): sha256(p) for p in code}, device=args.device, torch=torch.__version__, checkpoint_sha256=CHECKPOINT_SHA256, groups=GROUPS, joints=JOINTS, model_hz=signals.MODEL_HZ, window_samples=signals.WINDOW, fall_labels_read=False)
    manifest['reconstruction'] = METHOD
    (LOCAL / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print('Participants', result.groupby('task').subject.nunique().to_dict(), 'Windows', len(vectors), 'Short rescues', result.fallback.sum())


if __name__ == '__main__':
    main()
