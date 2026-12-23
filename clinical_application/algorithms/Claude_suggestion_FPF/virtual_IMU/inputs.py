"""Virtual measurements and the original, unchanged video inputs. No worn-IMU columns are loaded."""

import json

import numpy as np
import pandas as pd

from .. import evaluate as ev
from ..paths import DATA_ROOT, LOCAL as VIDEO, RESULTS
from .paths import LOCAL, METHOD, ROOT, SOURCE


BASELINE = RESULTS / 'main_run'
COLUMNS = [f'e{i:03d}' for i in range(512)]


def check_source(manifest):
    # The first routed run predates the reconstruction field. Only its original root is unambiguous.
    if 'reconstruction' not in manifest and SOURCE == 'paper_alltracker' and manifest['root'] == str(ROOT):
        return
    if manifest.get('reconstruction') != METHOD:
        raise ValueError(f'Expected {METHOD}, found a different virtual IMU cache at {manifest["root"]}')


def load(labels=True):
    manifest = json.loads((LOCAL / 'manifest.json').read_text())
    check_source(manifest)
    original = json.loads((BASELINE / 'protocol.json').read_text())
    for root, files in [(LOCAL, manifest['files']), (DATA_ROOT, original['inputs']), (VIDEO, {'embeddings_video.csv': original['embeddings']['embeddings_video.csv']})]:
        for name, expected in files.items():
            if ev.sha256(root / name) != expected:
                raise ValueError(f'{root / name} differs from the recorded input')
    state = dict(embedding={}, embedding_subjects={}, features={}, labels=None)
    if labels:
        state['labels'] = pd.read_csv(DATA_ROOT / 'labels.csv').set_index('subject')
    for source, file, root, modality in [('imu', LOCAL / 'embeddings_imu_all15.csv', LOCAL, 'virtual_imu'), ('video', VIDEO / 'embeddings_video.csv', DATA_ROOT, 'video_pose')]:
        table = pd.read_csv(file)
        assert table.source.eq('virtual_imu' if source == 'imu' else 'video').all()
        assert not table.duplicated(['subject', 'task']).any() and np.isfinite(table[COLUMNS]).all().all()
        if source == 'imu':
            state['short'] = set(table.loc[table.fallback, ['task', 'subject']].itertuples(index=False, name=None))
        catalog = pd.read_csv(root / 'feature_catalog.csv').set_index('feature_id')
        catalog = catalog[catalog.modality.eq(modality)]
        frame = pd.read_csv(root / 'subject_features.csv', usecols=['subject', *catalog.index]).set_index('subject')
        frame = frame.replace([np.inf, -np.inf], np.nan)
        for task in ev.TASKS:
            candidates = catalog.loc[frame.columns].loc[lambda f: f.movement_group.eq(task)]
            vectors = table.loc[table.task.eq(task)].sort_values('subject')
            state['embedding_subjects'][source, task] = vectors.subject.tolist()
            state['embedding'][source, task] = vectors[COLUMNS].to_numpy()
            state['features'][source, task] = frame[candidates.index], candidates
    # Reproduce the original video-only comparison cohort without reading labels or predictions.
    original_people = pd.read_csv(BASELINE / 'predictions.csv', usecols=['analysis', 'task', 'modality', 'subject'])
    paired = original_people.loc[original_people.analysis.eq('paired') & original_people.modality.eq('video')]
    state['paired'] = {task: sorted(group.subject.unique()) for task, group in paired.groupby('task')}
    for task in ev.TASKS:
        participants = state['embedding_subjects']['imu', task]
        assert participants == state['embedding_subjects']['video', task]
        assert set(state['paired'][task]) <= set(participants)
    ev.STATE.clear()
    ev.STATE.update(state)
    return state


def cohorts(state, task):
    everyone = state['embedding_subjects']['imu', task]
    paired = state['paired'][task]
    groups = {'paired': paired}
    if everyone != paired:
        groups['all_available'] = everyone
    strict = [s for s in everyone if (task, s) not in state['short']]
    if strict != everyone:
        groups['strict_3s'] = strict
    return groups
