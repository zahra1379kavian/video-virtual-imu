"""Run the original FPF models, paired video controls, cohort checks and 500 label shuffles."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import os
import platform
import time

for key in ['OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS']:
    os.environ[key] = '1'

import numpy as np
import pandas as pd

from .. import evaluate as ev
from . import inputs, resample
from .paths import LOCAL, MAIN, PACKAGE


DRAWS = 500
MODALITIES = ['imu', 'video', 'combined']


def observed(label, task, cohort, truth):
    selected = []
    pairs, persons = ev.evaluate_task(label, 'paired', task, truth, cohort, ev.ARMS, chosen=selected)
    results = [pd.DataFrame(rows) for rows in [pairs, persons, selected]]
    for strength in ev.SENSITIVITY:
        test, _ = ev.evaluate_task(label, 'paired', task, truth, cohort, ev.ARMS, strength, people=False)
        results.append(ev.pair_auc(pd.DataFrame(test)).reset_index(name=f'auc_C_{strength:g}'))
    return results


def run_group(pool, folder, label, task, cohort, draws, workers):
    path = folder / f'{label}_{task}_{len(cohort)}'
    complete = path / 'complete.json'
    if complete.exists():
        if all(ev.sha256(path / name) == digest for name, digest in json.loads(complete.read_text()).items()):
            return path
    path.mkdir(parents=True, exist_ok=True)
    actual = pool.submit(observed, label, task, cohort, draws[0])
    parts = [pool.submit(resample.evaluate_pairs, task, cohort, draws, np.ones(len(draws)), [ev.FEATURE_COUNT], i, workers) for i in range(workers)]
    sums = np.zeros((len(draws), 3, 3))
    counts = np.zeros(len(draws), dtype=int)
    for part in as_completed(parts):
        wins, total = part.result()
        sums += wins[..., 0]
        counts += total
    cases = draws.sum(1)
    np.testing.assert_array_equal(counts, cases * (len(cohort) - cases))
    scores = sums / counts[:, None, None]
    rows = []
    for m, source in enumerate(MODALITIES):
        for j, arm in enumerate(ev.ARMS):
            rows.append(pd.DataFrame(dict(label=label, analysis='paired', task=task, modality=source, arm=arm, auc=scores[:, m, j], permutation=np.arange(-1, DRAWS))))
    shuffled = pd.concat(rows)
    pairs, persons, chosen, low, high = actual.result()
    compare = ev.pair_auc(pairs).sort_index()
    np.testing.assert_allclose(shuffled[shuffled.permutation.eq(-1)].set_index(ev.KEYS).auc.sort_index(), compare, atol=1e-12)
    tables = dict(pairs=pairs, predictions=persons, chosen=chosen, sensitivity=low.merge(high, on=ev.KEYS), permutation=shuffled[shuffled.permutation.ge(0)])
    for name, frame in tables.items():
        frame.to_csv(path / f'{name}.csv', index=False)
    complete.write_text(json.dumps({p.name: ev.sha256(p) for p in path.glob('*.csv')}))
    return path


def code_hashes():
    files = [PACKAGE / name for name in ['evaluate.py', 'inputs.py', 'resample.py', 'paths.py']]
    files.append(PACKAGE.parent / 'evaluate.py')
    return {str(p.relative_to(PACKAGE.parent)): ev.sha256(p) for p in files}


def run(workers):
    state = inputs.load()
    manifest = json.loads((LOCAL / 'manifest.json').read_text())
    baseline = json.loads((inputs.BASELINE / 'protocol.json').read_text())
    code = code_hashes()
    protocol = dict(labels=ev.LABELS, tasks=ev.TASKS, arms=ev.ARMS, main_arms=ev.MAIN_ARMS, ridge_C=ev.STRENGTH, sensitivity_C=ev.SENSITIVITY, feature_count=ev.FEATURE_COUNT, permutations=DRAWS, bootstrap_draws=2000)
    protocol.update(virtual_inputs=manifest, video_sha256=baseline['embeddings']['embeddings_video.csv'], original_inputs=baseline['inputs'], video_cohort=state['paired'], code=code, python=platform.python_version())
    signature = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
    MAIN.mkdir(exist_ok=True, parents=True)
    directory = LOCAL / 'runs' / signature
    directory.mkdir(exist_ok=True, parents=True)
    (MAIN / 'protocol.json').write_text(json.dumps(protocol | dict(signature=signature), indent=2) + '\n')
    groups = {}
    started = time.monotonic()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for index, label in enumerate(ev.LABELS):
            truth = ev.legacy.make_label(state['labels'], label).dropna().astype(int)
            values = np.stack([truth.to_numpy()] + [np.random.default_rng([i, index]).permutation(truth.to_numpy()) for i in range(DRAWS)])
            for task in ev.TASKS:
                for analysis, people in inputs.cohorts(state, task).items():
                    cohort = [s for s in people if s in truth.index]
                    draws = values[:, truth.index.get_indexer(cohort)]
                    assert draws[0].sum() >= ev.MINIMUM_CASES and draws.sum(1).min() >= 2
                    path = run_group(pool, directory, label, task, cohort, draws, workers)
                    groups[label, task, analysis] = path
                    print(label, task, analysis, len(cohort), 'finished', round(time.monotonic() - started), 's', flush=True)
    index_file = directory / 'groups.json'
    index_file.write_text(json.dumps([dict(label=k[0], task=k[1], analysis=k[2], folder=v.name) for k, v in groups.items()], indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=20)
    run(parser.parse_args().workers)
