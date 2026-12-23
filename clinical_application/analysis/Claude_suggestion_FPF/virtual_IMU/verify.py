"""Cross-check participant coverage, late fusion, validation counts, video controls and final outputs."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from classification_predictio_task.algorithms.Claude_suggestion_FPF import evaluate as ev
from classification_predictio_task.algorithms.Claude_suggestion_FPF.virtual_IMU import inputs
from classification_predictio_task.algorithms.Claude_suggestion_FPF.virtual_IMU.paths import LOCAL, MAIN, METHOD, OUTPUT


def verify_fusion(table, keys, score):
    subset = table[table.analysis.ne('imu_all')]
    wide = subset.pivot(index=['label', 'analysis', 'task', *keys], columns=['modality', 'arm'], values=score)
    assert wide.ge(0).all().all() and wide.le(1).all().all()
    for arm in ev.ARMS:
        np.testing.assert_allclose(wide['combined', arm], (wide['imu', arm] + wide['video', arm]) / 2, atol=1e-12, rtol=0)
    for source in ['imu', 'video', 'combined']:
        np.testing.assert_allclose(wide[source, 'embedding+features'], (wide[source, 'embedding'] + wide[source, 'features']) / 2, atol=1e-12, rtol=0)


def check_tables(directory):
    results = pd.read_csv(directory / 'summary.csv').set_index(ev.KEYS).sort_index()
    predictions = pd.read_csv(directory / 'predictions.csv', float_precision='round_trip')
    pairs = pd.read_csv(directory / 'pairs.csv', float_precision='round_trip')
    null = pd.read_csv(directory / 'permutation.csv')
    assert results.index.is_unique and results.auc.between(0, 1).all()
    assert not predictions.duplicated(ev.KEYS + ['subject']).any()
    assert not pairs.duplicated(ev.KEYS + ['case', 'control']).any()
    assert results.n.equals(predictions.groupby(ev.KEYS).size())
    assert results.pairs.equals(pairs.groupby(ev.KEYS).size())
    assert (results.pairs == results.cases * (results.n - results.cases)).all()
    np.testing.assert_allclose(ev.pair_auc(pairs), results.auc)
    truth = predictions.groupby(ev.KEYS).truth
    np.testing.assert_allclose(predictions.threshold, (truth.transform('sum') - predictions.truth) / (truth.transform('size') - 1))
    flagged = predictions.probability.ge(predictions.threshold)
    detected = predictions[flagged].groupby(ev.KEYS).truth.agg(['sum', 'size']).reindex(results.index, fill_value=0)
    np.testing.assert_allclose(results.precision, detected['sum'] / detected['size'])
    np.testing.assert_allclose(results.recall, detected['sum'] / results.cases)
    perms = null.pivot(index=ev.KEYS, columns='permutation', values='auc').loc[results.index]
    assert list(perms) == list(range(500)) and np.isfinite(perms).all().all()
    p = (1 + perms.ge(results.auc - 1e-12, axis=0).sum(1)) / 501
    np.testing.assert_allclose(p, results.permutation_p)
    if 'permutation_p_best_of_36' in results:
        adjusted = results.permutation_p_best_of_36.dropna()
        for label in ev.LABELS:
            family = perms.loc[(label, 'paired', slice(None), slice(None), ev.MAIN_ARMS), :]
            assert len(family) == 36
            maxima = family.max().to_numpy()
            observed = results.loc[family.index, 'auc'].to_numpy()
            exceed = (maxima[None, :] >= observed[:, None] - 1e-12).sum(axis=1)
            np.testing.assert_allclose(adjusted.loc[family.index], (1 + exceed) / 501)
    verify_fusion(predictions, ['subject'], 'probability')
    for score in ['p_case', 'p_control']:
        verify_fusion(pairs, ['case', 'control'], score)
    return dict(results=len(results), pairs=len(pairs), predictions=len(predictions), shuffled_aucs=len(null))


def main():
    inputs.load()
    manifest = json.loads((LOCAL / 'manifest.json').read_text())
    protocol = json.loads((MAIN / 'protocol.json').read_text())
    completion = json.loads((MAIN / 'completion.json').read_text())
    assert protocol['virtual_inputs'] == manifest and protocol['signature'] == completion['signature']
    assert manifest.get('reconstruction', METHOD) == METHOD
    for name, digest in completion['reports'].items():
        assert ev.sha256(MAIN / name) == digest
    records = pd.read_csv(LOCAL / 'recordings.csv')
    features = pd.read_csv(LOCAL / 'clip_features.csv')
    embeddings = pd.read_csv(LOCAL / 'embeddings_imu_all15.csv')
    root = Path(manifest['root'])
    assert set(map(Path, records.path)) == set(root.rglob('*.h5'))
    assert features.modality.eq('virtual_imu').all() and set(features.clip_id) == set(records.clip_id)
    assert set(records.sensors) == {15} and sum(map(len, manifest['groups'])) == len(set(sum(manifest['groups'], []))) == 15
    expected = records.groupby(['subject', 'task']).windows.sum()
    pd.testing.assert_series_equal(embeddings.set_index(['subject', 'task']).windows.sort_index(), expected)
    for name, digest in manifest['input_sha256'].items():
        assert ev.sha256(Path(manifest['root']).parent / name) == digest
    assert all(ev.sha256(row.path) == row.sha256 for row in records.itertuples())
    main_rows = check_tables(MAIN)
    extra_rows = check_tables(OUTPUT / 'cohort_checks')
    smoke = pd.read_csv(OUTPUT / 'smoke/smoke_classification.csv')
    counts = pd.read_csv(OUTPUT / 'smoke/smoke_feature_count.csv')
    assert len(smoke) == 6 * 9 * (300 + 1 + 4 * 40)
    assert len(counts) == 6 * 3 * 2 * 6 * (120 + 5 * 40)
    assert smoke.auc.between(0, 1).all() and counts.auc.between(0, 1).all()
    controls = {}
    for step, current in [('classification', smoke), ('feature_count', counts)]:
        original = pd.read_csv(inputs.BASELINE.parent / 'smoke' / f'smoke_{step}.csv')
        keys = ['task', 'arm', 'kind', 'repeat']
        if step == 'feature_count':
            keys += ['count', 'planted_in']
        matched = []
        for table in [original, current]:
            shared = table.kind.eq('random')
            if step == 'feature_count':
                shared |= table.planted_in.eq('video')
            matched.append(table[table.modality.eq('video') & shared].set_index(keys).auc.sort_index())
        pd.testing.assert_series_equal(*matched)
        controls[step] = len(matched[0])
    random = smoke[smoke.kind.eq('random')].groupby(['task', 'modality', 'arm']).auc.mean()
    assert len(random) == 54
    names = ['pipeline', 'smoke'] + [label + '_' + figure for label in ev.LABELS for figure in ['performance', 'models_by_test', 'auc_by_test', 'best_result']]
    figures = {}
    for name in names:
        path = OUTPUT / 'figures' / (name + '.png')
        with Image.open(path) as image:
            assert image.format == 'PNG'
            image.verify()
        figures[path.name] = ev.sha256(path)
    audit = dict(subjects=records.subject.nunique(), clips=len(records), sites=15, subject_tests=len(expected), windows=int(expected.sum()), feature_rows=len(features), short_windows=int(records.fallback.sum()))
    audit.update(reconstruction=METHOD, input_root=str(root), signature=protocol['signature'])
    audit.update(video_smoke_matches=controls, main=main_rows, cohort_checks=extra_rows, video_matches_original=completion['video_matches_original'], random_auc_range=[random.min(), random.max()], figures=figures)
    files = [*Path(__file__).parent.glob('*.py'), *OUTPUT.glob('smoke/*.csv'), *OUTPUT.glob('cohort_checks/*.csv')]
    audit['sha256'] = {p.name: ev.sha256(p) for p in files}
    (OUTPUT / 'verification.json').write_text(json.dumps(audit, indent=2) + '\n')
    print({k: v for k, v in audit.items() if k not in ['sha256', 'figures']})


if __name__ == '__main__':
    main()
