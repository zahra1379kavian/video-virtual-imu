"""Assemble the primary run, check video against the original, and report the two cohort sensitivities."""

import json

import numpy as np
import pandas as pd

from classification_predictio_task.algorithms.Claude_suggestion_FPF import evaluate as ev
from classification_predictio_task.algorithms.Claude_suggestion_FPF.virtual_IMU.inputs import BASELINE, load
from classification_predictio_task.algorithms.Claude_suggestion_FPF.virtual_IMU.paths import LOCAL, MAIN, OUTPUT


def collect(folder, groups, name):
    rows = []
    for group in groups:
        path = folder / group['folder']
        file = path / f'{name}.csv'
        assert ev.sha256(file) == json.loads((path / 'complete.json').read_text())[file.name]
        frame = pd.read_csv(file, float_precision='round_trip')
        rows.append(frame.assign(analysis=group['analysis']))
    all_rows = pd.concat(rows, ignore_index=True)
    paired = all_rows[all_rows.analysis.eq('paired')]
    checks = all_rows[all_rows.analysis.ne('paired')]
    extra = set(checks.loc[checks.analysis.eq('all_available'), 'task'])
    full = all_rows[all_rows.analysis.eq('all_available') | (all_rows.analysis.eq('paired') & ~all_rows.task.isin(extra))]
    imu = full[full.modality.eq('imu')].assign(analysis='imu_all')
    return pd.concat([imu, paired], ignore_index=True), checks.reset_index(drop=True)


def report(tables, output, primary):
    pairs, persons, summary = ev.summarise(tables['pairs'], tables['predictions'])
    summary = summary.merge(tables['sensitivity'], on=ev.KEYS, validate='one_to_one')
    null = tables['permutation']
    assert not null.duplicated(ev.KEYS + ['permutation']).any()
    assert null.groupby(ev.KEYS).size().eq(500).all()
    nulls = null.pivot(index=ev.KEYS, columns='permutation', values='auc')
    values = nulls.loc[summary.set_index(ev.KEYS).index].to_numpy()
    summary['shuffled_labels_auc'] = values.mean(1)
    summary['permutation_p'] = (1 + (values >= summary.auc.to_numpy()[:, None] - 1e-12).sum(1)) / (1 + values.shape[1])
    if primary:
        family = null[null.arm.isin(ev.MAIN_ARMS) & null.analysis.eq('paired')]
        assert family.groupby(['label', 'permutation']).size().eq(36).all()
        maxima = family.groupby(['label', 'permutation']).auc.max().unstack()
        corrected = (1 + (maxima.loc[summary.label].to_numpy() >= summary.auc.to_numpy()[:, None] - 1e-12).sum(1)) / 501
        summary['permutation_p_best_of_36'] = np.where(summary.arm.isin(ev.MAIN_ARMS) & summary.analysis.eq('paired'), corrected, np.nan)
    columns = ['feature', 'channel', 'side', 'axis', 'unit']
    catalogs = [c[columns] for _, c in ev.STATE['features'].values()]
    picked = tables['chosen'].join(pd.concat(catalogs, verify_integrity=True), on='feature_id', validate='many_to_one')
    assert picked.feature.notna().all()
    picked['share'] = picked.picked / picked.training_sets
    picked = picked.sort_values(['label', 'analysis', 'task', 'modality', 'picked'], ascending=[True] * 4 + [False])
    results = dict(pairs=pairs, predictions=persons, selected_features=picked, permutation=null, summary=summary)
    output.mkdir(parents=True, exist_ok=True)
    verified = check_video(results) if primary else {}
    for name, table in results.items():
        table.to_csv(output / f'{name}.csv', index=False)
    return results, verified


def check_video(results):
    comparisons = {}
    for name, keys in [('pairs', ['case', 'control']), ('predictions', ['subject']), ('permutation', ['permutation']), ('summary', []), ('selected_features', ['feature_id'])]:
        cols = ev.KEYS + keys if name != 'selected_features' else ev.KEYS[:-1] + keys
        base = pd.read_csv(BASELINE / f'{name}.csv')
        old = base[base.modality.eq('video')].set_index(cols).sort_index()
        current = results[name]
        new = current[current.modality.eq('video')].set_index(cols).sort_index()
        ci = ['auc_ci_low', 'auc_ci_high']
        # The family correction depends on the new IMU and combined predictions.
        fields = [c for c in old.columns if c not in ci and not c.startswith('permutation_p_best_of_')]
        pd.testing.assert_frame_equal(old[fields], new[fields], check_dtype=False, rtol=1e-12, atol=1e-12)
        if name == 'summary':
            # Changed IMU-only sample sizes shift the shared bootstrap RNG stream.
            # Reuse the original video intervals only after verifying every held-out probability.
            mask = current.modality.eq('video')
            current.loc[mask, ci] = old.loc[current[mask].set_index(cols).index, ci].to_numpy()
        comparisons[name] = len(old)
    return comparisons


def main():
    load()
    protocol = json.loads((MAIN / 'protocol.json').read_text())
    if protocol['virtual_inputs'] != json.loads((LOCAL / 'manifest.json').read_text()):
        raise ValueError('The fitted models and current virtual IMU inputs belong to different runs.')
    folder = LOCAL / 'runs' / protocol['signature']
    groups = json.loads((folder / 'groups.json').read_text())
    inputs = {name: collect(folder, groups, name) for name in ['pairs', 'predictions', 'chosen', 'sensitivity', 'permutation']}
    results, verified = report({k: v[0] for k, v in inputs.items()}, MAIN, True)
    checks, _ = report({k: v[1] for k, v in inputs.items()}, OUTPUT / 'cohort_checks', False)
    assert len(results['summary']) == 144 and len(checks['summary']) == 36
    reports = {p.name: ev.sha256(p) for p in MAIN.glob('*.csv')}
    completion = dict(status='complete', signature=protocol['signature'], rows=len(results['summary']), permutations=500, video_matches_original=verified, reports=reports)
    (MAIN / 'completion.json').write_text(json.dumps(completion, indent=2) + '\n')
    print(json.dumps(completion, indent=2))


if __name__ == '__main__':
    main()
