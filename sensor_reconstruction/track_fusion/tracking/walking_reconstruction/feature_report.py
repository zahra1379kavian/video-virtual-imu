"""Compare baseline and candidate features on identical clips and participants."""

import numpy as np
import pandas as pd

from shared.evaluation import FEATURE_KEYS, agreement, icc
from walking_reconstruction.experiment import OUT


def paired_results(features):
    fields = ['cohort', *FEATURE_KEYS]
    table = features.fillna({k: '' for k in FEATURE_KEYS})
    clips = table.pivot_table(index=[*fields, 'subject', 'clip_id'], columns='method', values='value')
    results = []
    for (key, block) in clips.groupby(level=fields, sort=True):
        for method in ['candidate', 'impact_ablation']:
            matched = block[['real', 'baseline', method]].dropna()
            people = matched.groupby(level='subject').mean()
            if len(people) < 3:
                continue
            a, b, c = people.to_numpy().T
            old, new = agreement(a, b), agreement(a, c)
            others = (a.sum() - a) / (len(a) - 1)
            row = dict(zip(fields, key)) | dict(method=method, clips=len(matched), participants=len(a), baseline_icc=old['icc'], candidate_icc=new['icc'], baseline_mae=old['mae'], candidate_mae=new['mae'], other_person_mae=np.mean(abs(a - others)), baseline_rho=old['rho'], candidate_rho=new['rho'])
            row.update(delta_icc=new['icc'] - old['icc'], delta_mae=new['mae'] - old['mae'])
            results.append(row)
    return pd.DataFrame(results)


def bootstrap_primary(features):
    keys = ['gait_acceleration_rms', 'harmonic_ratio']
    data = features.query("cohort == 'evaluation' and feature in @keys and method in ['real','baseline','candidate']")
    data = data.pivot(index=['feature','axis','subject','clip_id'], columns='method', values='value').dropna()
    rng = np.random.default_rng(32026)
    rows = []
    for (feature, axis), clips in data.groupby(level=['feature','axis']):
        people = clips.groupby(level='subject').mean()
        a, b, c = people[['real','baseline','candidate']].to_numpy().T
        if len(a) < 3:
            continue
        differences = []
        for indices in rng.integers(len(a), size=(2000,len(a))):
            aa, bb, cc = a[indices], b[indices], c[indices]
            differences.append([icc(aa, cc) - icc(aa, bb), np.mean(np.abs(aa - cc) - np.abs(aa - bb))])
        lo, hi = np.nanpercentile(differences,[2.5,97.5],axis=0)
        rows.append(dict(feature=feature, axis=axis, participants=len(a), delta_icc_low=lo[0], delta_icc_high=hi[0], delta_mae_low=lo[1], delta_mae_high=hi[1]))
    return pd.DataFrame(rows)


if __name__ == '__main__':
    data = pd.read_csv(OUT / 'walking_features.csv', dtype={'sensors':str})
    paired_results(data).to_csv(OUT / 'paired_features.csv', index=False)
    bootstrap_primary(data).to_csv(OUT / 'primary_intervals.csv', index=False)
