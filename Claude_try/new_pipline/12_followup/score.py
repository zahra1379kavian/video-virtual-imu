"""Main-feature agreement of the follow-up sets with the scoring of 11_evaluation/clinical.py (unchanged).

Same clips for every method in a panel, participant medians, Spearman and ICC(A,1) per key, equal key means per
entry, 2,000 joint participant resamples. A set that changes only some clips (the quiet-stance sets) takes the
features of its base set for the other clips, which are identical by construction.

Usage: score.py PANEL METHOD[,METHOD...] [COHORT]
Output: PANEL_entries.csv, PANEL_groups.csv, PANEL_contrasts.csv (aggregates only)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import clinical
import features

HERE = Path(__file__).resolve().parent
K = features.KEYS
MINE = HERE / 'private/features'
BASE = {'body_quiet': 'cal', 'stage_quiet': 'recorder_stage', 'stage_quiet_dn': 'recorder_stage',
        'stage_quiet_2hz': 'recorder_stage', 'stage_quiet_fuse': 'recorder_stage', 'stage_quiet_fuse_dn': 'recorder_stage',
        'uniform_quiet_dn': 'recorder_uniform', 'body_quiet_dn': 'cal', 'htd_quiet_dn': 'htdref',
        'htd_uniform_quiet_dn': 'htd_uniform'}


def raw(method):
    path = MINE / f'{method}.csv.gz'
    if path.exists():
        x = pd.read_csv(path, keep_default_na=False, dtype={k: str for k in K})
        x = x[x.feature.isin({f for _, f in clinical.ENTRIES})].copy()
        x['value'] = pd.to_numeric(x.value, errors='coerce').replace([np.inf, -np.inf], np.nan)
        return x[['clip_id', 'subject', *K, 'value']]
    return clinical.input_table(method)[['clip_id', 'subject', *K, 'value']]


def table(method):
    x = raw(method)
    if method in BASE:
        base = raw(BASE[method])
        x = pd.concat([base[~base.clip_id.isin(set(x.clip_id))], x], ignore_index=True)
    return x.assign(method=method)


def pair(methods):
    fam = pd.read_csv(features.FAMILIES, keep_default_na=False, dtype={k: str for k in K})
    keys = fam.loc[fam.figure3_status.eq('included'), K].drop_duplicates()
    merged = pd.concat([table(n) for n in ['worn', *methods]], ignore_index=True).merge(keys, on=K, validate='many_to_one')
    assert not merged.duplicated(['clip_id', 'subject', *K, 'method']).any()
    t = merged.pivot_table(index=['clip_id', 'subject', *K], columns='method', values='value', aggfunc='mean').dropna(subset=['worn', *methods])
    p = t.groupby(level=['subject', *K]).median()
    p['clips'] = t.groupby(level=['subject', *K]).size()
    return p.reset_index().merge(clinical.clinical(), on='subject', how='left', validate='many_to_one')


def groups(avg, methods):
    sets = {'all': lambda g: True, 'standing': lambda g: g.startswith('sway'), 'moving': lambda g: not g.startswith('sway')}
    rows, cons = [], []
    for name, pick in sets.items():
        arrays = [a for (g, _), a in avg.items() if pick(g)]
        if not arrays:
            continue
        mean = np.mean(arrays, axis=0)                                  # (B + 1, methods, 6)
        for j, m in enumerate(methods):
            item = dict(group=name, method=m, entries=len(arrays), at_least_075=int(sum(a[0, j, 0] >= .75 for a in arrays)))
            for z, label in enumerate(['rho', 'icc', 'ratio', 'bias', 'cfs', 'worn_cfs']):
                item[label] = mean[0, j, z]
            for z, label in [(0, 'rho'), (1, 'icc')]:
                v = mean[1:, j, z]
                if np.isfinite(v).mean() > .95:
                    item[label + '_lo'], item[label + '_hi'] = np.nanquantile(v, [.025, .975])
            rows.append(item)
        for j, a in enumerate(methods):
            for i, b in enumerate(methods):
                if i == j:
                    continue
                for z, label in [(0, 'rho'), (1, 'icc')]:
                    d = mean[:, j, z] - mean[:, i, z]
                    lo, hi = np.nanquantile(d[1:], [.025, .975]) if np.isfinite(d).mean() > .95 else (np.nan, np.nan)
                    cons.append(dict(group=name, measure=label, candidate=a, comparator=b, entries=len(arrays), delta=d[0], lo=lo, hi=hi))
    return pd.DataFrame(rows), pd.DataFrame(cons)


def by_entry(avg, methods):
    """Paired difference of every pair of methods for every entry (rank agreement and ICC), with intervals."""
    rows = []
    for (group, feature), a in avg.items():
        for j, cand in enumerate(methods):
            for i, comp in enumerate(methods):
                if i == j:
                    continue
                for z, label in [(0, 'rho'), (1, 'icc')]:
                    d = a[:, j, z] - a[:, i, z]
                    lo, hi = np.nanquantile(d[1:], [.025, .975]) if np.isfinite(d[1:]).mean() > .95 else (np.nan, np.nan)
                    rows.append(dict(group=group, feature=feature, measure=label, candidate=cand, comparator=comp,
                                     value=a[0, j, z], reference=a[0, i, z], delta=d[0], lo=lo, hi=hi))
    return pd.DataFrame(rows)


if __name__ == '__main__':
    panel, methods = sys.argv[1], sys.argv[2].split(',')
    cohort = sys.argv[3] if len(sys.argv) > 3 else 'evaluation'
    data = pair(methods)
    entries, avg = clinical.run(data, cohort, methods, HERE / f'{panel}_entries.csv', dev=cohort == 'development')
    g, c = groups(avg, methods)
    g.to_csv(HERE / f'{panel}_groups.csv', index=False)
    c.to_csv(HERE / f'{panel}_contrasts.csv', index=False)
    by_entry(avg, methods).to_csv(HERE / f'{panel}_entry_contrasts.csv', index=False)
    pd.set_option('display.width', 250, 'display.max_rows', 500, 'display.max_columns', 30)
    print(g.round(3).to_string(index=False))
    people = data[data.subject.isin(set(clinical.vimu.catalog(cohort).subject))].subject.nunique()
    print('people with any paired key:', people)
