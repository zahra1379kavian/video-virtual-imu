"""Two checks on the walking clips of the evaluation people. Exploratory, people reused. Aggregates only.

1. Test-retest ceiling. Each person's walking clips are split at random into two halves and the median of each
   half is taken. The rank correlation across people between worn half A and worn half B is what the worn sensor
   reaches against itself on these clips. The virtual sensors are scored the same way (virtual half A against
   worn half B, and B against A), so a virtual value can be read against that ceiling. Only walking has several
   clips per person and key. Clips are the ones where the worn sensors and every method return the key.
2. Criterion. Gait speed from the worn and the virtual sensors (same clips, person medians) against the clinic
   stopwatch gait speed and the Clinical Frailty Scale.

Intervals resample participants jointly over keys, sources and splits.

Usage, from the repository root:
    source Claude_try/new_pipline/env.sh
    "$py" 12_followup/retest.py [METHOD,METHOD]        default gv,htd_quiet_dn
Output: all_retest.csv, all_clinic_speed.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

import clinical
import score
import vimu
from clinical_heatmap import CLINICAL

HERE = Path(__file__).resolve().parent
K = score.K
SPLITS, DRAWS, MIN_PEOPLE = 200, 2000, 10


def rho(a, b):
    """Spearman along axis 1 of (splits, people) arrays."""
    a, b = rankdata(a, axis=1), rankdata(b, axis=1)
    a, b = a - a.mean(1, keepdims=True), b - b.mean(1, keepdims=True)
    with np.errstate(divide='ignore', invalid='ignore'):
        return (a * b).sum(1) / np.sqrt((a * a).sum(1) * (b * b).sum(1))


def clips(methods):
    """Per clip and key, the worn and virtual values on the clips that every source returns."""
    keys = pd.read_csv(HERE / 'all_entries_keys.csv', dtype={k: str for k in K}, keep_default_na=False,
                       usecols=[*K, 'group', 'method'])
    keys = keys.loc[keys.method.eq(methods[-1]) & keys.group.eq('walking'), K].drop_duplicates()
    data = pd.concat([score.table(m).assign(method=m) for m in ['worn', *methods]], ignore_index=True)
    data = data.merge(keys, on=K, validate='many_to_one')
    wide = data.pivot_table(index=['clip_id', 'subject', *K], columns='method', values='value',
                            aggfunc='mean').dropna(subset=['worn', *methods])
    return wide[['worn', *methods]].reset_index()


def halves(table, members, sources, rng):
    """(splits, people, half, source) medians of random halves; people with fewer than two clips are NaN."""
    out = np.full((SPLITS, len(members), 2, len(sources)), np.nan)
    for i, person in enumerate(members):
        x = table.loc[table.subject.eq(person), sources].to_numpy(float)
        if len(x) < 2:
            continue
        order = np.argsort(rng.random((SPLITS, len(x))), axis=1)
        cut = len(x) // 2
        out[:, i, 0] = np.median(x[order[:, :cut]], axis=1)
        out[:, i, 1] = np.median(x[order[:, cut:]], axis=1)
    return out


def retest(x):
    """Mean over splits of: worn A against worn B, then each virtual source against the other worn half."""
    worn = [rho(x[:, :, 0, 0], x[:, :, 1, 0])]
    virtual = [(rho(x[:, :, 0, j], x[:, :, 1, 0]) + rho(x[:, :, 1, j], x[:, :, 0, 0])) / 2
               for j in range(1, x.shape[3])]
    return np.nanmean(np.stack(worn + virtual), axis=1)


def ceiling(table, members, methods):
    sources = ['worn', *methods]
    rng = np.random.default_rng(20261228)
    draws = rng.integers(len(members), size=(DRAWS, len(members)))
    entries = {}
    for key, t in table.groupby(K):
        x = halves(t, members, sources, rng)
        valid = np.isfinite(x[0, :, 0, 0])
        if valid.sum() < MIN_PEOPLE:
            continue
        boots = np.full((DRAWS + 1, len(sources)), np.nan)
        boots[0] = retest(x[:, valid])
        for b, ix in enumerate(draws, 1):
            ix = ix[valid[ix]]
            if len(ix) >= 5:
                boots[b] = retest(x[:, ix])
        entries.setdefault(key[2], []).append((int(valid.sum()), boots))
    rows, means = [], []
    for feature, parts in entries.items():
        n = [p[0] for p in parts]
        mean = np.mean([p[1] for p in parts], axis=0)                    # equal key means, (draws + 1, sources)
        means.append(mean)
        rows.extend(summary(feature, mean, sources, min(n), max(n), len(parts)))
    rows.extend(summary('mean', np.mean(means, axis=0), sources, len(means), len(means), len(means)))
    return pd.DataFrame(rows)


def summary(feature, mean, sources, n, n_max, keys):
    rows = []
    for j, source in enumerate(sources):
        item = dict(feature=feature, source=source, n=n, n_max=n_max, keys=keys, rho=mean[0, j])
        for name, v in [('rho', mean[1:, j]), ('delta', mean[1:, j] - mean[1:, 0])]:
            if np.isfinite(v).mean() > .95:
                item[name + '_lo'], item[name + '_hi'] = np.nanquantile(v, [.025, .975])
        item['delta'] = mean[0, j] - mean[0, 0]
        rows.append(item)
    return rows


def criterion(table, members, methods):
    sources = ['worn', *methods]
    people = table[table.feature.eq('gait_speed')].groupby(['subject', *K])[sources].median().reset_index()
    stopwatch = pd.read_csv(CLINICAL, usecols=['subject', 'gait_speed']).set_index('subject').gait_speed
    targets = pd.concat([pd.to_numeric(stopwatch, errors='coerce').rename('clinic_gait_speed'),
                         clinical.clinical()], axis=1)
    rng = np.random.default_rng(20261228)
    rows = []
    for target in targets:
        parts, counts = [], []
        for _, t in people.groupby(K):
            a = t.set_index('subject').reindex(members)[sources].join(targets[target]).to_numpy(float)
            a = a[np.isfinite(a).all(1)]
            if len(a) < MIN_PEOPLE:
                continue
            ix = np.r_[np.arange(len(a))[None], rng.integers(len(a), size=(DRAWS, len(a)))]
            parts.append(np.stack([rho(a[ix, j], a[ix, -1]) for j in range(len(sources))], axis=1))
            counts.append(len(a))
        mean = np.mean(parts, axis=0)
        for j, source in enumerate(sources):
            lo, hi = np.nanquantile(mean[1:, j], [.025, .975])
            rows.append(dict(target=target, source=source, n=min(counts), n_max=max(counts), keys=len(parts),
                             rho=mean[0, j], rho_lo=lo, rho_hi=hi))
    return pd.DataFrame(rows)


if __name__ == '__main__':
    methods = (sys.argv[1] if len(sys.argv) > 1 else 'gv,htd_quiet_dn').split(',')
    members = sorted(vimu.catalog('evaluation').subject.unique())
    table = clips(methods)
    table = table[table.subject.isin(members)]
    out = ceiling(table, members, methods)
    out.to_csv(HERE / 'all_retest.csv', index=False)
    speed = criterion(table, members, methods)
    speed.to_csv(HERE / 'all_clinic_speed.csv', index=False)
    pd.set_option('display.width', 250, 'display.max_rows', 500)
    print('walking clips', table.clip_id.nunique(), 'people', table.subject.nunique())
    print(out.round(3).to_string(index=False))
    print(speed.round(3).to_string(index=False))
