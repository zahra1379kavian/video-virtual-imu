"""Compare all settings with paired controls and quantify the matched three-region contrast."""
from itertools import product

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from sweep import CAMS, CONVERSIONS, FEATURES, KEYS, MOTIONS, OUT, TRACKERS
from sensor_reconstruction.report_pilot import agreement

CHOICE = ['condition', *KEYS, 'conversion']
PAIR = [k for k in CHOICE if k != 'motion']
METRICS = ['rho', 'icc', 'mae']


def metrics(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    stat = agreement(a, b)
    rho = np.nan
    if len(a) >= 3 and np.ptp(a) and np.ptp(b):
        rho = np.corrcoef(rankdata(a), rankdata(b))[0, 1]
    return dict(rho=rho, icc=stat['icc_a1'], mae=stat['mae'])


def loo_means(ref):
    for source in ['real', 'real_tilt']:
        for f in FEATURES:
            values = ref[source + '_' + f]
            groups = values.groupby(ref.condition)
            ref[f'{source}_mean_{f}'] = (groups.transform('sum') - values.fillna(0)) / (groups.transform('count') - values.notna().astype(int))
    return ref


def all_metrics(data):
    out = []
    for choice, group in data.groupby(CHOICE, sort=False):
        keys = dict(zip(CHOICE, choice))
        symmetric = keys['conversion'] == 'rescale_tilt_matched'
        actual, current = ('real_tilt', 'tilt') if symmetric else ('real', 'current')
        for f in FEATURES:
            a, b, c, m = [group[k].to_numpy(float) for k in [f'{actual}_{f}', f, f'{current}_{f}', f'{actual}_mean_{f}']]
            eligible = np.isfinite(a) & np.isfinite(c) & np.isfinite(m)
            available = eligible & np.isfinite(b)
            row = keys | dict(feature=f, n_eligible=len(group), n_reference=int(eligible.sum()), n_camera=int(available.sum()))
            for prefix, mask, pred in [('full', eligible, np.where(available, b, c)), ('available', available, b)]:
                for label, estimates in [('', pred), ('_current', c)]:
                    stats = metrics(a[mask], estimates[mask])
                    row.update({prefix + label + '_' + key: val for key, val in stats.items()})
                row[prefix + '_mean_mae'] = np.mean(np.abs(a[mask] - m[mask])) if mask.any() else np.nan
            row['beats_both'] = row['full_mae'] < min(row['full_current_mae'], row['full_mean_mae'])
            out.append(row)
    return pd.DataFrame(out)


def rank_settings(table, scope):
    group = table.groupby(['condition', 'feature'])
    ranks = [group[scope + '_' + m].rank(ascending=(m == 'mae'), na_option='bottom') for m in METRICS]
    table = table.assign(metric_rank=sum(ranks) / len(ranks), beats_both=table[scope + '_mae'] < table[[scope + '_current_mae', scope + '_mean_mae']].min(axis=1))
    ranking = table.groupby(CHOICE, as_index=False).agg(features_beating_both=('beats_both', 'sum'), mean_rank=('metric_rank', 'mean'), camera_feature_pairs=('n_camera', 'sum'))
    ranking = ranking.sort_values(['condition', 'features_beating_both', 'mean_rank', 'camera_feature_pairs', *KEYS, 'conversion'], ascending=[True, False, True, False, True, True, True, True, True])
    ranking['position'] = ranking.groupby('condition').cumcount() + 1
    return ranking


def region_contrast(data):
    subset = data[data.motion.isin(['pelvis', 'pelvis_trunk_shin'])]
    out = []
    for choice, group in subset.groupby(PAIR, sort=False):
        keys = dict(zip(PAIR, choice))
        pelvis = group[group.motion == 'pelvis'].set_index('subject').sort_index()
        three = group[group.motion == 'pelvis_trunk_shin'].set_index('subject').loc[pelvis.index]
        for f in FEATURES:
            actual, a, b = pelvis['real_' + f], pelvis[f], three[f]
            ok = np.isfinite(actual) & np.isfinite(a) & np.isfinite(b)
            p, t = metrics(actual[ok], a[ok]), metrics(actual[ok], b[ok])
            row = keys | dict(feature=f, n_paired=int(ok.sum()), n_pelvis=int((actual.notna() & a.notna()).sum()), n_three=int((actual.notna() & b.notna()).sum()))
            for m in METRICS:
                row['pelvis_' + m], row['three_' + m] = p[m], t[m]
                row['change_' + m] = t[m] - p[m] if p[m] is not None and t[m] is not None else np.nan
            out.append(row)
    return pd.DataFrame(out)


def main():
    parts = ['original', 'three_region']
    refs = [pd.read_csv(OUT / f'references_{p}.csv') for p in parts]
    pd.testing.assert_frame_equal(*refs)
    ref = loo_means(refs[0].copy())
    ref.to_csv(OUT / 'references.csv', index=False)
    data = pd.concat([pd.read_csv(OUT / f'predictions_{p}.csv.gz') for p in parts], ignore_index=True)
    expected = set(product(TRACKERS, CAMS, MOTIONS, [1., 3.5], CONVERSIONS + ['rescale_tilt_matched']))
    assert set(data[KEYS + ['conversion']].itertuples(index=False, name=None)) == expected
    assert not data.duplicated(CHOICE + ['subject']).any()
    assert data.groupby(CHOICE).size().eq(data.groupby(CHOICE).size().index.get_level_values('condition').map(ref.condition.value_counts())).all()
    data = data.merge(ref, on=['condition', 'subject'], validate='many_to_one')
    scores = all_metrics(data)
    secondary = scores.conversion == 'rescale_tilt_matched'
    scores[secondary].to_csv(OUT / 'tilt_matched_sensitivity.csv', index=False)
    primary = scores[~secondary].copy()
    primary.to_csv(OUT / 'all_settings.csv', index=False)
    ranks = rank_settings(primary, 'full')
    available = rank_settings(primary, 'available')[CHOICE + ['position', 'features_beating_both']].rename(columns={'position': 'available_position', 'features_beating_both': 'available_features_beating_both'})
    ranks = ranks.merge(available, on=CHOICE, validate='one_to_one')
    ranks.to_csv(OUT / 'ranking.csv', index=False)
    best = ranks[ranks.position == 1]
    best.merge(primary, on=CHOICE, validate='one_to_many').to_csv(OUT / 'best_settings.csv', index=False)
    data.merge(best[CHOICE], on=CHOICE, validate='many_to_one').to_csv(OUT / 'best_predictions.csv', index=False)
    region_contrast(data[data.conversion != 'rescale_tilt_matched']).to_csv(OUT / 'pelvis_vs_three_regions.csv', index=False)
    print(best.to_string(index=False))


if __name__ == '__main__':
    main()
