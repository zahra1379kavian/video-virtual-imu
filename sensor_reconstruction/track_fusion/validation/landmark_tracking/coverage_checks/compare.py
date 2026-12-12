"""Score the three Step 3 methods on a common set of participants for each feature."""

from pathlib import Path

import numpy as np
import pandas as pd

from height_gait import COHORTS, OUTPUT
from sensor_reconstruction.report_pilot import agreement, primary_features

PRIMARY = {'gait_speed': 'walk', 'cadence': 'walk', 'stride_time_cv': 'walk', 'turn_duration': 'turn_360', 'turn_peak_angular_speed': 'turn_360'}
SECONDARY = {'complete_rise_count': ('sit_to_stand', '5x'), 'five_rise_duration': ('sit_to_stand', '5x'), 'tug_total_duration': ('tug', '3m_walkway')}
SWAY = {'ap': 'sway_acceleration_rms_AP', 'ml': 'sway_acceleration_rms_ML', 'horizontal': 'sway_acceleration_rms_horizontal', 'power': 'sway_power_AP'}
METHODS = {'current': 'Current', 'height': 'Current + height', 'height_standing': 'Height + standing'}
FEATURE_LABELS = dict(gait_speed='Gait speed', cadence='Cadence', stride_time_cv='Stride time CV', turn_duration='Turn duration', turn_peak_angular_speed='Turn peak angular speed', complete_rise_count='Complete rises', five_rise_duration='Five-rise duration', tug_total_duration='Timed Up and Go duration')
SWAY_LABELS = dict(ap='Forward–backward RMS', ml='Side-to-side RMS', horizontal='Horizontal RMS', power='Forward–backward power')
STEP2 = OUTPUT.parents[1] / 'tracker_comparison'


def nonstanding(catalog, cohort, root, gait):
    folders = list(map(Path, catalog['clip']))
    primary = pd.DataFrame(primary_features(folders)).set_index(['subject', 'feature']).sort_index()
    saved = pd.read_csv(root / 'report/primary_by_participant.csv').set_index(['subject', 'feature']).sort_index()
    pd.testing.assert_index_equal(saved.index, primary.index)
    for column in ['real', 'simulated', 'real_n', 'simulated_n']:
        np.testing.assert_allclose(saved[column], primary[column], equal_nan=True)
    pd.testing.assert_series_equal(saved.status, primary.status)
    primary = primary.reset_index()
    primary['task'] = primary.feature.map(PRIMARY)
    primary['condition'] = primary.task.map(dict(walk='6min', turn_360='1x'))
    pairs = pd.read_csv(root / 'report/features_by_clip.csv', usecols=['subject', 'task', 'condition', 'clip', 'feature', 'unit', 'real', 'simulated'])
    secondary = []
    for feature, (task, condition) in SECONDARY.items():
        selected = pairs.query('feature == @feature and task == @task and condition == @condition').copy()
        expected = catalog.query('task == @task and condition == @condition')
        pd.testing.assert_index_equal(pd.Index(sorted(selected['clip'])), pd.Index(sorted(expected['clip'])))
        selected['status'] = np.where(selected[['real', 'simulated']].notna().all(axis=1), 'paired', 'unavailable')
        secondary.append(selected)
    rows = pd.concat([primary, *secondary], ignore_index=True)
    rows['cohort'] = cohort
    rows['current'] = rows.simulated
    rows['height'] = rows.current
    speed = rows.feature.eq('gait_speed')
    corrected = gait.reindex(rows.loc[speed, 'subject'])
    measured = corrected.height_scale.notna().to_numpy()
    np.testing.assert_allclose(rows.loc[speed, 'real'].to_numpy()[measured], corrected.real.to_numpy()[measured], equal_nan=True)
    rows.loc[speed, 'height'] = corrected.simulated.to_numpy()
    rows.loc[speed & rows.status.eq('paired') & rows.height.isna(), 'status'] = 'height_or_corrected_speed_unavailable'
    rows['height_standing'] = rows.height
    return rows


def standing(catalog):
    predictions = pd.read_csv(STEP2 / 'best_predictions.csv')
    keys = ['subject', 'condition']
    selected = catalog.loc[catalog.task.eq('sway'), keys + ['cohort', 'paired_start_s', 'paired_end_s', 'sample_interval_s']]
    matched = selected.merge(predictions, on=keys, validate='one_to_one', how='outer', indicator=True)
    assert matched['_merge'].eq('both').all()
    for delta in [matched.start_s - matched.paired_start_s, matched.paired_end_s - matched.end_s]:
        assert delta.between(.3 - 1e-7, .3 + matched.sample_interval_s + 1e-7).all()
    best = pd.read_csv(STEP2 / 'best_settings.csv')
    choices = ['condition', 'tracker', 'camera', 'motion', 'conversion', 'upper_hz']
    assert matched[choices].drop_duplicates().merge(best[choices].drop_duplicates(), on=choices, how='outer', indicator=True)['_merge'].eq('both').all()
    rows = []
    for key, feature in SWAY.items():
        part = matched[keys + ['cohort']].copy()
        part['task'] = 'sway'
        part['feature'] = feature
        part['unit'] = 'm^2/s^4' if key == 'power' else 'm/s^2'
        part['real'] = matched['real_' + key]
        part['current'] = matched['current_' + key]
        part['height'] = part.current
        part['height_standing'] = matched[key]
        part['status'] = np.where(part[['real', *METHODS]].notna().all(axis=1), 'paired', 'unavailable')
        rows.append(part)
    return pd.concat(rows, ignore_index=True)


def score(pairs):
    result = []
    for scope, subset in [('all', pairs), *pairs.groupby('cohort')]:
        for (task, condition, feature, unit), group in subset.groupby(['task', 'condition', 'feature', 'unit'], sort=False):
            common = group[group.in_comparison]
            record = dict(cohort=scope, task=task, condition=condition, feature=feature, unit=unit, n=len(common))
            for method in METHODS:
                metrics = agreement(common.real, common[method])
                record[method + '_mae'] = metrics['mae']
                record[method + '_icc'] = metrics['icc_a1']
            result.append(record)
    return pd.DataFrame(result)


def format_table(metrics):
    rows = []
    for row in metrics.itertuples():
        if row.feature in FEATURE_LABELS:
            label = FEATURE_LABELS[row.feature]
        else:
            key = next(k for k, f in SWAY.items() if f == row.feature)
            label = SWAY_LABELS[key] + ', ' + row.condition.replace('_', ' ')
        unit = {'m/s^2': 'm/s²', 'm^2/s^4': 'm²/s⁴', 'degree/s': '°/s'}.get(row.unit, row.unit)
        values = {'Feature': label, 'Unit': unit, 'Paired n': row.n}
        for method, name in METHODS.items():
            mae, icc = getattr(row, method + '_mae'), getattr(row, method + '_icc')
            if row.n:
                values[name] = f'{mae:.5f} / {icc:.3f}' if pd.notna(icc) else f'{mae:.5f} / —'
            else:
                values[name] = '—'
        rows.append(values)
    return pd.DataFrame(rows)


def run():
    gait = pd.read_csv(OUTPUT / 'height_gait_by_participant.csv').set_index('subject', verify_integrity=True)
    catalogs, parts = [], []
    for cohort, root in COHORTS.items():
        catalog = pd.read_csv(root / 'dataset_catalog.csv')
        catalog['cohort'] = cohort
        catalogs.append(catalog)
        parts.append(nonstanding(catalog, cohort, root, gait))
    catalog = pd.concat(catalogs, ignore_index=True)
    assert not catalog['clip'].duplicated().any() and catalog.groupby('subject').cohort.nunique().eq(1).all()
    walk = catalog[catalog.task == 'walk'].groupby('subject').size()
    np.testing.assert_array_equal(walk[gait.index], gait.clips)
    parts.append(standing(catalog))
    columns = ['subject', 'cohort', 'task', 'condition', 'feature', 'unit', 'real', *METHODS, 'status']
    pairs = pd.concat(parts, ignore_index=True)[columns]
    assert not pairs.duplicated(['subject', 'condition', 'feature']).any()
    pairs['in_comparison'] = pairs.status.eq('paired') & np.isfinite(pairs[['real', *METHODS]]).all(axis=1)
    metrics = score(pairs)
    all_scores = metrics[metrics.cohort == 'all'].copy()
    best = pd.read_csv(STEP2 / 'best_settings.csv')
    for r in best.itertuples():
        key = (r.condition, SWAY[r.feature])
        result = all_scores.set_index(['condition', 'feature']).loc[key]
        np.testing.assert_allclose([result.n, result.current_mae, result.current_icc], [r.n_camera, r.full_current_mae, r.full_current_icc])
        np.testing.assert_allclose([result.height_standing_mae, result.height_standing_icc], [r.full_mae, r.full_icc])
    feature_order = [*PRIMARY, *SECONDARY, *SWAY.values()]
    all_scores['order'] = all_scores.feature.map(feature_order.index)
    all_scores['standing_order'] = all_scores.condition.map({'eyes_open': 1, 'eyes_closed': 2}).fillna(0)
    table = format_table(all_scores.sort_values(['standing_order', 'order']))
    pairs.to_csv(OUTPUT / 'participant_predictions.csv', index=False)
    metrics.to_csv(OUTPUT / 'agreement.csv', index=False)
    table.to_csv(OUTPUT / 'feature_table.csv', index=False)
    return catalog, metrics, table


if __name__ == '__main__':
    import argparse
    import sys

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--strict', action='store_true', help='Recompute the archived strict comparison.')
    if parser.parse_args().strict:
        run()
    else:
        sys.path.insert(0, str(Path(__file__).resolve().parent / 'clip_recovery'))
        from report import main
        main()
