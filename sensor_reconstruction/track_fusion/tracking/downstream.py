"""Compare person-specific information and downstream classification on matched samples."""

from fall_labels import recurrent_fallers

import argparse
import ast
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from shared.evaluation import BANDS, CLIP_KEYS, band, crop_video, held_half_share, load_pair, load_trial, longest
from shared.inputs import ARCHIVE, RUN, catalog
from shared.person_metrics import coordination_rows, feature_matrix, matching, within_person

from activity_inputs import FEATURES as ACTIVITY_FEATURES, window_features

SAFE_METHODS = ['real', 'baseline', 'final']
FALL_FEATURES = ['sway_acceleration_rms_AP', 'sway_acceleration_rms_ML', 'sway_acceleration_rms_horizontal', 'sway_power_AP', 'sway_power_ML']


def compare_signals(job):
    row, output, other = job
    meta = {k: row[k] for k in CLIP_KEYS}
    real, baseline = load_pair(row)
    trial = load_trial(output / 'virtual_imu' / row['clip_id'] / 'simulation/simulated_imu.h5')
    final = crop_video(trial, row['paired_start_s'] - 1e-7, row['paired_end_s'] + 1e-7)
    np.testing.assert_array_equal(real['time_us'], final['time_us'])
    trials = dict(real=real, baseline=baseline, final=final)
    sid = '6360'
    valid = np.logical_and.reduce([t['valid'] & t['sensors'][sid]['valid'] for t in trials.values()])
    values = {k: np.column_stack([t['sensors'][sid]['values'][sig] for sig in ['Accelerometer', 'Gyroscope']]) for k, t in trials.items()}
    windows, count = window_features(values, real['time_us'] * 1e-6, valid, real['fs'])
    activity = [meta | dict(windows=count) | w for w in windows]
    coordination = coordination_rows(meta, trials, valid)
    null = []
    if other is not None:
        paired = [crop_video(load_trial(other['simulated_imu']), other['paired_start_s'] - 1e-7, other['paired_end_s'] + 1e-7), crop_video(load_trial(output / 'virtual_imu' / other['clip_id'] / 'simulation/simulated_imu.h5'), other['paired_start_s'] - 1e-7, other['paired_end_s'] + 1e-7)]
        for s in ['6360', '7490', '7507']:
            if s not in real['sensors']:
                continue
            ref = real['sensors'][s]
            y = ref['values']['Accelerometer']
            y = y[longest(valid & ref['valid'] & np.isfinite(y).all(1))]
            for method, signal in zip(['baseline', 'final'], paired):
                ghost = signal['sensors'][s]
                x = ghost['values']['Accelerometer']
                x = x[longest(signal['valid'] & ghost['valid'] & np.isfinite(x).all(1))]
                n = min(len(x), len(y))
                if n < 2.5 * real['fs']:
                    continue
                for name in ['slow', 'mid', 'high']:
                    lo, hi = BANDS[name]
                    share = held_half_share(band(x[:n], real['fs'], lo, hi), band(y[:n], real['fs'], lo, hi))
                    null.append(meta | dict(sensor=s, band=name, method=method, other_subject=other['subject'], waveform_share=share))
    return activity, coordination, null


def activity(table):
    rows = []
    for subject, test in table.groupby('subject'):
        training = table[table.method.eq('real') & table.subject.ne(subject)]
        person_task = training.groupby(['subject', 'task']).clip_id.transform('size')
        task_people = training.groupby('task').subject.transform('nunique')
        weight = 1 / (person_task * task_people)
        weight /= weight.mean()
        x = np.log1p(training[ACTIVITY_FEATURES].to_numpy())
        scaler = StandardScaler().fit(x, sample_weight=weight)
        model = LogisticRegression(C=1, max_iter=2000).fit(scaler.transform(x), training.task, sample_weight=weight)
        pred = model.predict(scaler.transform(np.log1p(test[ACTIVITY_FEATURES].to_numpy())))
        rows.append(test[CLIP_KEYS + ['method']].assign(predicted=pred, correct=pred == test.task))
    return pd.concat(rows, ignore_index=True)


def falls(matrix):

    fallers = recurrent_fallers()
    subjects = matrix.index.get_level_values('subject').unique()
    labs = pd.Series(subjects.isin(fallers), index=subjects)
    fields = [x for x in matrix if x.split('|')[0] in FALL_FEATURES]
    rows = []
    for condition in ['eyes_open', 'eyes_closed']:
        t = matrix.xs(('sway', condition), level=('task', 'condition'))[fields]
        cross = {m: t.xs(m, level='method') for m in SAFE_METHODS}
        people = sorted(set(labs.index).intersection(*[set(x.index) for x in cross.values()]))
        for method, frame in cross.items():
            for subject in people:
                train = [s for s in people if s != subject]
                good = frame.loc[train].notna().mean() >= .80
                x = np.log1p(frame.loc[train, good].clip(lower=0))
                y = np.log1p(frame.loc[[subject], good].clip(lower=0))
                center = x.median()
                scaler = StandardScaler().fit(x.fillna(center))
                model = LogisticRegression(C=1, class_weight='balanced', max_iter=1000)
                model.fit(scaler.transform(x.fillna(center)), labs.loc[train])
                value = model.predict_proba(scaler.transform(y.fillna(center)))[0, 1]
                rows.append(dict(condition=condition, method=method, subject=subject, faller=bool(labs[subject]), probability=value))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=5)
    parser.add_argument('--output', type=Path, default=RUN)
    args = parser.parse_args()
    out = args.output
    data = pd.read_csv(out / 'all_features.csv', keep_default_na=False)
    data = data[data.method.isin(SAFE_METHODS)].assign(value=lambda d: pd.to_numeric(d.value, errors='coerce'))
    matrix = feature_matrix(data)
    people = matching(matrix)
    people.to_csv(out / 'person_matching.csv', index=False)
    people.groupby(['task', 'condition', 'method']).agg(accuracy=('correct', 'mean'), chance=('chance', 'mean'), people=('subject', 'nunique')).to_csv(out / 'person_matching_summary.csv')
    within_person(matrix).to_csv(out / 'within_person_eye_change.csv', index=False)
    fall = falls(matrix)
    fall.to_csv(out / 'fall_predictions.csv', index=False)
    fall.groupby(['condition', 'method']).apply(lambda x: pd.Series(dict(auc=roc_auc_score(x.faller, x.probability), participants=len(x), fallers=x.faller.sum())), include_groups=False).to_csv(out / 'fall_auc.csv')
    jobs = []
    for _, group in catalog().groupby(['task', 'condition', 'cohort']):
        records = group.to_dict('records')
        for i, row in enumerate(records):
            alternatives = [other for other in records[i + 1:] + records[:i] if other['subject'] != row['subject']]
            other = min(alternatives, key=lambda x: abs(x['paired_duration_s'] - row['paired_duration_s'])) if alternatives else None
            jobs.append((row, out, other))
    activity_data, coordination, null = [], [], []
    with ProcessPoolExecutor(args.workers) as pool:
        for a, c, noise in pool.map(compare_signals, jobs):
            activity_data.extend(a)
            coordination.extend(c)
            null.extend(noise)
    pd.DataFrame(null).to_csv(out / 'another_person_waveform_control.csv', index=False)
    a = activity(pd.DataFrame(activity_data))
    a.to_csv(out / 'activity_predictions.csv', index=False)
    score = a.groupby(['method', 'task', 'subject']).correct.mean().groupby(['method', 'task']).mean()
    score.to_csv(out / 'activity_recall.csv', header=['person_weighted_recall'])
    score.groupby('method').mean().to_csv(out / 'activity_accuracy.csv', header=['person_balanced_accuracy'])
    corr = pd.DataFrame(coordination)
    corr.to_csv(out / 'coordination.csv', index=False)
    keys = ['task', 'condition', 'sensor', 'other', 'method']
    corr.groupby(keys)[['angular_speed_correlation', 'chest_to_lumbar_rate']].median().to_csv(out / 'coordination_summary.csv')
    print('Participant matching, within-person sway, coordination, falls and activity tables written', flush=True)


if __name__ == '__main__':
    main()
