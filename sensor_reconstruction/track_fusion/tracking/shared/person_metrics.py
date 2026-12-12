"""Person matching, within-person sway, and sensor coordination."""

import numpy as np
import pandas as pd
from scipy.signal import correlate, correlation_lags

from .evaluation import FEATURE_KEYS, agreement, band, longest, normalize_feature_ids
from .inputs import PARTS

SENSORS = list(PARTS)
MATCH_KEYS = ['task', 'condition', 'method', 'subject', 'match', 'correct', 'chance', 'features']


def coordination_rows(meta, trials, valid, include_timing=False):
    fs = trials['real']['fs']
    coordination = []
    for method, t in trials.items():
        angular = []
        for s in SENSORS:
            if s not in t['sensors']:
                angular.append(np.full(len(valid), np.nan))
                continue
            sensor = t['sensors'][s]
            x = np.linalg.norm(sensor['values']['Gyroscope'], axis=1)
            x[~sensor['valid'] | ~valid] = np.nan
            angular.append(x)
        matrix = pd.DataFrame(np.column_stack(angular), columns=SENSORS)
        cors = matrix.corr(min_periods=int(2 * fs))
        for i, s in enumerate(SENSORS):
            for other_sensor in SENSORS[:i]:
                coordination.append(meta | dict(method=method, sensor=s, other=other_sensor, angular_speed_correlation=cors.loc[s, other_sensor]))
        good = np.isfinite(matrix[['6360', '7490']]).all(1)
        rates = matrix.loc[good, ['6360', '7490']].to_numpy()
        ratio = np.mean(rates[:, 1]) / np.mean(rates[:, 0]) if len(rates) and np.mean(rates[:, 0]) > 1e-8 else np.nan
        coordination.append(meta | dict(method=method, sensor='7490', other='6360', chest_to_lumbar_rate=ratio))
        if include_timing and meta['task'] == 'walk':
            for arm in ['7468', '7467']:
                for leg in ['7450', '7464']:
                    pair = matrix[[leg, arm]].to_numpy()
                    pair = pair[longest(np.isfinite(pair).all(1))]
                    lag, peak = np.nan, np.nan
                    if len(pair) >= 2.5 * fs:
                        y, x = band(pair, fs, .5, 3.).T
                        norm = np.linalg.norm(x) * np.linalg.norm(y)
                        if norm > 1e-10:
                            lags = correlation_lags(len(y), len(x))
                            keep = np.abs(lags) <= .5 * fs
                            corr = correlate(y, x)[keep] / norm
                            i = corr.argmax()
                            lag, peak = lags[keep][i] / fs, corr[i]
                    coordination.append(meta | dict(method=method, sensor=leg, other=arm, arm_leg_lag_s=lag, arm_leg_peak_correlation=peak))
    return coordination


def feature_matrix(table, by_clip=False):
    keys = ['task', 'condition', 'subject', 'method']
    if by_clip:
        keys.append('clip_id')
    frame = normalize_feature_ids(table)
    frame['metric'] = frame[FEATURE_KEYS].astype(str).agg('|'.join, axis=1)
    return frame.pivot_table(index=keys, columns='metric', values='value', aggfunc='mean')


def matching(matrix, methods=('baseline', 'final')):
    rows = []
    by_clip = 'clip_id' in matrix.index.names
    for (task, condition), frames in matrix.groupby(level=['task', 'condition']):
        frame = frames.droplevel(['task', 'condition'])
        actual = frame.xs('real', level='method')
        for method in methods:
            if method not in frame.index.get_level_values('method'):
                continue
            candidate = frame.xs(method, level='method')
            paired = actual.index.intersection(candidate.index)
            columns = actual.columns[(actual.loc[paired].notna() & candidate.loc[paired].notna()).mean() >= .85]
            columns = [c for c in columns if not any(word in c.lower() for word in ['duration', 'distance', 'count', 'window', 'sample', 'minutes', 'interval'])]
            reference = actual.loc[paired, columns]
            people = paired.get_level_values('subject')
            for key, person in zip(paired, people):
                peers = reference.loc[people != person]
                center, spread = peers.median(), peers.std()
                active = spread[spread > 1e-10].index
                if len(active) < 3:
                    continue
                normal = ((reference[active] - center[active]) / spread[active]).fillna(0.).clip(-5., 5.)
                x = ((candidate.loc[key, active] - center[active]) / spread[active]).fillna(0.).clip(-5., 5.)
                d = (normal - x).pow(2).mean(axis=1)
                match = d.idxmin()
                clip = dict(clip_id=key[1], matched_clip_id=match[1]) if by_clip else {}
                match_person = match[0] if by_clip else match
                rows.append(dict(task=task, condition=condition, method=method, subject=person, match=match_person, correct=match_person == person, chance=np.mean(people == person), features=len(active)) | clip)
    return pd.DataFrame(rows, columns=MATCH_KEYS + (['clip_id', 'matched_clip_id'] if by_clip else []))


def within_person(matrix, methods=('baseline', 'final')):
    rows = []
    conditions = [('sway', 'eyes_closed'), ('sway', 'eyes_open')]
    if all(key in matrix.index.droplevel(['subject', 'method']) for key in conditions):
        closed, opened = [matrix.xs(key, level=['task', 'condition']) for key in conditions]
        delta = closed - opened
        real = delta.xs('real', level='method')
        for method in methods:
            virtual = delta.xs(method, level='method').reindex(real.index)
            for f in real:
                if real[f].notna().sum() >= 3:
                    rows.append(dict(feature=f, method=method) | agreement(real[f], virtual[f]))
    return pd.DataFrame(rows, columns=['feature', 'method', 'n', 'icc', 'rho', 'mae'])
