"""Fit and add speed-scaled heel-strike residuals after the contact gate passes."""

from pathlib import Path

import numpy as np
import pandas as pd

from shared.evaluation import band
from motion import TRUNK, interp

RELATIVE_TIME = np.arange(-13, 40) / 128
SITES = {'left': ['6306', '7450', '7469', *TRUNK], 'right': ['6307', '7464', '7452', *TRUNK]}
CHANNELS = ['Accelerometer', 'Gyroscope']


def walking_speed(row):
    frame = pd.read_csv(row['simulated_features'])
    speeds = frame.loc[frame.feature.eq('gait_speed'), 'value'].dropna()
    return float(speeds.median().clip(.3, 2.5)) if len(speeds) else 1.


def templates(row, real, candidate):
    t = real['video_t']
    speed = walking_speed(row)
    frame = pd.read_csv(Path(row['clip']) / 'comparison/real_events.csv')
    strikes = frame[frame.event.eq('IC')]
    result = []
    for side, sites in SITES.items():
        events = strikes.loc[strikes.side.eq(side), 'video_time_s']
        for sid in sites:
            if sid not in real['sensors']:
                continue
            a, b = real['sensors'][sid], candidate['sensors'][sid]
            valid = real['valid'] & candidate['valid'] & a['valid'] & b['valid']
            difference = np.column_stack([a['values'][k] - b['values'][k] for k in CHANNELS])
            for event in events:
                times = event + RELATIVE_TIME
                first, last = np.searchsorted(t, [times[0] - .06, times[-1] + .06])
                if first == 0 or last >= len(t) or not valid[first:last].all() or not np.isfinite(difference[first:last]).all():
                    continue
                trimmed = band(difference[first:last], real['fs'], 3., 10.)
                pulse = interp(times, t[first:last], trimmed)
                result.append((row['subject'], side, sid, speed, pulse))
    return result


def fit(rows):
    groups = {}
    for subject, side, sid, speed, pulse in rows:
        groups.setdefault((side, sid), {}).setdefault(subject, []).append((speed, pulse))
    models = {}
    for (side, sid), participants in groups.items():
        values = {}
        for holdout in ['evaluation', *participants]:
            peers = [v for p, v in participants.items() if p != holdout]
            if len(peers) < 2:
                continue
            speed = float(np.median([np.median([a for a, _ in pairs]) for pairs in peers]))
            traces = [np.median([pulse * np.clip(speed / max(v, .3), .5, 1.5) for v, pulse in pairs], axis=0) for pairs in peers]
            template = np.median(traces, axis=0) * np.hanning(len(RELATIVE_TIME))[:, None]
            values[holdout] = dict(reference_speed=speed, waveform=template.tolist())
        models[f'{side}/{sid}'] = values
    return models


def apply(model, held, row, base, changes, contacts):
    speed = walking_speed(row)
    t = base['video_t']
    result = changes.copy()
    for side, sites in SITES.items():
        for sid in sites:
            by_held = model.get(f'{side}/{sid}', {})
            fit = by_held.get(held)
            if fit is None:
                continue
            template = np.asarray(fit['waveform'])
            factor = np.clip(speed / fit['reference_speed'], .5, 1.5)
            sensor = base['sensors'][sid]['values'] | result.get(sid, {})
            updated = np.column_stack([sensor[name] for name in CHANNELS])
            for event in contacts[side]:
                inside = (t >= event + RELATIVE_TIME[0]) & (t <= event + RELATIVE_TIME[-1])
                updated[inside] += factor * interp(t[inside] - event, RELATIVE_TIME, template)
            result.setdefault(sid, {}).update({name: updated[:, i * 3:i * 3 + 3] for i, name in enumerate(CHANNELS)})
    return result
