"""Measure chair transitions on independently observed thigh orientations on the paired clock."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.signal import butter, find_peaks, sosfiltfilt

from inputs import CACHE, OUT, inventory
from height_gait import load_trial
from signals import blocks, crop_video, extra_clips, motion_arrays, virtual_trial
from preprocessing.imu.movement_phase.algorithms import thigh_inclination


def trace(rec):
    row = pd.Series(rec)
    tag = rec.get('tag', '')
    path = CACHE / f'{row.subject}_{row.task}{tag}_thigh.csv.gz'
    side_file = CACHE / f'{row.subject}_{row.task}_native_sides.json'
    if path.exists() and side_file.exists():
        return path
    clips = extra_clips(row, tag)
    actual = load_trial(row.aligned)
    native = CACHE / f'{row.subject}_{row.task}_native_thigh.csv.gz'
    if not native.exists() or not side_file.exists():
        frame = []
        ok = actual['valid'].copy()
        sensors = [k for k in ['6306', '6307'] if k in actual['sensors'] and actual['sensors'][k]['attrs'].get('standing_ref_file')]
        medians = {sid: float(np.nanmedian(thigh_inclination(actual | dict(sensors={sid: actual['sensors'][sid]})))) for sid in sensors}
        if any(val < 70 for val in medians.values()):
            sensors = [sid for sid in sensors if medians[sid] <= 110]
        for sid in sensors:
            ok &= actual['sensors'][sid]['valid']
        span = np.flatnonzero(ok)
        jumps = (np.diff(span) != 1) | (np.diff(actual['time_us'][span]) > 1.5e6 / actual['fs'])
        for g in np.split(span, np.flatnonzero(jumps) + 1):
            if len(g) < 64 or not sensors:
                continue
            segment = crop_video(actual, actual['video_t'][g[0]], actual['video_t'][g[-1]])
            sig = thigh_inclination(segment | dict(sensors={sid: segment['sensors'][sid] for sid in sensors}))
            frame.append(pd.DataFrame(dict(t=segment['video_t'][::4], block=len(frame), real=sig[::4])))
        pd.concat(frame).to_csv(native, index=False)
        side_file.write_text(json.dumps(dict(available_median_deg=medians, used=sensors)))
    if path.exists():
        return path
    parts = []
    for p, offset, cam, bound in clips:
        m = motion_arrays(p, offset)
        for t in blocks(actual, m):
            virtual = virtual_trial(actual, m, t)
            real = crop_video(actual, virtual['video_t'][0], virtual['video_t'][-1])
            signals = {}
            for k, v in [('real', real), ('current', virtual)]:
                # Drop an invalid thigh on that block rather than filling its values from another stream.
                thighs = [s for s in ['6306', '6307'] if s in v['sensors'] and v['sensors'][s]['valid'].all() and v['sensors'][s]['attrs'].get('standing_ref_file')]
                if not thighs:
                    break
                signals[k] = thigh_inclination(v | dict(sensors={s: v['sensors'][s] for s in thighs}))[::4]
            if len(signals) == 2:
                parts.append(pd.DataFrame(dict(t=real['video_t'][::4], block=len(parts), **signals)))
    if parts:
        pd.concat(parts).to_csv(path, index=False)
    return path


def transitions(block, source):
    t = block.t.to_numpy()
    theta = block[source].to_numpy()
    if len(t) < 30 or not np.isfinite(theta).all():
        return []
    fs = 1 / np.median(np.diff(t))
    angle = sosfiltfilt(butter(3, 1.5, fs=fs, output='sos'), theta)
    events = []
    for direction, sign in [('rise', -1), ('seat', 1)]:
        v = sign * angle
        peaks = find_peaks(v, prominence=9, distance=max(1, int(0.45 * fs)))[0]
        lows = find_peaks(-v, prominence=9, distance=max(1, int(0.45 * fs)))[0]
        for end in np.r_[peaks, len(t) - 1]:
            earlier = lows[lows < end]
            start = earlier[-1] if len(earlier) else 0
            if end <= start:
                continue
            minimum = start + np.argmin(v[start : end + 1])
            delta = v[end] - v[minimum]
            if delta < 12:
                continue
            segment = v[minimum : end + 1]
            onset = minimum + np.flatnonzero(segment <= v[minimum] + 0.1 * delta)[-1]
            finish = onset + np.flatnonzero(v[onset : end + 1] >= v[end] - 0.1 * delta)[0]
            if 0.2 <= t[finish] - t[onset] <= 5:
                events.append(dict(direction=direction, start=t[onset], end=t[finish], excursion=delta, low_angle=min(angle[minimum], angle[end]), high_angle=max(angle[minimum], angle[end]), block=int(block.block.iloc[0])))
    return events


def posture_crossings(block, source, low, high):
    t = block.t.to_numpy()
    if len(t) < 30 or high - low < 20:
        return []
    fs = 1 / np.median(np.diff(t))
    theta = sosfiltfilt(butter(3, 1.5, fs=fs, output='sos'), block[source].to_numpy())
    events = []
    for direction, sign in [('rise', -1), ('seat', 1)]:
        v = sign * theta
        bottom, top = sorted([sign * low, sign * high])
        lower = bottom + 0.28 * (top - bottom)
        upper = bottom + 0.72 * (top - bottom)
        previous = None
        for i in range(len(t)):
            if v[i] <= lower:
                previous = i
            if v[i] < upper or previous is None:
                continue
            a = previous
            previous = None
            if t[i] - t[a] > 4:
                continue
            left = max(0, a - int(fs * 1.3))
            right = min(len(t), i + int(fs * 0.55) + 1)
            first = left + np.argmin(v[left : a + 1])
            last = i + np.argmax(v[i:right])
            delta = v[last] - v[first]
            if delta < 20:
                continue
            before = first + np.flatnonzero(v[first : a + 1] <= v[first] + 0.10 * delta)[-1]
            after = i + np.flatnonzero(v[i : last + 1] >= v[last] - 0.10 * delta)[0]
            if 0.15 <= t[after] - t[before] <= 5:
                events.append(dict(direction=direction, start=t[before], end=t[after], excursion=delta, low_angle=min(theta[first], theta[last]), high_angle=max(theta[first], theta[last]), block=int(block.block.iloc[0])))
    return events


def endpoints(events, task, lo, hi, angles):
    span = hi - lo
    # Use each signal's own observed angular range to distinguish sitting from walking.
    low, high = np.percentile(angles, [10, 90])
    amplitude = high - low
    valid = [e for e in events if e['excursion'] >= max(15, 0.42 * amplitude) and e['high_angle'] >= low + 0.60 * amplitude and e['low_angle'] <= low + 0.47 * amplitude]
    rises = sorted([e for e in valid if e['direction'] == 'rise'], key=lambda e: e['start'])
    if task == 'sit_to_stand':
        # Repetitions belong to a single visible bout. Never bridge a camera gap for this count.
        per_block = [[e for e in rises if e['block'] == b] for b in sorted({e['block'] for e in rises})]
        best = max(per_block, key=len, default=[])
        return {'complete_rise_count': (len(best), np.nan, np.nan), 'five_rise_duration': (best[4]['end'] - best[0]['start'], best[0]['start'], best[4]['end']) if len(best) >= 5 else (np.nan, np.nan, np.nan)}
    # A single TUG trial can leave the field of view between the two observed chair transitions.
    initial = [e for e in rises if e['start'] <= lo + 0.40 * span]
    final = [e for e in valid if e['direction'] == 'seat' and e['end'] >= hi - 0.40 * span]
    a = max(initial, key=lambda e: e['excursion'], default=None)
    b = max(final, key=lambda e: e['excursion'], default=None)
    if a and b and b['start'] > a['end'] and b['end'] - a['start'] >= 0.4 * span:
        return {'tug_total_duration': (b['end'] - a['start'], a['start'], b['end'])}
    return {'tug_total_duration': (np.nan, np.nan, np.nan)}


def score(rec):
    row = pd.Series(rec)
    file = trace(rec)
    if not file.exists():
        return []
    signal = pd.read_csv(file)
    estimates = {}
    native = pd.read_csv(CACHE / f'{row.subject}_{row.task}_native_thigh.csv.gz')
    for k, data in [('real', native), ('current', signal)]:
        events = [e for _, b in data.groupby('block') for e in transitions(b, k)]
        angles = data[k].to_numpy()
        estimates[k] = endpoints(events, row.task, row.video_start_s, row.video_end_s, angles)
        if any(not np.isfinite(v[0]) for v in estimates[k].values()):
            low, high = np.percentile(angles, [8, 92])
            crossings = [e for _, b in data.groupby('block') for e in posture_crossings(b, k, low, high)]
            if row.task == 'tug':
                crossings = events + crossings
            retry = endpoints(crossings, row.task, row.video_start_s, row.video_end_s, angles)
            if row.task == 'sit_to_stand' and np.isfinite(retry['five_rise_duration'][0]):
                estimates[k] = retry
            for f, val in retry.items():
                if not np.isfinite(estimates[k][f][0]):
                    estimates[k][f] = val
    records = []
    sides = json.loads((CACHE / f'{row.subject}_{row.task}_native_sides.json').read_text())
    reference_rule = 'native_full_trial' if len(sides['used']) == len(sides['available_median_deg']) else 'native_valid_calibrated_thigh_' + '_'.join(sides['used'])
    camera = extra_clips(row, rec.get('tag', ''))[0][2]
    # In both Sub006 chair tasks camera 2 tracks a coat hanging over a chair.
    invalid_track = row.subject == 'Sub006' and camera == 'ch2'
    for feature in estimates['real']:
        real, a, b = estimates['real'][feature]
        current, c, d = estimates['current'][feature]
        if invalid_track:
            current, c, d = np.nan, np.nan, np.nan
        records.append(dict(subject=row.subject, cohort=row.cohort, task=row.task, condition=row.condition, feature=feature, real=real, current=current, height=current, height_standing=current, real_start=a, real_end=b, virtual_start=c, virtual_end=d, blocks=signal.block.nunique(), reference_rule=reference_rule, rule='wrong_track_coat_on_chair' if invalid_track else 'paired_thigh_posture_transitions'))
    return records


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ready-only', action='store_true')
    parser.add_argument('--alternate', action='store_true')
    args = parser.parse_args()
    jobs = inventory().query("task in ['sit_to_stand','tug']").to_dict('records')
    if args.alternate:
        jobs = [r | dict(tag='_alternate') for r in jobs if (CACHE / f"{r['subject']}_{r['task']}_alternate_selection.json").exists()]
    if args.ready_only:
        present = []
        for rec in jobs:
            try:
                if extra_clips(pd.Series(rec), rec.get('tag', '')):
                    present.append(rec)
            except FileNotFoundError:
                pass
        jobs = present
    with ProcessPoolExecutor(5) as pool:
        result = list(pool.map(score, jobs))
    pd.DataFrame([r for group in result for r in group]).to_csv(OUT / ('chair_alternate.csv' if args.alternate else 'chair.csv'), index=False)
