"""Movement calculations in image coordinates, with explicit gap boundaries."""

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks


def segments(mask, times, ids=None):
    mask = np.asarray(mask, dtype=bool)
    if not len(mask):
        return []
    breaks = np.zeros(len(mask), dtype=bool)
    if len(times) > 1:
        breaks[1:] = np.diff(times) > 1.5 * np.median(np.diff(times))
    if ids is not None:
        breaks[1:] |= (ids[1:] != ids[:-1]) | (ids[1:] < 0) | (ids[:-1] < 0)
    starts = np.flatnonzero(mask & (~np.r_[False, mask[:-1]] | breaks))
    ends = np.flatnonzero(mask & (~np.r_[mask[1:], False] | np.r_[breaks[1:], False])) + 1
    return list(zip(starts, ends))


def statistics(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return dict(n=0, mean=None, sd=None, cv=None)
    mean = float(np.mean(values))
    sd = float(np.std(values, ddof=1)) if len(values) >= 2 else None
    cv = 100 * sd / mean if sd is not None and mean > 1e-8 else None
    return dict(n=len(values), mean=mean, sd=sd, cv=cv)


def angle(a, b, c):
    u, v = a - b, c - b
    denominator = np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1)
    cosine = np.full(denominator.shape, np.nan)
    np.divide(np.sum(u * v, axis=-1), denominator, out=cosine, where=denominator > 1e-8)
    return np.degrees(np.arccos(np.clip(cosine, -1, 1)))


def trunk_angle(pelvis, shoulders, vertical=(0, -1)):
    u = shoulders - pelvis
    vertical = np.asarray(vertical, dtype=float)
    vertical /= np.linalg.norm(vertical)
    length = np.linalg.norm(u, axis=1)
    cosine = np.full(length.shape, np.nan)
    np.divide(u @ vertical, length, out=cosine, where=length > 1e-8)
    return np.degrees(np.arccos(np.clip(cosine, -1, 1)))


def path_summary(points, times, ids):
    valid = np.isfinite(points).all(axis=1)
    lengths, durations = [], []
    for a, b in segments(valid, times, ids):
        if b - a > 1:
            lengths.append(float(np.linalg.norm(np.diff(points[a:b], axis=0), axis=1).sum()))
            durations.append(float(times[b - 1] - times[a]))
    if not np.any(valid):
        return None
    centered = points[valid] - np.mean(points[valid], axis=0)
    duration = sum(durations)
    return dict(rms_u=float(np.sqrt(np.mean(centered[:, 0] ** 2))),
                rms_v=float(np.sqrt(np.mean(centered[:, 1] ** 2))), path_length=sum(lengths),
                valid_duration=duration, mean_speed=sum(lengths) / duration if duration else None,
                n=int(valid.sum()), coverage=float(valid.mean()))


def walking_events(points, times, ids, names, intervals=None, min_bout_s=2.5):
    """Kinematic event candidates along projected travel; these need video review.

    The image travel direction adapts the local AP axis in movement_feature.md.
    Reversals, missing required points, source-ID changes and timestamp gaps
    terminate a bout. No hidden frames are filled here.
    """
    index = {name: i for i, name in enumerate(names)}
    needed = ['left_hip', 'right_hip', 'left_heel', 'right_heel', 'left_big_toe', 'right_big_toe']
    if any(name not in index for name in needed):
        return [], []
    valid = np.isfinite(points[:, [index[name] for name in needed]]).all(axis=(1, 2))
    if intervals is not None:
        permitted = np.zeros(len(times), dtype=bool)
        for start, end in intervals:
            permitted |= (times >= start) & (times <= end)
        valid &= permitted
    pelvis = points[:, [index['left_hip'], index['right_hip']]].mean(axis=1)
    events, bouts = [], []
    for a, b in segments(valid, times, ids):
        if times[b - 1] - times[a] < min_bout_s:
            continue
        rate = 1 / np.median(np.diff(times[a:b]))
        smoothed = gaussian_filter1d(pelvis[a:b], rate * .25, axis=0)
        covariance = np.cov(smoothed.T)
        _, axes = np.linalg.eigh(covariance)
        axis = axes[:, -1]
        position = smoothed @ axis
        velocity = np.gradient(position, times[a:b])
        torso = points[a:b, [index['left_hip'], index['right_hip']]].mean(axis=1)
        scale = np.nanmedian(np.linalg.norm(points[a:b, index['left_heel']] - torso, axis=1))
        if not np.isfinite(scale) or scale < 5:
            continue
        moving = np.abs(velocity) > max(2, .025 * scale)
        signs = np.sign(velocity)
        split = np.r_[0, np.flatnonzero(signs[1:] != signs[:-1]) + 1, b - a]
        for c, d in zip(split[:-1], split[1:]):
            for e, f in segments(moving[c:d], times[a + c:a + d]):
                start, end = a + c + e, a + c + f
                if end - start < 3 or times[end - 1] - times[start] < min_bout_s:
                    continue
                direction = axis * signs[c + e]
                observed = pelvis[start:end]
                along = observed @ direction
                perpendicular = observed @ np.array([-direction[1], direction[0]])
                if np.ptp(along) < .15 * scale or np.ptp(perpendicular) > .65 * np.ptp(along):
                    continue
                bout_id = len(bouts)
                bouts.append(dict(bout=bout_id, start_frame=int(start), end_frame=int(end - 1),
                                  start_s=float(times[start]), end_s=float(times[end - 1]),
                                  axis_u=float(direction[0]), axis_v=float(direction[1])))
                for side in ('left', 'right'):
                    opposite = 'right' if side == 'left' else 'left'
                    heel = (points[start:end, index[f'{side}_heel']] - points[start:end, index[f'{opposite}_heel']]) @ direction
                    toe = (points[start:end, index[f'{side}_big_toe']] - pelvis[start:end]) @ direction
                    heel = gaussian_filter1d(heel, max(.5, rate * .04))
                    toe = gaussian_filter1d(toe, max(.5, rate * .04))
                    contacts, _ = find_peaks(heel, prominence=max(2, .05 * scale), distance=max(1, int(.55 * rate)))
                    for contact in contacts:
                        frame = start + int(contact)
                        events.append(dict(event='IC', side=side, frame=frame, time_s=float(times[frame]),
                                           bout=bout_id, reviewed=False, method='projected bilateral heel-separation maximum; kinematic contact proxy'))
                    for first, second in zip(contacts[:-1], contacts[1:]):
                        duration = times[start + second] - times[start + first]
                        if not .7 <= duration <= 2.5 or second - first < 4:
                            continue
                        minima, _ = find_peaks(-toe[first:second + 1], prominence=max(1, .01 * scale))
                        minima = [first + int(k) for k in minima if .15 <= (k / (second - first)) <= .85]
                        if not minima:
                            continue
                        off = min(minima, key=lambda k: toe[k])
                        frame = start + off
                        events.append(dict(event='TO', side=side, frame=frame, time_s=float(times[frame]),
                                           bout=bout_id, reviewed=False, method='projected toe minimum between same-side contacts'))
    return sorted(events, key=lambda event: (event['bout'], event['time_s'], event['event'])), bouts


def temporal_observations(events):
    observations = []
    for bout in sorted({event['bout'] for event in events}):
        local = sorted([event for event in events if event['bout'] == bout], key=lambda event: event['time_s'])
        contacts = [event for event in local if event['event'] == 'IC']
        for previous, contact in zip(contacts[:-1], contacts[1:]):
            delta = contact['time_s'] - previous['time_s']
            if previous['side'] != contact['side'] and .20 <= delta <= 1.5:
                observations.append(dict(measure='step time', side=contact['side'], value=delta,
                                         start_s=previous['time_s'], end_s=contact['time_s'], bout=bout,
                                         frame=contact['frame'], reviewed=previous['reviewed'] and contact['reviewed']))
        for side in ('left', 'right'):
            same = [event for event in contacts if event['side'] == side]
            for first, second in zip(same[:-1], same[1:]):
                delta = second['time_s'] - first['time_s']
                opposite = [event for event in contacts if event['side'] != side and first['time_s'] < event['time_s'] < second['time_s']]
                if not .7 <= delta <= 2.5 or len(opposite) != 1:
                    continue
                off = [event for event in local if event['event'] == 'TO' and event['side'] == side
                       and first['time_s'] < event['time_s'] < second['time_s']]
                base = dict(side=side, start_s=first['time_s'], end_s=second['time_s'], bout=bout,
                            frame=second['frame'], reviewed=first['reviewed'] and second['reviewed'] and opposite[0]['reviewed'])
                observations.append(dict(base, measure='stride time', value=delta))
                if len(off) == 1:
                    reviewed = base['reviewed'] and off[0]['reviewed']
                    observations.append(dict(base, measure='stance time', value=off[0]['time_s'] - first['time_s'],
                                             end_s=off[0]['time_s'], reviewed=reviewed))
                    observations.append(dict(base, measure='swing time', value=second['time_s'] - off[0]['time_s'],
                                             start_s=off[0]['time_s'], reviewed=reviewed))
        for contact in contacts:
            opposite = 'right' if contact['side'] == 'left' else 'left'
            earlier = [event for event in contacts if event['side'] == opposite and event['time_s'] < contact['time_s']]
            toeoffs = [event for event in local if event['event'] == 'TO' and event['side'] == opposite
                       and contact['time_s'] < event['time_s'] <= contact['time_s'] + .5]
            if not earlier or not toeoffs:
                continue
            first_off = toeoffs[0]
            intervening = [event for event in local if event['event'] == 'TO' and event['side'] == opposite
                           and earlier[-1]['time_s'] < event['time_s'] < contact['time_s']]
            if intervening:
                continue
            observations.append(dict(measure='double-support time', side=contact['side'],
                                     value=first_off['time_s'] - contact['time_s'], start_s=contact['time_s'],
                                     end_s=first_off['time_s'], bout=bout, frame=contact['frame'],
                                     reviewed=contact['reviewed'] and first_off['reviewed'] and earlier[-1]['reviewed']))
    return observations


def rise_events(points, times, ids, names):
    """Pair seated low nose points with the first standing-height extremum.

    A high point must reach the standing-height band, and both shoulders must
    rise with the nose. This avoids counting a seated head nod as chair rise.
    Initial low points can qualify; rising phases censored by a gap cannot.
    """
    if 'nose' not in names:
        return []
    height = -points[:, names.index('nose'), 1]
    if not all(name in names for name in ('left_shoulder', 'right_shoulder')):
        return []
    shoulders = -points[:, [names.index('left_shoulder'), names.index('right_shoulder')], 1].mean(axis=1)
    usable = np.isfinite(height) & np.isfinite(shoulders)
    if not np.any(usable):
        return []
    low_level, high_level = np.percentile(height[usable], [10, 90])
    excursion = high_level - low_level
    if excursion < 25:
        return []
    rises = []
    for a, b in segments(usable, times, ids):
        if times[b - 1] - times[a] < 1.0:
            continue
        rate = 1 / np.median(np.diff(times[a:b]))
        signal = gaussian_filter1d(height[a:b], max(.5, rate * .07))
        shoulder_signal = gaussian_filter1d(shoulders[a:b], max(.5, rate * .07))
        standing = signal >= low_level + .80 * excursion
        seated = signal <= low_level + .25 * excursion
        previous_high_end = 0
        for high_start, high_end in segments(standing, times[a:b]):
            if high_start == 0 or high_end - high_start < max(2, round(.12 * rate)):
                previous_high_end = high_end
                continue
            low_runs = segments(seated[previous_high_end:high_start], times[a + previous_high_end:a + high_start])
            if not low_runs:
                previous_high_end = high_end
                continue
            low_start, low_end = low_runs[-1]
            possible_low = np.arange(low_start + previous_high_end, low_end + previous_high_end)
            low = int(possible_low[-1])
            onset_level = low_level + .05 * excursion
            earlier = np.flatnonzero(signal[previous_high_end:low + 1] <= onset_level)
            if len(earlier):
                low = int(previous_high_end + earlier[-1])
            peaks, _ = find_peaks(signal[high_start:high_end])
            high = int(high_start + peaks[0]) if len(peaks) else high_start + int(np.argmax(signal[high_start:high_end]))
            previous_high_end = high_end
            duration = times[a + high] - times[a + low]
            gain = signal[high] - signal[low]
            shoulder_gain = shoulder_signal[high] - shoulder_signal[low]
            if .25 <= duration <= 5 and gain > .55 * excursion and shoulder_gain >= .20 * gain:
                knees = []
                for side in ['left', 'right']:
                    joints = [f'{side}_{joint}' for joint in ['hip', 'knee', 'ankle']]
                    if all(joint in names for joint in joints):
                        knees.append(angle(*(points[[a + low, a + high], names.index(joint)] for joint in joints)))
                posture = len(knees) == 2 and np.isfinite(knees).all() and np.mean(knees, axis=0)[0] < 135 and np.mean(knees, axis=0)[1] > 145
                rises.append(dict(start_frame=int(a + low), end_frame=int(a + high),
                                  start_s=float(times[a + low]), end_s=float(times[a + high]),
                                  duration_s=float(duration), nose_rise_px=float(gain), posture_verified=bool(posture)))
    return rises


def turn_intervals(points, times, ids, names):
    """Find complete shoulder-order reversals in a dedicated 360-turn clip.

    A width excursion away from the resting orientation and back supplies
    candidate boundaries only. It does not establish turn angle or direction.
    """
    if not all(name in names for name in ('left_shoulder', 'right_shoulder')):
        return []
    left, right = [points[:, names.index(name)] for name in ('left_shoulder', 'right_shoulder')]
    width = right[:, 0] - left[:, 0]
    turns = []
    for a, b in segments(np.isfinite(width), times, ids):
        if times[b - 1] - times[a] < 3:
            continue
        rate = 1 / np.median(np.diff(times[a:b]))
        signal = gaussian_filter1d(width[a:b], rate * .10)
        edge = max(3, int(.4 * rate))
        baseline = np.median(np.r_[signal[:edge], signal[-edge:]])
        if abs(baseline) < 10:
            continue
        departure = (baseline - signal) * np.sign(baseline)
        peaks, _ = find_peaks(departure, height=1.1 * abs(baseline), prominence=abs(baseline), distance=int(rate))
        for peak in peaks:
            before = np.flatnonzero(departure[:peak] < .18 * abs(baseline))
            after = np.flatnonzero(departure[peak:] < .18 * abs(baseline))
            if not len(before) or not len(after):
                continue
            start, end = int(before[-1]), int(peak + after[0])
            if .8 <= times[a + end] - times[a + start] <= 12:
                turns.append(dict(start_frame=a + start, end_frame=a + end, start_s=float(times[a + start]),
                                  end_s=float(times[a + end]), duration_s=float(times[a + end] - times[a + start]),
                                  direction='unresolved', reviewed=False))
    return turns


def normalize_cycles(signal, times, cycles, samples=101):
    waveforms = []
    for cycle in cycles:
        selected = (times >= cycle['start_s']) & (times <= cycle['end_s'])
        t, values = times[selected], signal[selected]
        if len(t) < 4 or not np.isfinite(values).all() or np.max(np.diff(t)) > 1.5 * np.median(np.diff(times)):
            continue
        phase = (t - cycle['start_s']) / (cycle['end_s'] - cycle['start_s'])
        waveforms.append(np.interp(np.linspace(0, 1, samples), phase, values))
    if not waveforms:
        return None
    waveforms = np.asarray(waveforms)
    return dict(phase=np.linspace(0, 100, samples), mean=waveforms.mean(axis=0),
                sd=waveforms.std(axis=0, ddof=1) if len(waveforms) >= 2 else np.full(samples, np.nan),
                n=len(waveforms))
