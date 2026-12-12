"""Video-only swing recovery for the image-vertical toe excursion proxy."""

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

from feature_math import segments, temporal_observations, walking_events


SETTINGS = dict(min_bout_s=.7, swing_limits_s=[.15, 1.25], opposite_contact_lag_s=[0, .25], min_forward_toe_travel_scale=.05, min_samples=3, middle_fraction=[.25, .75])


def short_bout_swings(points, times, ids, names, intervals=None):
    events, bouts = walking_events(points, times, ids, names, intervals, min_bout_s=SETTINGS['min_bout_s'])
    complete = [item for item in temporal_observations(events) if item['measure'] == 'swing time']
    isolated = []
    lookup = {name: i for i, name in enumerate(names)}
    for bout in bouts:
        a, b = bout['start_frame'], bout['end_frame'] + 1
        pelvis = points[a:b, [lookup['left_hip'], lookup['right_hip']]].mean(axis=1)
        direction = np.array([bout['axis_u'], bout['axis_v']])
        scale = np.median(np.linalg.norm(points[a:b, lookup['left_heel']] - pelvis, axis=1))
        rate = 1 / np.median(np.diff(times[a:b]))
        contacts = [event for event in events if event['bout'] == bout['bout'] and event['event'] == 'IC']
        for side in ('left', 'right'):
            toe = points[a:b, lookup[f'{side}_big_toe']]
            relative = gaussian_filter1d((toe - pelvis) @ direction, max(.5, rate * .04))
            minima, _ = find_peaks(-relative, prominence=max(1, .01 * scale))
            for contact in [event for event in contacts if event['side'] == side]:
                eligible = [a + int(k) for k in minima if SETTINGS['swing_limits_s'][0] <= contact['time_s'] - times[a + int(k)] <= SETTINGS['swing_limits_s'][1]]
                if not eligible:
                    continue
                off = max(eligible)
                intervening = [event for event in contacts if event['side'] == side and times[off] < event['time_s'] < contact['time_s']]
                opposite = [event for event in contacts if event['side'] != side and SETTINGS['opposite_contact_lag_s'][0] <= times[off] - event['time_s'] <= SETTINGS['opposite_contact_lag_s'][1]]
                travel = float((points[contact['frame'], lookup[f'{side}_big_toe']] - points[off, lookup[f'{side}_big_toe']]) @ direction)
                if intervening or not opposite or travel < max(2, SETTINGS['min_forward_toe_travel_scale'] * scale):
                    continue
                isolated.append(dict(measure='swing time', side=side, value=float(contact['time_s'] - times[off]), start_s=float(times[off]), end_s=contact['time_s'], bout=bout['bout'], frame=contact['frame'], reviewed=False, toe_forward_travel_px=travel))
    return complete, isolated


def toe_excursions(toe, times, ids, interpolated, swings):
    rows = []
    continuity = np.full(len(times), -1, int)
    for label, (a, b) in enumerate(segments(ids >= 0, times, ids)):
        continuity[a:b] = label
    for swing in swings:
        start, end = swing['start_s'], swing['end_s']
        duration = end - start
        middle_start, middle_end = [start + fraction * duration for fraction in SETTINGS['middle_fraction']]
        whole = np.flatnonzero((times >= start) & (times <= end))
        middle = np.flatnonzero((times >= middle_start) & (times <= middle_end))
        finite = np.isfinite(toe[middle]).all(axis=1)
        reason = ''
        if duration <= 0 or not len(whole) or start < times[0] or end > times[-1]:
            reason = 'swing_outside_pose_extent'
        elif continuity[whole[0]] < 0 or np.any(continuity[whole] != continuity[whole[0]]):
            reason = 'identity_or_timestamp_gap'
        elif len(middle) < SETTINGS['min_samples'] or finite.sum() < SETTINGS['min_samples']:
            reason = 'fewer_than_three_finite_mid_swing_samples'
        elif not finite.all():
            reason = 'missing_mid_swing_toe_samples'
        value = float(np.ptp(toe[middle, 1])) if not reason else None
        rows.append(dict(side=swing['side'], start_s=start, end_s=end, middle_start_s=middle_start, middle_end_s=middle_end, bout=swing['bout'], frame=swing['frame'], n_samples=len(middle), n_finite_samples=int(finite.sum()), interpolated_fraction=float(np.mean(interpolated[middle])) if len(middle) else None, value=value, unit='px', accepted=not bool(reason), rejection_reason=reason, toe_forward_travel_px=swing.get('toe_forward_travel_px')))
    return rows
