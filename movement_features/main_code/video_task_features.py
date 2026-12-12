"""Reviewable video turning placements and visible TUG component candidates."""

import numpy as np
from scipy.ndimage import gaussian_filter1d

from feature_math import angle, rise_events, segments


def turning_placements(points, times, ids, names, start_s, end_s):
    needed = ['left_heel', 'right_heel', 'left_big_toe', 'right_big_toe', 'left_hip', 'right_hip', 'left_shoulder', 'right_shoulder']
    if any(name not in names for name in needed):
        return [], False
    index = {name: names.index(name) for name in needed}
    valid = np.isfinite(points[:, list(index.values())]).all(axis=(1, 2)) & (ids >= 0)
    selected = np.flatnonzero((times >= start_s) & (times <= end_s))
    blocks = segments(valid, times, ids)
    block = next(((a, b) for a, b in blocks if len(selected) and a <= selected[0] and selected[-1] < b), None)
    if block is None:
        return [], False
    a, b = block
    if b - a < 6:
        return [], False
    fs = 1 / np.median(np.diff(times[a:b]))
    hips = points[a:b, [index['left_hip'], index['right_hip']]].mean(axis=1)
    shoulders = points[a:b, [index['left_shoulder'], index['right_shoulder']]].mean(axis=1)
    scale = float(np.median(np.linalg.norm(shoulders - hips, axis=1)))
    if scale < 10:
        return [], False
    events = []
    for side in ['left', 'right']:
        foot = gaussian_filter1d(points[a:b, [index[f'{side}_heel'], index[f'{side}_big_toe']]], max(0.5, 0.05 * fs), axis=0)
        center = foot.mean(axis=1)
        speed = np.linalg.norm(np.gradient(center, times[a:b], axis=0), axis=1)
        active = speed > max(5, 0.1 * scale)
        for first, last in segments(active, times[a:b]):
            if first == 0 or last >= b - a or not start_s <= times[a + last] <= end_s:
                continue
            duration = times[a + last] - times[a + first]
            displacement = np.linalg.norm(foot[last] - foot[first], axis=1)
            if 0.12 <= duration <= 2 and np.min(displacement) >= 0.04 * scale:
                events.append(dict(side=side, frame=a + last, time_s=float(times[a + last]), movement_start_s=float(times[a + first]), heel_displacement_px=float(displacement[0]), toe_displacement_px=float(displacement[1])))
    return sorted(events, key=lambda item: item['frame']), True


def tug_components(points, times, ids, names):
    needed = ['nose', 'left_hip', 'right_hip', 'left_shoulder', 'right_shoulder']
    if any(name not in names for name in needed):
        return []
    index = {name: names.index(name) for name in names}
    valid = np.isfinite(points[:, [index[name] for name in needed if name != 'nose']]).all(axis=(1, 2)) & (ids >= 0)
    components = []
    for a, b in segments(valid, times, ids):
        if b - a < 15 or times[b - 1] - times[a] < 2:
            continue
        p, t, track = points[a:b], times[a:b], ids[a:b]
        fs = 1 / np.median(np.diff(t))
        pelvis = p[:, [index['left_hip'], index['right_hip']]].mean(axis=1)
        shoulders = p[:, [index['left_shoulder'], index['right_shoulder']]].mean(axis=1)
        scale = float(np.median(np.linalg.norm(shoulders - pelvis, axis=1)))
        if scale < 10:
            continue
        rises = rise_events(p, t, track, names)
        lowers = rise_events(p[::-1], -t[::-1], track[::-1], names)
        lowers = [dict(start_frame=len(t) - 1 - item['end_frame'], end_frame=len(t) - 1 - item['start_frame'], start_s=-item['end_s'], end_s=-item['start_s']) for item in lowers]
        for kind, candidates in [('chair_rise', rises), ('sit', lowers)]:
            for item in candidates:
                knee_angles = []
                seated_context = []
                edge = max(3, round(.4 * fs))
                for side in ['left', 'right']:
                    joints = [f'{side}_{joint}' for joint in ['hip', 'knee', 'ankle']]
                    if all(joint in index for joint in joints):
                        values = angle(*(p[:, index[joint]] for joint in joints))
                        knee_angles.append(values[[item['start_frame'], item['end_frame']]])
                        seated_context.append(values[:edge] if kind == 'chair_rise' else values[-edge:])
                if not knee_angles or not np.isfinite(knee_angles).all():
                    continue
                initial, final = np.mean(knee_angles, axis=0)
                seated, standing = (initial, final) if kind == 'chair_rise' else (final, initial)
                torso = np.linalg.norm(shoulders - pelvis, axis=1)
                first, last = item['start_frame'], item['end_frame']
                scale_change = max(torso[first], torso[last]) / max(1, min(torso[first], torso[last]))
                context = pelvis[:edge] if kind == 'chair_rise' else pelvis[-edge:]
                stationary = np.max(np.linalg.norm(context - np.median(context, axis=0), axis=1)) < .1 * scale
                seated_boundary = len(seated_context) == 2 and np.isfinite(seated_context).all() and np.percentile(seated_context, 90) < 135
                if seated < 135 and standing > 145 and scale_change <= 1.2 and stationary and seated_boundary:
                    components.append(dict(component=kind, start_s=float(item['start_s']), end_s=float(item['end_s']), method='Nose/shoulder elevation with seated-to-standing projected knee-angle corroboration', reviewed=False))
                    break
        smoothed = gaussian_filter1d(pelvis, max(0.5, 0.2 * fs), axis=0)
        _, axes = np.linalg.eigh(np.cov(smoothed.T))
        position = smoothed @ axes[:, -1]
        reference = (position[0] + position[-1]) / 2
        peak = int(np.argmax(np.abs(position - reference)))
        direction = np.sign(position[peak] - reference)
        velocity = np.gradient(position, t) * direction
        threshold = max(2, 0.15 * np.percentile(np.abs(velocity), 90))
        before = np.flatnonzero((np.arange(len(t)) < peak) & (velocity > threshold))
        after = np.flatnonzero((np.arange(len(t)) > peak) & (velocity < -threshold))
        if not len(before) or not len(after):
            continue
        start, end = int(before[-1]), int(after[0])
        outbound = abs(position[peak] - position[0])
        returning = abs(position[peak] - position[-1])
        if min(outbound, returning) < scale or not 0.2 <= t[end] - t[start] <= 6:
            continue
        far_turn = dict(component='pelvis_reversal_window', start_s=float(t[start]), end_s=float(t[end]), method='Smoothed pelvis principal-axis reversal; full 180-degree rotation boundaries are unresolved', reviewed=False)
        components.append(far_turn)
        rise = next((item for item in components if item['component'] == 'chair_rise' and t[0] <= item['end_s'] < far_turn['start_s']), None)
        sit = next((item for item in components if item['component'] == 'sit' and far_turn['end_s'] < item['start_s'] <= t[-1]), None)
        if rise:
            components.append(dict(component='outward_walk', start_s=rise['end_s'], end_s=far_turn['start_s'], method='Visible chair-rise end to projected far-turn start within one continuous source-ID segment', reviewed=False))
        if sit:
            components.append(dict(component='return_walk', start_s=far_turn['end_s'], end_s=sit['start_s'], method='Projected far-turn end to visible lowering onset within one continuous source-ID segment', reviewed=False))
    return sorted(components, key=lambda item: item['start_s'])
