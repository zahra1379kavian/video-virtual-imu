#!/usr/bin/env python3
"""Extract the categories in movement_feature.md from video poses and clinical records.

Example: .venv/bin/python movement_features/main_code/extract_movement_features.py --subjects 03
Outputs: Extracted_features/video/Sub003/{01_*.csv,...,frames/,details/}
Add --html-report to also create report.html.
Distances remain image projections unless reviewed floor calibration is supplied.
See README.rst for the annotation format, statuses and interpretation limits.
"""

import argparse
import csv
import hashlib
import html
import json
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import h5py
import numpy as np
from scipy.signal import butter, sosfiltfilt

from feature_math import angle, normalize_cycles, path_summary, rise_events, segments
from feature_math import statistics, temporal_observations, trunk_angle, turn_intervals, walking_events
from frame_visualization import annotate_frame, plot_signals
from clinical_features import read_anthropometry, read_clinical
from feature_paths import DEFAULT_DATA, VIDEO_OUTPUT
from balance_math import SWAY_METHOD, SWAY_PARAMETERS, SWAY_PUBLICATION, sway_shape
from sway_extraction import analyze_video_sway
from sway_math import SWAY_SETTINGS
from video_task_features import tug_components, turning_placements
from toe_proxy import SETTINGS as TOE_PROXY_SETTINGS, short_bout_swings, toe_excursions
from muscle_features import DEFAULT_CONFIG, TIMING_PUBLICATION, VIDEO_PUBLICATION, chair_height, chair_height_sensitivity, five_rise_power, measurement_config, merge_anthropometry, video_five_rise_interval, video_rise_power


PROJECT = Path(__file__).resolve().parents[2]
TASKS = ['walking', 'sway_open', 'sway_close', 'sit_to_stand', '360_turn', 'tug']
FIELDS = ['subject', 'category', 'metric', 'measure', 'task', 'channel', 'side', 'window', 'value', 'unit',
          'n', 'sample_sd', 'cv_percent', 'status', 'coverage', 'interpolated_fraction',
          'start_s', 'end_s', 'boundary_uncertainty_s', 'frame_index', 'frame_time_s', 'frame_example', 'details_file',
          'landmarks', 'method', 'notes', 'pose_review_status', 'source_pose', 'source_video',
          'definition', 'requirements', 'publication', 'modality', 'source_clinical', 'source_field', 'source_page', 'source_status']
FIELDS += ['sensitivity_lower', 'sensitivity_upper', 'analysis_scope']
FIELDS += ['sway_feature_id', 'sway_feature', 'signal_domain', 'signal_source']
GAIT_LANDMARKS = ['left_hip', 'right_hip', 'left_heel', 'right_heel', 'left_big_toe', 'right_big_toe']
TRUNK_LANDMARKS = ['left_hip', 'right_hip', 'left_shoulder', 'right_shoulder']
POSE_LIMIT = 'Pose usability is a heuristic; physical visibility, left/right assignment and accuracy require review.'
EVENT_LIMIT = 'Projected kinematic event candidates require video review; view geometry may bias event times.'


def slug(value):
    return re.sub(r'[^a-z0-9]+', '_', value.lower()).strip('_')


def plain(value):
    return value.replace('**', '').replace('`', '').strip()


def read_catalog(path):
    catalog, category = {}, None
    for line in path.read_text().splitlines():
        match = re.match(r'## (\d+)\. (.+)', line)
        if match:
            category = int(match[1])
            catalog[category] = dict(title=match[2], metrics={})
        elif line.startswith('## '):
            category = None
        elif category is not None and line.startswith('|'):
            cells = [cell.strip() for cell in line.strip('|').split('|')]
            if len(cells) == 4 and cells[0] != 'Original metric' and not cells[0].startswith('---'):
                catalog[category]['metrics'][plain(cells[0])] = dict(definition=cells[1], requirements=cells[2], publication=cells[3])
    if len(catalog) < 16 or sorted(catalog) != list(range(1, len(catalog) + 1)) or any(not entry['metrics'] for entry in catalog.values()):
        raise ValueError('movement_feature.md must contain consecutive numbered categories and metric tables, including the original 16.')
    return catalog


def write_csv(path, rows, fields=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    if fields is None:
        fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: cell(row.get(key)) for key in fields})


def cell(value):
    if value is None:
        return ''
    if isinstance(value, (float, np.floating)):
        return format(float(value), '.9g') if np.isfinite(value) else ''
    if isinstance(value, (int, np.integer)):
        return int(value)
    return value


def load_clip(folder):
    metadata = json.loads((folder / 'metadata.json').read_text())
    qc = json.loads((folder / 'qc.json').read_text())
    if qc.get('review_status') == 'reviewed':
        metadata.setdefault('participant_selection', {})['review_status'] = 'reviewed'
    with h5py.File(folder / 'pose_clean.h5') as handle:
        names = json.loads(handle.attrs['keypoint_names'])
        times = handle['timestamps'][:]
        ids = handle['track_id'][:]
        # Faces and fingers are not inputs to any currently implemented measure.
        keep = [i for i, name in enumerate(names) if not name.startswith('face-') and 'finger' not in name
                and 'thumb' not in name and 'hand_root' not in name and 'pinky' not in name]
        points = handle['keypoints/clean_xy'][:, keep].astype(float)
        interpolated = handle['flags/interpolated'][:, keep]
        names = [names[i] for i in keep]
    if len(times) < 2 or not np.isfinite(times).all() or not np.all(np.diff(times) > 0):
        raise ValueError(f'Pose timestamps must be finite and strictly increasing: {folder}')
    if points.shape != (len(times), len(names), 2) or len(ids) != len(times):
        raise ValueError(f'Inconsistent pose dimensions: {folder}')
    points[ids < 0] = np.nan
    return dict(folder=folder, task=folder.name, channel=folder.parent.name, metadata=metadata,
                points=points, times=times, ids=ids, names=names, interpolated=interpolated,
                lookup={name: i for i, name in enumerate(names)})


def point(clip, name):
    index = clip['lookup'].get(name)
    return clip['points'][:, index] if index is not None else np.full((len(clip['times']), 2), np.nan)


def center(clip, left, right):
    return (point(clip, left) + point(clip, right)) / 2


def quality(clip, landmarks, start=None, end=None):
    selected = np.ones(len(clip['times']), dtype=bool)
    if start is not None:
        selected &= clip['times'] >= start
    if end is not None:
        selected &= clip['times'] <= end
    indexes = [clip['lookup'][name] for name in landmarks if name in clip['lookup']]
    if not landmarks or len(indexes) != len(landmarks) or not np.any(selected):
        return 0.0, 0.0
    values = clip['points'][selected][:, indexes]
    valid = np.isfinite(values).all(axis=(1, 2))
    interpolation = clip['interpolated'][selected][:, indexes]
    return float(valid.mean()), float(interpolation.mean())


class Results:
    def __init__(self, subject, catalog, output):
        self.subject, self.catalog, self.output = subject, catalog, output
        self.rows, self.cards, self.clips = [], {}, []

    def add(self, category, metric, measure, value=None, unit='', clip=None, landmarks=(), **extra):
        spec = self.catalog[category]['metrics'][metric]
        row = dict(subject=self.subject, category=f'{category:02d}. {self.catalog[category]["title"]}',
                   metric=metric, measure=measure, value=value, unit=unit, status='unavailable',
                   landmarks='; '.join(landmarks), **spec)
        if clip is not None:
            coverage, interpolation = quality(clip, landmarks, extra.get('start_s'), extra.get('end_s'))
            row.update(task=clip['task'], channel=clip['channel'], coverage=coverage, modality='video_pose',
                       interpolated_fraction=interpolation, source_pose=str(clip['folder'] / 'pose_clean.h5'),
                       source_video=clip['metadata']['source_video'],
                       pose_review_status=clip['metadata'].get('participant_selection', {}).get('review_status', 'unknown'))
        row.update(extra)
        self.rows.append(row)
        return row

    def summary(self, category, metric, measure, values, unit, clip, landmarks, status='projected_2d', **extra):
        stats = statistics(values)
        cv = stats['cv'] if extra.pop('include_cv', False) else None
        if stats['n']:
            return self.add(category, metric, measure, stats['mean'], unit, clip, landmarks,
                            n=stats['n'], sample_sd=stats['sd'], cv_percent=cv, status=status, **extra)

    def card(self, key, clip, title, landmarks, rows, frame=None, overlays=None):
        rows = [row for row in rows if row is not None and row.get('value') is not None]
        if not rows:
            return
        valid = np.ones(len(clip['times']), dtype=bool)
        for name in landmarks:
            valid &= np.isfinite(point(clip, name)).all(axis=1)
        candidates = np.flatnonzero(valid)
        if not len(candidates):
            return
        if frame is None:
            frame = int(candidates[len(candidates) // 2])
        elif not valid[frame]:
            frame = int(candidates[np.argmin(np.abs(candidates - frame))])
        filename = f'frames/{clip["channel"]}_{clip["task"]}_{key}.jpg'
        self.cards[filename] = dict(clip=clip, title=title, landmarks=list(landmarks), rows=rows,
                                    frame=frame, overlays=overlays or {})
        for row in rows:
            row.update(frame_example=filename, frame_index=frame, frame_time_s=float(clip['times'][frame]))


def analyze_trunk(results, clip, config):
    pelvis = center(clip, 'left_hip', 'right_hip')
    shoulders = center(clip, 'left_shoulder', 'right_shoulder')
    vertical = config.get('image_vertical', [0, -1])
    clip['image_vertical'] = vertical
    theta = trunk_angle(pelvis, shoulders, vertical)
    method = 'acos(torso dot image-up / torso length); image-up vector=' + str(vertical)
    notes = 'Image-plane torso inclination; camera tilt and perspective are unresolved. ' + POSE_LIMIT
    rows = []
    rows.append(results.summary(5, 'trunk inclination', 'mean projected torso inclination', theta, 'degree', clip,
                                TRUNK_LANDMARKS, method=method, notes=notes))
    valid = np.flatnonzero(np.isfinite(theta))
    if len(valid):
        rows.append(results.add(5, 'trunk inclination', 'maximum projected torso inclination', float(np.max(theta[valid])),
                                'degree', clip, TRUNK_LANDMARKS, n=len(valid), status='projected_2d', method=method, notes=notes))
    excursions = [np.ptp(theta[a:b]) for a, b in segments(np.isfinite(theta), clip['times'], clip['ids'])
                  if clip['times'][b - 1] - clip['times'][a] >= 1]
    rows.append(results.summary(5, 'Trunk sway', 'mean image-plane excursion over continuous visible bouts', excursions,
                                'degree', clip, TRUNK_LANDMARKS, method='max(image inclination)-min(image inclination) per continuous bout',
                                notes='One image plane; no reconstructed roll/pitch. Bouts may include turns or transitions. ' + POSE_LIMIT))
    results.card('trunk', clip, 'Trunk movement: hip midpoint to shoulder midpoint', TRUNK_LANDMARKS, rows,
                 frame=int(valid[np.argmax(theta[valid])]) if len(valid) else None, overlays={'torso': True})
    return theta


def analyze_sway(results, clip, config):
    if not clip['task'].startswith('sway_'):
        return
    pelvis = center(clip, 'left_hip', 'right_hip')
    window = config.get('scored_interval_s')
    if window is not None:
        bounds = np.asarray(window, float)
        clip_end = clip['times'][-1] + np.median(np.diff(clip['times']))
        if bounds.shape != (2,) or not np.isfinite(bounds).all() or not clip['times'][0] <= bounds[0] < bounds[1] <= clip_end + 1e-6:
            raise ValueError(f'Invalid sway scored_interval_s for {clip["channel"]}/{clip["task"]}: {window}')
        pelvis = pelvis.copy()
        pelvis[(clip['times'] < window[0]) | (clip['times'] > window[1])] = np.nan
    summary = path_summary(pelvis, clip['times'], clip['ids'])
    if summary is None:
        analyze_video_sway(results, clip, config)
        return
    rows = []
    notes = 'Hip-midpoint image sway proxy, not whole-body CoM or AP/ML ground sway. ' + (
        'Only the supplied scored interval was used. ' if window else 'Whole available clip; protocol scoring boundaries are not verified. ')
    for key, label, unit in [('rms_u', 'pelvis sway RMS image horizontal', 'px'), ('rms_v', 'pelvis sway RMS image vertical', 'px'),
                              ('path_length', 'pelvis sway observed path length', 'px'), ('mean_speed', 'pelvis sway mean image speed', 'px/s')]:
        if summary[key] is not None:
            feature_id = {'rms_u': '2', 'rms_v': '2', 'path_length': '14', 'mean_speed': '15;24'}[key]
            rows.append(results.add(4, 'Postural sway', label, summary[key], unit, clip, ['left_hip', 'right_hip'], sway_feature_id=feature_id, signal_domain='displacement', signal_source='pelvis_image',
                                    n=summary['n'], status='proxy_2d', method='RMS around mean; path sums only adjacent points within one source ID',
                                    notes=notes + POSE_LIMIT, start_s=window[0] if window else float(clip['times'][0]),
                                    end_s=window[1] if window else float(clip['times'][-1])))
    for number, (a, b) in enumerate(segments(np.isfinite(pelvis).all(axis=1), clip['times'], clip['ids']), 1):
        times = clip['times'][a:b]
        if len(times) < 32 or times[-1] - times[0] < 2:
            continue
        fs = 1 / np.median(np.diff(times))
        if fs <= 7:
            continue
        values = sosfiltfilt(butter(4, 3.5, fs=fs, output='sos'), pelvis[a:b], axis=0)
        for feature, value, unit in sway_shape(times, values, ['image_u', 'image_v'], 'px^2'):
            metric = 'Sway sample entropy' if 'entropy' in feature else 'Sway covariance and 95% ellipse'
            metadata = dict(n=b - a, start_s=float(times[0]), end_s=float(times[-1]))
            if 'entropy' in feature:
                count = min(SWAY_PARAMETERS['entropy_min_samples'], int(np.floor((times[-1] - times[0]) * 10 + 1e-8)) + 1)
                metadata.update(n=count, end_s=float(times[0] + (count - 1) / 10))
            results.add(4, metric, f'pelvis {feature}', value, unit, clip, ['left_hip', 'right_hip'], sway_feature_id='43' if 'entropy' in feature else '17' if 'ellipse' in feature else '', signal_domain='displacement', signal_source='pelvis_image', status='proxy_2d' if value is not None else 'unavailable', method='Pelvis image coordinates, 3.5 Hz Butterworth per continuous source-ID segment; ' + SWAY_METHOD, notes=notes + ' Data-spread ellipse, not a confidence interval for the mean. Entropy stays blank for <20 s, constant signals or no matching template pairs. ' + POSE_LIMIT, publication=SWAY_PUBLICATION, **metadata)
    analyze_video_sway(results, clip, config)
    results.card('sway', clip, 'Postural sway proxy: left and right hip midpoint', ['left_hip', 'right_hip'], rows,
                 overlays={'pelvis_path': pelvis})


def analyze_joints(results, clip, observations, config):
    signals = {}
    rows = []
    for side in ('left', 'right'):
        hip, knee, ankle, toe = [point(clip, f'{side}_{joint}') for joint in ('hip', 'knee', 'ankle', 'big_toe')]
        waveforms = {'knee': 180 - angle(hip, knee, ankle), 'ankle': 90 - angle(knee, ankle, toe),
                     'hip': np.degrees(np.arctan2(knee[:, 0] - hip[:, 0], knee[:, 1] - hip[:, 1]))}
        required = {'hip': [f'{side}_hip', f'{side}_knee'], 'knee': [f'{side}_hip', f'{side}_knee', f'{side}_ankle'],
                    'ankle': [f'{side}_knee', f'{side}_ankle', f'{side}_big_toe']}
        formulas = {'hip': 'atan2(image knee_u-hip_u, knee_v-hip_v)', 'knee': '180-acos((hip-knee) dot (ankle-knee)/(lengths))',
                    'ankle': '90-acos((knee-ankle) dot (big_toe-ankle)/(lengths))'}
        for joint, signal in waveforms.items():
            signals[f'{side}_{joint}_degree'] = signal
            landmarks = required[joint]
            notes = 'Image-plane convention; these are not anatomical 3D or validated sagittal angles. ' + POSE_LIMIT
            if joint == 'ankle':
                notes += ' Foot axis is ankle-to-big-toe; ankle centre/neutral convention is approximate.'
            row = results.summary(9, 'joint angles', f'mean projected {joint} angle over available clip', signal, 'degree', clip,
                                  landmarks, side=side, method=formulas[joint], notes=notes)
            rows.append(row)
            if joint == 'ankle':
                rows.append(results.summary(9, 'Ankle/foot motion', 'projected ankle-angle waveform mean; waveform in details', signal,
                                            'degree', clip, landmarks, side=side, method=formulas[joint], notes=notes))
            cycles = [item for item in observations if item['measure'] == 'stride time' and item['side'] == side]
            ranges = []
            for cycle in cycles:
                selected = (clip['times'] >= cycle['start_s']) & (clip['times'] <= cycle['end_s'])
                values = signal[selected]
                if len(values) >= 4 and np.isfinite(values).all():
                    ranges.append(float(np.ptp(values)))
            phase = 'complete candidate strides'
            if not cycles and clip['task'] != 'walking':
                ranges = [float(np.ptp(signal[a:b])) for a, b in segments(np.isfinite(signal), clip['times'], clip['ids'])
                          if clip['times'][b - 1] - clip['times'][a] >= 1]
                phase = 'continuous visible clip bouts'
            rows.append(results.summary(9, 'joint ROM', f'mean projected {joint} ROM over {phase}', ranges, 'degree', clip,
                                        landmarks, side=side, method='max(angle)-min(angle) per declared bout/cycle', notes=notes))
            if joint == 'ankle':
                rows.append(results.summary(9, 'ankle ROM', f'projected ankle ROM over {phase}', ranges, 'degree', clip,
                                            landmarks, side=side, method='max(angle)-min(angle)', notes=notes))
            normalized = normalize_cycles(signal, clip['times'], cycles)
            if normalized is not None:
                filename = f'details/{clip["channel"]}_{clip["task"]}_{side}_{joint}_normalized.csv'
                write_csv(results.output / filename, [dict(phase_percent=p, mean_degree=m, sample_sd_degree=s, n_cycles=normalized['n'])
                          for p, m, s in zip(normalized['phase'], normalized['mean'], normalized['sd'])])
                rows.append(results.add(9, 'lower-limb joint kinematics', f'{joint} mean waveform on 0-100% stride grid',
                                        float(np.mean(normalized['mean'])), 'degree', clip, landmarks, side=side, n=normalized['n'],
                                        status='projected_2d', details_file=filename, method='Normalize same-foot IC-to-IC cycles; 101 phase points',
                                        notes='Candidate gait events; missing-angle cycles are excluded. Scalar is waveform mean. ' + notes))
    landmarks = [f'{side}_{joint}' for side in ('left', 'right') for joint in ('hip', 'knee', 'ankle', 'big_toe')]
    results.card('joints', clip, 'Joint angles: hip, knee, ankle and toe segments', landmarks, rows[:6], overlays={'joints': True})
    return signals


def reviewed_events(clip, config):
    events = []
    for item in config.get('events', []):
        frame = int(item['frame']) if 'frame' in item else int(np.argmin(abs(clip['times'] - item['time_s'])))
        if not 0 <= frame < len(clip['times']) or item['event'] not in ('IC', 'TO') or item['side'] not in ('left', 'right'):
            raise ValueError(f'Invalid event annotation for {clip["channel"]}/{clip["task"]}: {item}')
        events.append(dict(event=item['event'], side=item['side'], frame=frame, time_s=float(clip['times'][frame]),
                           bout=int(item.get('bout', 0)), reviewed=bool(item.get('reviewed', False)), method='supplied video event annotation'))
    # Prevent supplied bout labels from joining missing frames, IDs or turns.
    landmarks = GAIT_LANDMARKS
    valid = np.ones(len(clip['times']), dtype=bool)
    for name in landmarks:
        valid &= np.isfinite(point(clip, name)).all(axis=1)
    continuity = np.full(len(clip['times']), -1, dtype=int)
    for label, (a, b) in enumerate(segments(valid, clip['times'], clip['ids'])):
        continuity[a:b] = label
    labels = {}
    kept = []
    for event in events:
        if continuity[event['frame']] < 0:
            continue
        key = event['bout'], int(continuity[event['frame']])
        event['bout'] = labels.setdefault(key, len(labels))
        kept.append(event)
    return kept


def analyze_gait(results, clip, config):
    if clip['task'] != 'walking':
        return [], [], []
    if 'events' in config:
        events, bouts = reviewed_events(clip, config), []
    else:
        events, bouts = walking_events(clip['points'], clip['times'], clip['ids'], clip['names'], config.get('walking_intervals_s'))
    observations = temporal_observations(events)
    stem = f'details/{clip["channel"]}_{clip["task"]}'
    write_csv(results.output / f'{stem}_events.csv', events, ['event', 'side', 'frame', 'time_s', 'bout', 'reviewed', 'method'])
    write_csv(results.output / f'{stem}_bouts.csv', bouts,
              ['bout', 'start_frame', 'end_frame', 'start_s', 'end_s', 'axis_u', 'axis_v'])
    write_csv(results.output / f'{stem}_observations.csv', observations,
              ['measure', 'side', 'value', 'start_s', 'end_s', 'bout', 'frame', 'reviewed'])
    rows = []
    for metric in ('step time', 'stride time', 'stance time', 'swing time', 'double-support time'):
        for side in ('left', 'right'):
            values = [item for item in observations if item['measure'] == metric and item['side'] == side]
            if not values:
                continue
            stats = statistics([item['value'] for item in values])
            status = 'reviewed_event_estimate' if all(item['reviewed'] for item in values) else 'event_estimate_needs_review'
            notes = EVENT_LIMIT + ' ' + POSE_LIMIT
            if metric == 'double-support time':
                notes += ' Reports a single transition, attributed to the contacting foot, not the two-transition stride total.'
            rows.append(results.add(1, metric, f'mean {metric}', stats['mean'], 's', clip, GAIT_LANDMARKS,
                                    side=side, n=stats['n'], sample_sd=stats['sd'], cv_percent=stats['cv'], status=status,
                                    start_s=min(item['start_s'] for item in values), end_s=max(item['end_s'] for item in values),
                                    details_file=f'{stem}_observations.csv', method='Timestamp differences within uninterrupted projected walking bouts', notes=notes))
            variability_metric = {'step time': 'Step-time variability', 'stride time': 'stride-time variability'}.get(metric, 'temporal gait variability')
            if stats['sd'] is not None:
                results.add(2, variability_metric, f'{metric} sample SD', stats['sd'], 's', clip, GAIT_LANDMARKS,
                            side=side, n=stats['n'], status=status, method='sample SD with ddof=1; calculated by side', notes=notes,
                            details_file=f'{stem}_observations.csv')
            if stats['cv'] is not None:
                results.add(2, variability_metric, f'{metric} CV', stats['cv'], '%', clip, GAIT_LANDMARKS,
                            side=side, n=stats['n'], status=status, method='100 * sample SD / positive mean; calculated by side', notes=notes,
                            details_file=f'{stem}_observations.csv')
    step_times = [item for item in observations if item['measure'] == 'step time']
    if step_times:
        rows.append(results.add(1, 'cadence', 'cadence over observed projected walking bouts', 60 / np.mean([item['value'] for item in step_times]),
                                'steps/min', clip, GAIT_LANDMARKS, n=len(step_times), status='event_estimate_needs_review',
                                details_file=f'{stem}_observations.csv', method='60/mean(opposite-foot step time); both sides combined after side summaries',
                                notes='No contact interval spans a gap, source-ID change or bout boundary. ' + EVENT_LIMIT))
    for metric in ('stance time', 'swing time'):
        left = [item['value'] for item in observations if item['measure'] == metric and item['side'] == 'left']
        right = [item['value'] for item in observations if item['measure'] == metric and item['side'] == 'right']
        if left and right and np.mean(left) > 1e-8 and np.mean(right) > 1e-8:
            ratio = float(np.mean(right) / np.mean(left))
            results.add(3, 'stance/swing-time asymmetry', f'{metric} right/left ratio', ratio, 'ratio', clip, GAIT_LANDMARKS,
                        side='right/left', n=len(left) + len(right), status='event_estimate_needs_review',
                        method='mean(R)/mean(L); symmetric at 1', notes=f'L n={len(left)}; R n={len(right)}. ' + EVENT_LIMIT)
            if metric == 'swing time':
                results.add(3, 'Gait asymmetry', 'swing-time gait asymmetry', 100 * abs(np.log(ratio)), 'scaled index', clip,
                            GAIT_LANDMARKS, side='bilateral', n=len(left) + len(right), status='event_estimate_needs_review',
                            method='100*abs(ln(mean(swing_R)/mean(swing_L))); symmetric at 0',
                            notes=f'L n={len(left)}; R n={len(right)}. ' + EVENT_LIMIT)
    if rows:
        contact = next((event for event in events if event['event'] == 'IC'), None)
        results.card('gait', clip, 'Walking timing: heel/toe motion relative to pelvis', GAIT_LANDMARKS, rows,
                     frame=contact['frame'] if contact else None, overlays={'feet': True, 'events': events})
        for row in results.rows:
            if row.get('channel') == clip['channel'] and row['category'].startswith(('02.', '03.')) and row.get('value') is not None:
                row.update(frame_example=f'frames/{clip["channel"]}_{clip["task"]}_gait.jpg')
    analyze_placements(results, clip, events, observations, bouts, config)
    return events, bouts, observations


def floor_points(points, calibration):
    matrix = np.asarray(calibration['homography_image_to_ap_ml_m'], dtype=float)
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all() or abs(np.linalg.det(matrix)) < 1e-12:
        raise ValueError('Floor homography must be a finite, invertible 3x3 matrix mapping image pixels to AP/ML metres.')
    homogeneous = np.column_stack([points, np.ones(len(points))]) @ matrix.T
    mapped = np.full((len(points), 2), np.nan)
    np.divide(homogeneous[:, :2], homogeneous[:, 2, None], out=mapped, where=np.abs(homogeneous[:, 2, None]) > 1e-12)
    return mapped


def analyze_placements(results, clip, events, observations, bouts, config):
    if not events:
        return
    calibration = config.get('floor_calibration')
    calibrated = bool(calibration and calibration.get('reviewed'))
    feet = {side: point(clip, f'{side}_heel') for side in ('left', 'right')}
    if calibrated:
        feet = {side: floor_points(values, calibration) for side, values in feet.items()}
    axes = {bout['bout']: np.array([bout['axis_u'], bout['axis_v']]) for bout in bouts}
    unit = 'm' if calibrated else 'px'
    status = 'calibrated_event_estimate' if calibrated else 'proxy_2d'
    spatial = []
    contacts = [event for event in events if event['event'] == 'IC']
    for bout in sorted({event['bout'] for event in contacts}):
        local = sorted([event for event in contacts if event['bout'] == bout], key=lambda event: event['time_s'])
        if calibrated:
            displacement = np.array([feet[event['side']][event['frame']] for event in local])
            valid = np.isfinite(displacement).all(axis=1)
            direction = np.sign(displacement[valid][-1, 0] - displacement[valid][0, 0]) if valid.sum() >= 2 else 0
            axis = np.array([direction, 0.0])
        else:
            axis = axes.get(bout)
            if axis is None:
                continue
        perpendicular = np.array([-axis[1], axis[0]])
        for previous, contact in zip(local[:-1], local[1:]):
            if previous['side'] == contact['side'] or not .20 <= contact['time_s'] - previous['time_s'] <= 1.5:
                continue
            side, frame = contact['side'], contact['frame']
            opposite = 'right' if side == 'left' else 'left'
            vector = feet[side][frame] - feet[opposite][frame]
            if not np.isfinite(vector).all() or not np.linalg.norm(axis):
                continue
            spatial.append(dict(measure='Step length', side=side, value=float(vector @ axis), frame=frame, bout=bout))
            spatial.append(dict(measure='step width', side=side, value=float(abs(vector @ perpendicular)), frame=frame, bout=bout))
            placement = feet[side][frame] - feet[opposite][previous['frame']]
            if np.isfinite(placement).all():
                spatial.append(dict(measure='placement AP', side=side, value=float(placement @ axis), frame=frame, bout=bout))
                spatial.append(dict(measure='placement ML', side=side, value=float(placement @ perpendicular), frame=frame, bout=bout))
        for side in ('left', 'right'):
            same = [event for event in local if event['side'] == side]
            for first, second in zip(same[:-1], same[1:]):
                cycles = [item for item in observations if item['measure'] == 'stride time' and item['side'] == side
                          and item['bout'] == bout and item['start_s'] == first['time_s'] and item['end_s'] == second['time_s']]
                vector = feet[side][second['frame']] - feet[side][first['frame']]
                if cycles and np.isfinite(vector).all():
                    spatial.append(dict(measure='stride length', side=side, value=float(vector @ axis), frame=second['frame'], bout=bout))
    filename = f'details/{clip["channel"]}_walking_spatial_observations.csv'
    write_csv(results.output / filename, spatial, ['measure', 'side', 'value', 'frame', 'bout'])
    rows = []
    for side in ('left', 'right'):
        for metric in ('Step length', 'stride length', 'step width'):
            values = [item['value'] for item in spatial if item['measure'] == metric and item['side'] == side]
            stats = statistics(values)
            notes = ('Reviewed floor mapping; heel keypoint is assumed on the calibrated floor at contact. ' if calibrated else
                     'Image projection in pixels; perspective affects these values. These are not AP/ML distances in metres. ')
            notes += 'Heel is the declared foot reference. Candidate events require review. ' + POSE_LIMIT
            row = results.summary(1, metric, f'{"floor" if calibrated else "projected image"} {metric.lower()}', values, unit, clip,
                                  GAIT_LANDMARKS, status=status, side=side, details_file=filename,
                                  include_cv=True,
                                  method='Heel separation/displacement projected on local travel and perpendicular axes', notes=notes)
            rows.append(row)
            variable = {'stride length': 'stride-length variability', 'step width': 'step-width variability'}.get(metric)
            if variable and stats['sd'] is not None:
                results.add(2, variable, f'{metric} {"floor" if calibrated else "image projection"} sample SD', stats['sd'], unit,
                            clip, GAIT_LANDMARKS, side=side, n=stats['n'], status=status, details_file=filename,
                            method='sample SD with ddof=1, by side', notes=notes)
                if stats['cv'] is not None:
                    results.add(2, variable, f'{metric} {"floor" if calibrated else "image projection"} CV', stats['cv'], '%',
                                clip, GAIT_LANDMARKS, side=side, n=stats['n'], status=status, details_file=filename,
                                method='100*sample SD/mean, by side', notes=notes)
        for axis_name in ('AP', 'ML'):
            values = [item['value'] for item in spatial if item['measure'] == f'placement {axis_name}' and item['side'] == side]
            stats = statistics(values)
            if stats['sd'] is not None:
                results.add(8, 'foot-placement variability', f'{"floor" if calibrated else "image projection"} {axis_name} relative placement SD',
                            stats['sd'], unit, clip, GAIT_LANDMARKS, side=side, n=stats['n'], status=status, details_file=filename,
                            method='SD of heel placement minus previous contralateral placement; ddof=1',
                            notes='Never uses SD of absolute room positions. ' + ('Image axes are projections, not anatomical AP/ML. ' if not calibrated else '') + EVENT_LIMIT)
    if calibrated:
        lengths = [item['value'] for item in spatial if item['measure'] == 'Step length']
        step_times = [item['value'] for item in observations if item['measure'] == 'step time']
        if lengths and len(lengths) == len(step_times) and np.mean(lengths) > 0:
            rows.append(results.add(1, 'Gait/walking speed', 'mean heel-based step length / mean step time',
                                    float(np.mean(lengths) / np.mean(step_times)), 'm/s', clip, GAIT_LANDMARKS,
                                    n=len(lengths), status=status, method='mean(step length)/mean(step time)',
                                    notes='Measured floor homography and heel reference; projected kinematic events need review.'))
    results.card('placement', clip, 'Foot placement: heels and projected direction of travel', GAIT_LANDMARKS, rows,
                 frame=contacts[0]['frame'] if contacts else None, overlays={'feet': True})


def analyze_arms(results, clip, observations):
    if clip['task'] != 'walking':
        return
    pelvis = center(clip, 'left_hip', 'right_hip')
    rows = []
    for side in ('left', 'right'):
        wrist = point(clip, f'{side}_wrist')
        relative = wrist - pelvis
        cycles = [item for item in observations if item['measure'] == 'stride time' and item['side'] == side]
        u, v = [normalize_cycles(relative[:, axis], clip['times'], cycles) for axis in (0, 1)]
        if u is None or v is None:
            continue
        travel = np.linalg.norm(np.diff(np.column_stack([u['mean'], v['mean']]), axis=0), axis=1).sum()
        filename = f'details/{clip["channel"]}_walking_{side}_arm_normalized.csv'
        write_csv(results.output / filename, [dict(phase_percent=p, wrist_u_relative_pelvis_px=x, wrist_v_relative_pelvis_px=y,
                                                  sample_sd_u_px=sx, sample_sd_v_px=sy, n_cycles=u['n'])
                  for p, x, y, sx, sy in zip(u['phase'], u['mean'], v['mean'], u['sd'], v['sd'])])
        rows.append(results.add(11, 'Reduced arm swing', 'image-plane travel of stride-averaged wrist relative to pelvis',
                                float(travel), 'px', clip, [f'{side}_wrist', 'left_hip', 'right_hip'], side=side,
                                n=u['n'], status='proxy_2d', details_file=filename,
                                method='Sum Euclidean increments of the mean phase-normalized 2D wrist-minus-pelvis trajectory',
                                notes='Projected travel proxy; rotating 3D pelvis coordinates and comparable-speed reduction baseline are unavailable. ' + EVENT_LIMIT))
    results.card('arms', clip, 'Arm movement proxy: wrists relative to hip midpoint',
                 ['left_wrist', 'right_wrist', 'left_hip', 'right_hip'], rows, overlays={'arms': True})


def analyze_clearance_proxy(results, clip, observations, config=None):
    if clip['task'] != 'walking':
        return
    config = config or {}
    rows, details = [], []
    recovered = None
    filename = f'details/{clip["channel"]}_walking_toe_excursions.csv'
    for side in ('left', 'right'):
        toe = point(clip, f'{side}_big_toe')
        index = clip['lookup'].get(f'{side}_big_toe')
        interpolated = clip['interpolated'][:, index] if index is not None else np.zeros(len(toe), bool)
        swings = [item for item in observations if item['measure'] == 'swing time' and item['side'] == side]
        candidates = toe_excursions(toe, clip['times'], clip['ids'], interpolated, swings)
        source = 'gait_complete_stride'
        for stage in ('short_bout_complete_stride', 'isolated_swing'):
            if any(item['accepted'] for item in candidates) or 'events' in config:
                break
            details.extend(dict(item, detection_source=source, used_in_summary=False) for item in candidates)
            if recovered is None:
                recovered = short_bout_swings(clip['points'], clip['times'], clip['ids'], clip['names'], config.get('walking_intervals_s'))
            swings = [item for item in recovered[stage == 'isolated_swing'] if item['side'] == side]
            candidates = toe_excursions(toe, clip['times'], clip['ids'], interpolated, swings)
            source = stage
        accepted = [item for item in candidates if item['accepted']]
        details.extend(dict(item, detection_source=source, used_in_summary=item['accepted']) for item in candidates)
        stats = statistics([item['value'] for item in accepted])
        notes = 'This is not minimum toe-to-floor clearance. Floor, perspective and shoe offsets are unresolved. '
        notes += f'Swing source: {source}. No additional toe interpolation. '
        if source != 'gait_complete_stride':
            notes += 'Proxy-only recovery uses continuous visible walking bouts >=0.7 s; the gait timing summaries retain their original detector. '
        if source == 'isolated_swing':
            notes += 'A preceding ipsilateral contact is not required; observed toe minimum, subsequent ipsilateral heel maximum, nearby preceding opposite contact and forward toe movement are required. '
        if not accepted:
            notes += 'No eligible video swing with at least three finite mid-swing toe samples; stationary/insufficient motion is not filled. '
        rows.append(results.add(8, 'Foot clearance', 'mid-swing toe image-vertical excursion proxy', stats['mean'], 'px', clip, [f'{side}_big_toe'], status='proxy_2d' if accepted else 'unavailable', side=side, n=stats['n'], sample_sd=stats['sd'], details_file=filename, method='Range of toe image-v coordinate in the middle 25-75% of candidate swing; source=' + source, notes=notes + EVENT_LIMIT))
    fields = ['side', 'start_s', 'end_s', 'middle_start_s', 'middle_end_s', 'bout', 'frame', 'n_samples', 'n_finite_samples', 'interpolated_fraction', 'value', 'unit', 'accepted', 'rejection_reason', 'toe_forward_travel_px', 'detection_source', 'used_in_summary']
    write_csv(results.output / filename, details, fields)
    results.card('toes', clip, 'Toe trajectory proxy: toe points used during mid-swing',
                 ['left_big_toe', 'right_big_toe'], rows, overlays={'feet': True})


def analyze_rises(results, clip, config):
    if clip['task'] != 'sit_to_stand':
        return []
    rises = rise_events(clip['points'], clip['times'], clip['ids'], clip['names'])
    filename = f'details/{clip["channel"]}_sit_to_stand_rises.csv'
    pelvis = center(clip, 'left_hip', 'right_hip')
    shoulders = center(clip, 'left_shoulder', 'right_shoulder')
    for rise in rises:
        start, end = rise['start_frame'], rise['end_frame']
        rise['shoulder_rise_velocity_px_s'] = float((shoulders[start, 1] - shoulders[end, 1]) / rise['duration_s'])
        rise['pelvis_rise_velocity_px_s'] = float((pelvis[start, 1] - pelvis[end, 1]) / rise['duration_s'])
    write_csv(results.output / filename, rises,
              ['start_frame', 'end_frame', 'start_s', 'end_s', 'duration_s', 'nose_rise_px', 'posture_verified',
               'shoulder_rise_velocity_px_s', 'pelvis_rise_velocity_px_s'])
    analyze_muscle_power(results, clip, config, rises)
    if not rises:
        return rises
    eligible = [rise for rise in rises if rise.get('posture_verified')]
    notes = 'Seated low nose points and the first standing-height extremum determine boundaries, corroborated by shoulder elevation; review posture and timing. '
    notes += f'{len(rises)} rises detected; confirmed protocol expects five. Clip completeness is not assumed. ' + POSE_LIMIT
    rows = []
    rows.append(results.add(13, 'Sit-to-stand performance', 'number of observed candidate rises', len(rises), 'rises', clip,
                            ['nose'], n=len(rises), status='event_estimate_needs_review', details_file=filename,
                            method='Count seated-to-standing nose extrema corroborated by shoulder elevation within continuous source-ID segments', notes=notes))
    if len(eligible) >= 2:
        first, last = eligible[0]['end_s'], eligible[-1]['end_s']
        rows.append(results.add(13, 'Sit-to-stand performance', 'time between first and last detected standing extrema', last - first, 's', clip,
                                ['nose'], n=len(eligible) - 1, status='event_estimate_needs_review', start_s=first, end_s=last,
                                details_file=filename, method='last detected standing time - first detected standing time',
                                notes='Complete standing-to-standing cycles between detected endpoints; not a seated-start-to-fifth-rise time. ' + notes))
    rows.append(results.summary(13, 'time', 'mean individual nose-extrema rise duration', [rise['duration_s'] for rise in eligible], 's', clip,
                                ['nose'], status='event_estimate_needs_review', details_file=filename,
                                method='t(standing high nose point)-t(seated low nose point)', notes=notes, include_cv=True))
    for metric, key, landmarks, label in [('velocity', 'shoulder_rise_velocity_px_s', ['left_shoulder', 'right_shoulder'], 'shoulder centre'),
                                           ('chair-rise velocity', 'pelvis_rise_velocity_px_s', ['left_hip', 'right_hip'], 'hip midpoint')]:
        rows.append(results.summary(13, metric, f'mean projected {label} rise velocity', [rise[key] for rise in eligible], 'px/s', clip,
                                    landmarks, status='proxy_2d', details_file=filename,
                                    method='(image-v at seated start - image-v at standing end) / rise duration',
                                    notes=f'{label} image displacement; no metre calibration. Hip midpoint is an anatomical proxy, not a silhouette centroid or CoM. ' + notes))
    results.card('rises', clip, 'Sit-to-stand: nose timing and shoulder/pelvis elevation',
                 ['nose', 'left_hip', 'right_hip', 'left_shoulder', 'right_shoulder'], rows,
                 frame=(rises[0]['start_frame'] + rises[0]['end_frame']) // 2, overlays={'rise': rises[0]})
    return rises


def analyze_muscle_power(results, clip, config, rises):
    interval, timing_note = video_five_rise_interval(clip, rises, config)
    duration = interval['duration_s'] if interval else None
    timing_extra = dict(start_s=interval['start_s'], end_s=interval['end_s'], boundary_uncertainty_s=interval.get('boundary_uncertainty_s')) if interval else {}
    results.add(13, 'Sit-to-stand performance', 'five-rise seated-start-to-fifth-standing duration', duration, 's', clip, n=5 if duration is not None else 0, status='reviewed_event_estimate' if interval and interval['reviewed'] else 'event_estimate_needs_review' if interval else 'unavailable', method='First seated rise onset to fifth standing endpoint; five complete rises only', notes=timing_note, **timing_extra)
    power, note = five_rise_power(duration, config)
    for metric, key, unit in [('Timing-based sit-to-stand mean power', 'power', 'W'), ('Relative timing-based sit-to-stand mean power', 'relative_power', 'W/kg')]:
        value = power[key] if power else None
        mass_note = ' Measured body mass is unavailable.' if key == 'power' and power and value is None else ''
        results.add(19, metric, 'Alcazar five-rise timing estimate', value, unit, clip, n=5 if value is not None else 0, status='anthropometric_power_estimate_needs_validation' if value is not None else 'unavailable', method='0.9*m*g*(0.5*height-chair_height)/(0.1*five_rise_duration); divide by m for W/kg', publication=TIMING_PUBLICATION, notes=timing_note + ' ' + note + mass_note, sensitivity_lower=power[key + '_lower'] if power else None, sensitivity_upper=power[key + '_upper'] if power else None, **timing_extra)
    seat, seat_note = chair_height(config)
    low, high, sensitivity_note = chair_height_sensitivity(config, seat)
    results.add(19, 'Chair height for power estimation', 'power estimator chair-height input', seat, 'm', clip, n=int(seat is not None), status='video_geometry_estimate' if seat is not None and config.get('chair_height_m') is None else 'supplied_measurement' if seat is not None else 'unavailable', analysis_scope='measurement_input', method='Recorded chair_height_m or measured body_height_m*seat_to_floor_px/standing_height_px', notes=seat_note + ' ' + sensitivity_note, sensitivity_lower=low, sensitivity_upper=high)
    reviewed = config.get('reviewed_rises') or [{}]
    details = []
    filename = f'details/{clip["channel"]}_{clip["task"]}_power.csv'
    for number, rise in enumerate(reviewed, 1):
        data, reason = video_rise_power(clip, rise, config)
        extra = dict(window=number, start_s=rise.get('seat_off_s'), end_s=rise.get('standing_s'))
        landmarks = ['left_hip', 'right_hip'] if config.get('video_power', {}).get('com_model') == 'pelvis_proxy' else list(config.get('video_power', {}).get('com_weights', {}))
        note = reason or f'Declared {data["com_model"]}; scale={data["scale_m_px"]:.6g} m/px. 4 Hz zero-phase Butterworth filter and central derivatives in a local image-aligned metric plane. Reviewed unsupported rise; no isolated muscle force or maximal strength is inferred. Cleaned pose filtering and perspective remain limitations.'
        for metric, key, unit in [('Sit-to-stand peak vertical velocity', 'peak_velocity', 'm/s'), ('Sit-to-stand peak power', 'peak_power', 'W'), ('Relative sit-to-stand peak power', 'peak_relative_power', 'W/kg')]:
            value = data[key] if data else None
            mass_note = ' Measured body mass is unavailable.' if key == 'peak_power' and data and value is None else ''
            results.add(19, metric, 'reviewed-rise calibrated video estimate', value, unit, clip, landmarks, n=int(value is not None), status='video_power_proxy_needs_validation' if value is not None else 'unavailable', method='peak vz or positive peak of m*(ax*vx+(az+g)*vz) in reviewed seat-off-to-standing interval', publication=VIDEO_PUBLICATION, notes=note + mass_note, details_file=filename if data else '', **extra)
        if data:
            for index, time in enumerate(data['times']):
                details.append(dict(window=number, time_s=time, position_x_m=data['position'][index, 0], position_z_m=data['position'][index, 1], velocity_x_m_s=data['velocity'][index, 0], velocity_z_m_s=data['velocity'][index, 1], acceleration_x_m_s2=data['acceleration'][index, 0], acceleration_z_m_s2=data['acceleration'][index, 1], relative_power_w_kg=data['relative_power'][index], unsupported=bool(data['unsupported'][index]), com_model=data['com_model'], scale_m_px=data['scale_m_px']))
    write_csv(results.output / filename, details, ['window', 'time_s', 'position_x_m', 'position_z_m', 'velocity_x_m_s', 'velocity_z_m_s', 'acceleration_x_m_s2', 'acceleration_z_m_s2', 'relative_power_w_kg', 'unsupported', 'com_model', 'scale_m_px'])


def analyze_turns(results, clip, config):
    if clip['task'] != '360_turn':
        return []
    turns = config.get('turns')
    if turns is None:
        turns = turn_intervals(clip['points'], clip['times'], clip['ids'], clip['names'])
    else:
        turns = [dict(item, duration_s=item['end_s'] - item['start_s'],
                      start_frame=int(np.argmin(abs(clip['times'] - item['start_s']))),
                      end_frame=int(np.argmin(abs(clip['times'] - item['end_s'])))) for item in turns]
    filename = f'details/{clip["channel"]}_360_turn_intervals.csv'
    placements = []
    for number, turn in enumerate(turns, 1):
        if 'steps' not in turn:
            events, covered = turning_placements(clip['points'], clip['times'], clip['ids'], clip['names'], turn['start_s'], turn['end_s'])
            turn['candidate_steps'] = len(events) if covered else None
            placements.extend(dict(turn=number, **event) for event in events)
    placements_file = f'details/{clip["channel"]}_360_turn_step_events.csv'
    write_csv(results.output / placements_file, placements, ['turn', 'side', 'frame', 'time_s', 'movement_start_s', 'heel_displacement_px', 'toe_displacement_px'])
    write_csv(results.output / filename, turns,
              ['start_frame', 'end_frame', 'start_s', 'end_s', 'duration_s', 'direction', 'reviewed', 'steps', 'candidate_steps'])
    rows = []
    for number, turn in enumerate(turns, 1):
        if not clip['times'][0] <= turn['start_s'] < turn['end_s'] <= clip['times'][-1]:
            raise ValueError(f'Turn interval lies outside {clip["channel"]} clip: {turn}')
        status = 'reviewed_event_estimate' if turn.get('reviewed') else 'event_estimate_needs_review'
        complete = bool(turn.get('reviewed'))
        notes = 'Dedicated 360-degree task; detection does not establish the completed angle or anatomical direction. ' + POSE_LIMIT
        method = 'Supplied video turn interval' if 'turns' in config else 'Shoulder-order reversal and return toward resting signed shoulder separation'
        if not complete:
            results.add(6, 'Turning duration', f'turn {number} central shoulder-reversal duration', turn['duration_s'], 's', clip, ['left_shoulder', 'right_shoulder'], side='unresolved', n=1, status='event_estimate_needs_review', start_s=turn['start_s'], end_s=turn['end_s'], details_file=filename, method=method, notes='Observed central shoulder reversal; excludes unresolved turn onset/end and does not measure complete 360-degree turn duration. ' + POSE_LIMIT, analysis_scope='partial_turn_window')
            notes += ' Full-turn boundaries are unreviewed; the central shoulder-reversal window is exported separately.'
        rows.append(results.add(6, 'Turning duration', f'turn {number} duration', turn['duration_s'] if complete else None, 's', clip,
                                ['left_shoulder', 'right_shoulder'], side=turn.get('direction', 'unresolved'), n=int(complete), status=status if complete else 'unavailable',
                                start_s=turn['start_s'], end_s=turn['end_s'], details_file=filename, method=method, notes=notes))
        if 'turns' in config:
            rows[-1]['boundary_uncertainty_s'] = turn.get('boundary_uncertainty_s')
            rows[-1]['notes'] += ' ' + turn.get('notes', '')
        rows.append(results.add(6, 'turning performance', f'turn {number} time component of performance', turn['duration_s'] if complete else None, 's', clip,
                                ['left_shoulder', 'right_shoulder'], n=int(complete), status=status if complete else 'unavailable', details_file=filename,
                                method='Report turn time independently; no combined score', notes='Strategy/staggering and automatic foot placements require review. ' + notes))
        if 'steps' in turn:
            rows.append(results.add(6, 'number of steps during turning', f'turn {number} annotated foot placements', turn['steps'], 'steps', clip,
                                    ['left_heel', 'right_heel', 'left_big_toe', 'right_big_toe'], n=1, status=status,
                                    start_s=turn['start_s'], end_s=turn['end_s'], details_file=filename,
                                    method='Supplied count of distinct placements; stationary pivots excluded', notes=notes))
        else:
            count = turn['candidate_steps'] if complete else None
            results.add(6, 'number of steps during turning', f'turn {number} candidate foot placements', count, 'steps', clip, ['left_heel', 'right_heel', 'left_big_toe', 'right_big_toe'], n=count if count is not None else 0, status='event_estimate_needs_review' if count is not None else 'unavailable', start_s=turn['start_s'], end_s=turn['end_s'], details_file=placements_file, method='Foot-centre image movement followed by rest; heel and toe displacement >=4% torso length; 0.12-2 s; no straight-walking filter', notes=notes + ' Foot speed threshold=max(5 px/s, 10% torso length/s), smoothing sigma=0.05 s. Heel and toe movement corroborate placement to reduce stationary pivots. Missing continuous bilateral foot/torso visibility leaves the count blank.')
    results.card('turns', clip, 'Turning: shoulder separation and candidate time boundaries',
                 ['left_shoulder', 'right_shoulder'], rows,
                 frame=(turns[0]['start_frame'] + turns[0]['end_frame']) // 2 if turns else None, overlays={'turns': turns})
    return turns


def analyze_task_annotations(results, clip, config):
    if clip['task'] == 'tug':
        rows = []
        supplied = config.get('tug_components', [])
        present = {item['component'] for item in supplied}
        candidates = tug_components(clip['points'], clip['times'], clip['ids'], clip['names'])
        intervals = supplied + [item for item in candidates if item['component'] not in present]
        filename = f'details/{clip["channel"]}_tug_components.csv'
        write_csv(results.output / filename, intervals, ['component', 'start_s', 'end_s', 'reviewed', 'method', 'boundary_uncertainty_s', 'notes'])
        for interval in intervals:
            start, end = interval['start_s'], interval['end_s']
            if not clip['times'][0] <= start < end <= clip['times'][-1]:
                raise ValueError(f'TUG interval lies outside {clip["channel"]} clip: {interval}')
            rows.append(results.add(15, 'Timed Up and Go components', interval['component'] + ' duration', end - start, 's', clip,
                                    TRUNK_LANDMARKS, n=1, status='reviewed_event_estimate' if interval.get('reviewed') else 'event_estimate_needs_review',
                                    start_s=start, end_s=end, boundary_uncertainty_s=interval.get('boundary_uncertainty_s'),
                                    details_file=filename, method=interval.get('method', 'Supplied video component end - start'),
                                    notes='Visible component estimate; no course length is assumed. Automatic projected reversals and rise/lowering candidates need video review. Missing segments stay unavailable. ' + interval.get('notes', '')))
        results.card('tug', clip, 'TUG components: visible task boundary estimates', TRUNK_LANDMARKS, rows,
                     frame=int(np.argmin(abs(clip['times'] - (rows[0]['start_s'] + rows[0]['end_s']) / 2))) if rows else None)
    if clip['task'] == 'walking' and 'walking_course' in config:
        course = config['walking_course']
        distance = course['completed_lengths'] * course['course_length_m'] + course.get('partial_length_m', 0)
        if course['course_length_m'] <= 0 or course['completed_lengths'] < 0 or not 0 <= course.get('partial_length_m', 0) < course['course_length_m']:
            raise ValueError('Walking course needs a positive measured length, nonnegative length count, and valid partial distance.')
        status = 'reviewed_course_estimate' if course.get('reviewed') else 'event_estimate_needs_review'
        results.add(16, 'Walking distance', 'measured shuttle-course distance', distance, 'm', clip, n=1, status=status,
                    method='completed_lengths*measured_course_length_m + final_partial_length_m',
                    notes='Supplied course geometry and video length count. Not net pelvis displacement.')
        if course.get('standardized_six_minute_test') and abs(course.get('scored_duration_s', 0) - 360) <= .1:
            results.add(16, 'walking endurance', 'six-minute walk distance', distance, 'm', clip, n=1, status=status,
                        method='Total measured distance during verified standardized 360-second test', notes='Pauses consume test time.')


def unavailable_reason(category, metric):
    if metric.startswith('NoN'):
        return 'movement_feature.md marks this label NoN: no general verified scalar calculation. Task/clinical context is required.'
    reasons = {
        (1, 'Gait/walking speed'): 'Metre-based gait speed requires measured floor calibration and compatible step timing.',
        (1, 'Step length'): 'True AP step length in metres requires floor calibration or a validated sagittal view.',
        (1, 'stride length'): 'True AP stride length in metres requires floor calibration and repeated observed contacts.',
        (1, 'step width'): 'True ML step width in metres requires calibrated floor positions; image separation is a projection.',
        (1, 'foot progression angle'): 'Calibrated floor foot orientation and a heel-to-second-toe axis are missing; big toe is not second toe.',
        (2, 'overall gait variability'): 'GVI requires nine compatible variables, original coefficients and reference statistics; these are not supplied.',
        (2, 'stride-length variability'): 'Metre-based stride-length variability needs calibrated repeated strides.',
        (2, 'step-width variability'): 'Metre-based step-width variability needs calibrated repeated floor placements.',
        (3, 'step-width asymmetry'): 'The cited measure is for stepping in place; the recorded overground task and uncalibrated feet do not meet that definition.',
        (3, 'weight-bearing asymmetry'): 'Separate vertical foot loads are absent; pose/stance duration does not measure weight bearing.',
        (4, 'Postural sway'): 'No usable pelvis image trajectory. Segment-weighted video and conditional biomechanical CoM estimates are supported separately; a force plate is not required for CoM.',
        (4, 'Additional sway descriptors'): 'No eligible sway task/signal. See sway_methods.rst for the 70-feature inventory and required inputs.',
        (4, 'standing stability'): 'Ground-projected whole-body CoM and actual foot support boundaries are absent.',
        (4, 'reactive balance'): 'Standardized perturbation tasks and trained Mini-BESTest scoring are not available.',
        (4, 'dynamic balance'): 'Validated 3D CoM, CoM velocity, pendulum length and support polygon are absent.',
        (4, 'postural recovery movements'): 'No standardized perturbation/release task with recovery-step review is available.',
        (4, 'lateral instability'): 'Validated lateral XCoM and true lateral support edges are absent.',
        (5, 'Trunk sway'): 'World-referenced roll/pitch requires calibrated views or validated 3D; image-angle excursion is a separate proxy.',
        (5, 'trunk instability'): 'No 3D C7 velocity trajectory or 120 consecutive straight strides as used in the cited protocol.',
        (6, 'number of steps during turning'): 'No complete turn with continuous bilateral heel/toe/torso visibility or supplied placement count. Automatic placements need review.',
        (7, 'Freezing of gait'): 'Expert-scored stepping attempts, episodes and a scored-task denominator are required; pauses alone are insufficient.',
        (7, 'gait deviation'): 'GPS needs nine anatomical 3D angle waveforms and compatible reference waveforms.',
        (7, 'lateral gait deviation'): 'A measured intended straight path and calibrated body trajectory are absent.',
        (7, 'gait veering'): 'Calibrated lateral endpoint offsets at a declared forward distance and repeated trials are absent.',
        (7, 'ataxic gait'): 'A complete SARA gait/tandem/support task and expert scoring are required.',
        (8, 'Foot clearance'): 'Minimum toe clearance requires calibrated toe-to-floor geometry and shoe/keypoint offset; an image excursion is a separate proxy.',
        (8, 'obstacle-clearance height'): 'No documented obstacle-crossing task or calibrated obstacle/toe geometry.',
        (8, 'foot-placement accuracy'): 'No recorded calibrated target stepping task or matched target positions.',
        (8, 'foot-placement variability'): 'Metre-based relative placement variability needs calibrated contact positions.',
        (10, 'Plantar-pressure distribution'): 'No plantar pressure, foot force/area data or validated predictive model; ordinary video cannot calculate pressure.',
        (10, 'center-of-pressure trajectory'): 'No pressure cells or force/moment data; pelvis and CoM are not CoP.',
        (11, 'Reduced arm swing'): 'Reduction requires a comparable-speed baseline and 3D wrist travel in the rotating pelvis frame. Only projected travel is available.',
        (11, 'Head-motion-related gait instability'): 'Standard FGA horizontal/vertical head-turn walking tasks and trained scoring are not available.',
        (11, 'instability during head turns/head motion'): 'Standard FGA head-turn tasks and trained scoring are not available.',
        (11, 'Visual-search-related head movements'): 'No documented visual-search task and validated 3D head pose/trajectory.',
        (11, 'obstacle avoidance'): 'No documented obstacle encounter or calibrated body/obstacle boundary geometry.',
        (12, 'Tandem-walking sway'): 'No tandem walking task or calibrated 3D trajectories for the jerk integral.',
        (12, 'tandem-gait stability'): 'No standard FGA tandem task and trained step/staggering review.',
        (13, 'velocity'): 'Metre-based vertical shoulder-centre velocity needs a calibrated elevation trajectory.',
        (13, 'chair-rise velocity'): 'Metre-based centroid/proxy velocity needs calibrated elevation and a declared centroid model.',
        (13, 'sit-to-stand transition'): 'Movement onset, seat-off, maximum dorsiflexion, hip-extension cessation and stable standing need reviewed phase boundaries.',
        (14, 'Stair-climbing performance'): 'No recorded fixed stair-flight task with documented endpoints/geometry.',
        (14, 'stair gait'): 'No recorded ascent/descent stair contacts and phase boundaries.',
        (15, 'Timed Up and Go components'): 'Five video component boundaries are not reviewed; chair and far turn are not all continuously visible in one pose view.',
        (16, 'Walking distance'): 'Measured course length, completed lengths and final partial length are not supplied. Net image displacement is not walking distance.',
        (16, 'walking endurance'): 'Six-minute protocol is confirmed, but measured course geometry, full scored interval and length counts are missing.',
        (4, 'IMU postural sway and balance'): 'Run extract_imu_features.py for native lumbar acceleration and angular sway measurements.',
        (4, 'Sway covariance and 95% ellipse'): 'No continuous usable standing pelvis window of at least 2 s at >7 Hz. Native acceleration sway is exported by extract_imu_features.py.',
        (4, 'Sway sample entropy'): 'No continuous usable standing pelvis window of at least 20 s and 200 samples at 10 Hz, or no finite entropy. Native acceleration entropy is exported by extract_imu_features.py.',
        (7, 'IMU freezing index'): 'Run extract_imu_features.py for native shank acceleration band-power ratios. This is separate from confirmed freezing episodes.',
        (13, 'IMU rise event timing'): 'Run extract_imu_features.py for complete-rise lumbar flexion/extension event timing candidates.',
        (6, 'Head-trunk-pelvis turning coordination'): 'Run extract_imu_features.py for continuous head/sternum/lumbar turn descriptors with usable body frames.',
        (7, 'Vendor gait-initiation components'): 'Run extract_imu_features.py to import valid vendor walking APA/first-step fields with source status.',
        (8, 'Vendor foot-strike angle'): 'Run extract_imu_features.py to import valid bilateral vendor foot-strike-angle summaries; uncalibrated video does not establish the foot-flat reference.',
        (11, 'Head posture and neck flexion proxies'): 'Run extract_imu_features.py for forehead/sternum posture proxies and separately labelled vendor neck summaries.',
        (16, 'IMU six-minute walk distance'): 'Run extract_imu_features.py; complete native six-minute coverage and usable foot stationary anchors are required.',
        (16, 'Per-minute walking distance'): 'Run extract_imu_features.py for separately covered one-minute intervals.',
        (17, 'Fried frailty phenotype score'): 'Requires all five defined criteria or a recorded clinical score; movement signals alone do not establish the full phenotype.',
        (17, 'Clinical Frailty Scale score'): 'Requires a recorded clinician rating and the scale version; do not infer it from gait alone.',
        (17, 'Video-predicted frailty status'): 'Definition added; requires a compatible trained walking-video classifier and independent participant-level validation. No model is applied.',
        (17, 'IMU gait/balance-predicted frailty status'): 'Definition added; requires a locally trained and validated model using eligible native IMU features and independent Fried labels. No model is applied.',
        (17, 'IMU TUG frailty probability'): 'Definition added; requires complete compatible TUG model inputs, anthropometry and trained coefficients. No model is applied.',
        (17, 'UEF frailty score'): 'The published point score requires the seated 20-second maximal elbow-flexion task and all seven inputs. This task is absent from the current recordings.',
        (18, 'Muscle thickness'): 'Requires calibrated ultrasound fascia measurements or a recorded thickness with units; ordinary RGB video and IMUs do not resolve muscle boundaries.',
    }
    if (category, metric) in reasons:
        return reasons[category, metric]
    if category == 19:
        return 'Sit-to-stand power runs automatically for available chair-rise clips/trials. Timing estimates need five-rise time, height and measured/video-estimated chair height; absolute W also needs mass. Video/IMU peak power needs eligible metric kinematics and reviewed unsupported-phase boundaries. The separate thigh-IMU mean-concentric estimator remains conditional.'
    if category in (1, 2, 3):
        return 'Insufficient uninterrupted opposite/same-foot event pairs for this metric; review events and view geometry.'
    if category == 9:
        return 'Required landmarks or complete continuous cycles are not available for the requested waveform/ROM.'
    return 'Required task, geometry, reference data or reviewed event boundaries are not supplied.'


def complete_catalog(results):
    for category, entry in results.catalog.items():
        for metric in entry['metrics']:
            existing = [row for row in results.rows if row['metric'] == metric and row['category'].startswith(f'{category:02d}.')]
            if category == 15:
                present = {row['measure'] for row in existing}
                for component in ('chair_rise', 'outward_walk', 'far_turn', 'return_walk', 'sit'):
                    if component + ' duration' not in present:
                        results.add(15, metric, component + ' duration', unit='s', n=0, task='tug', status='unavailable',
                                    method='No usable automatic or supplied component interval',
                                    notes='No continuous visible endpoints for this component. Chair rise/lowering also need projected knee-angle corroboration; views are not synchronized here.')
                continue
            need_exact = (category, metric) in {
                (1, 'Step length'), (1, 'stride length'), (1, 'step width'),
                (2, 'stride-length variability'), (2, 'step-width variability'),
                (4, 'Postural sway'), (5, 'Trunk sway'), (8, 'Foot clearance'),
                (8, 'foot-placement variability'), (11, 'Reduced arm swing'), (13, 'velocity'), (13, 'chair-rise velocity'),
            }
            has_calibrated = any(row['status'] in ('calibrated_event_estimate', 'reviewed_course_estimate') for row in existing)
            if not existing or (need_exact and not has_calibrated):
                results.add(category, metric, 'requested metric' if not existing else 'requested calibrated/defined quantity',
                            status='undefined_in_source' if metric.startswith('NoN') else 'unavailable',
                            n=0, method='Not computed', notes=unavailable_reason(category, metric))


def save_frames(results, selection):
    cards = list(results.cards.items())
    if selection == 'best':
        grouped = {}
        for filename, card in cards:
            clip = card['clip']
            key = clip['task'], filename.rsplit('_', 1)[-1]
            coverage, _ = quality(clip, card['landmarks'])
            points = clip['points'][card['frame']]
            visible = points[np.isfinite(points).all(axis=1)]
            size = np.ptp(visible[:, 1]) if len(visible) else 0
            rank = any(row['status'].startswith('reviewed') for row in card['rows']), coverage, size
            if key not in grouped or rank > grouped[key][0]:
                grouped[key] = rank, filename, card
        cards = [(filename, card) for _, filename, card in grouped.values()]
    elif selection == 'none':
        cards = []
    saved = {filename for filename, _ in cards}
    for row in results.rows:
        if row.get('frame_example') not in saved:
            for field in ('frame_example', 'frame_index', 'frame_time_s'):
                row.pop(field, None)
    for filename, card in cards:
        annotate_frame(results.output / filename, card)
    return [filename for filename, _ in cards]


def write_report(results, frame_files, manifest):
    links, sections = [], []
    for category, entry in results.catalog.items():
        filename = f'{category:02d}_{slug(entry["title"])}.csv'
        links.append(f'<a href="{filename}">{category:02d}. {html.escape(entry["title"])}</a>')
        rows = [row for row in results.rows if row['category'].startswith(f'{category:02d}.')]
        body = []
        for row in rows:
            source = ' / '.join(str(row.get(key, '')) for key in ('channel', 'task', 'side')).strip(' /')
            frame = f'<a href="{html.escape(row["frame_example"])}">frame</a>' if row.get('frame_example') else ''
            detail = f'<a href="{html.escape(row["details_file"])}">series</a>' if row.get('details_file') else ''
            cells = [html.escape(str(row['metric'])), html.escape(str(row['measure'])),
                     html.escape(str(cell(row.get('value')))), html.escape(row.get('unit', '')),
                     html.escape(source), html.escape(row['status']), html.escape(str(cell(row.get('n')))), frame + ' ' + detail]
            body.append('<tr><td>' + '</td><td>'.join(cells) + '</td></tr>')
        sections.append(f'<details open><summary>{category:02d}. {html.escape(entry["title"])}</summary>'
                        '<div class="scroll"><table><thead><tr><th>Metric</th><th>Measurement</th><th>Value</th><th>Unit</th>'
                        '<th>View / task / side</th><th>Status</th><th>n</th><th>Evidence</th></tr></thead><tbody>'
                        + ''.join(body) + '</tbody></table></div></details>')
    gallery = ''.join(f'<a href="{filename}"><img loading="lazy" src="{filename}" alt="Annotated source frame: {html.escape(Path(filename).stem)}"></a>'
                      for filename in frame_files)
    document = '<!doctype html><html lang="en"><meta charset="utf-8"><title>' + results.subject + ' movement features</title>'
    document += '''<style>body{font:15px system-ui;background:#f5f7fa;color:#17212d;max-width:1500px;margin:32px auto;padding:0 24px}
    h1{font-size:28px}p{max-width:1100px;line-height:1.55}nav{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:8px}
    a{color:#076d84}details{background:white;border:1px solid #dce2e8;border-radius:8px;margin:16px 0;padding:14px}
    summary{font-weight:650;cursor:pointer}.scroll{overflow:auto}table{border-collapse:collapse;font-size:13px;width:100%;margin-top:12px}
    td,th{text-align:left;vertical-align:top;border-bottom:1px solid #e6ebf0;padding:9px}th{background:#eef3f8}
    .gallery{display:grid;grid-template-columns:repeat(auto-fit,minmax(400px,1fr));gap:16px}.gallery img{width:100%;border-radius:8px}
    input{font:inherit;padding:10px;border:1px solid #b5c3cc;border-radius:6px;width:90%;margin:18px 0}
    .status{background:#e6edf4;padding:12px;border-radius:6px}</style>'''
    document += f'<h1>{results.subject}: movement features</h1>'
    document += '<p>Each category CSV contains one measurement per row, retaining task, camera, side, units, observation count, '
    document += 'sample SD, CV, method, source and unavailable-result reasons. Multiple views describe the same task; they are not independent trials.</p>'
    document += '<p class="status">Video-pose measurements and separately labeled recorded clinical measurements. Event estimates need video review. Distances in pixels and image angles are projections. '
    document += 'No camera calibration, whole-body CoM, pressure measurements or clinical scores are inferred. '
    document += 'Blank values mean unavailable, not zero. Open the CSV for each row’s definition, requirements and notes.</p>'
    document += '<nav>' + ''.join(links) + '</nav><h2>Annotated source frames</h2><p>Colored landmarks and region boxes identify the calculation inputs. '
    document += 'Instantaneous angles are labeled separately from clip/bout summaries. Source frame times are video presentation timestamps.</p>'
    document += '<div class="gallery">' + gallery + '</div>'
    document += '<h2>Measurements</h2><input id="filter" placeholder="Filter by metric, task, view, side or status" aria-label="Filter measurement rows">'
    document += ''.join(sections)
    document += '<script>document.querySelector("#filter").addEventListener("input",function(){const q=this.value.toLowerCase();'
    document += 'document.querySelectorAll("tbody tr").forEach(r=>r.hidden=!r.textContent.toLowerCase().includes(q));});</script>'
    document += f'<p>Generated {manifest["generated_at_utc"]}. <a href="manifest.json">Provenance and processing settings</a>.</p></html>'
    (results.output / 'report.html').write_text(document)


def process_subject(subject, args, catalog, annotations):
    root = args.data_root / subject / 'video_pose'
    folders = [folder for folder in sorted(root.glob('ch*/*')) if folder.name in TASKS
               and (folder / 'pose_clean.h5').is_file() and (folder / 'metadata.json').is_file()
               and not (folder / '.pose_publish.json').exists()]
    if args.channels != ['all']:
        channels = {channel if channel.startswith('ch') else 'ch' + channel for channel in args.channels}
        folders = [folder for folder in folders if folder.parent.name in channels]
    if not folders:
        raise FileNotFoundError(f'No completed pose clips for {subject} in {root}; run preprocessing/run_pose_pipeline.py first.')
    output = args.output / subject
    output.mkdir(parents=True, exist_ok=True)
    results = Results(subject, catalog, output)
    subject_config = annotations.get(subject, {})
    clip_configs = subject_config.get('clips', {})
    muscle_config_path = getattr(args, 'muscle_config', DEFAULT_CONFIG)
    muscle_config = json.loads(muscle_config_path.read_text())
    clinical_root = getattr(args, 'clinical_dir', None) or args.data_root / 'Demographic_files'
    anthropometry = read_anthropometry(subject, clinical_root) if not getattr(args, 'no_clinical', False) else {}
    inputs, plots = [], []
    for folder in folders:
        clip = load_clip(folder)
        results.clips.append(clip)
        key = f'{clip["channel"]}/{clip["task"]}'
        config = measurement_config(muscle_config, subject, 'clips', key) | clip_configs.get(key, {})
        config = merge_anthropometry(config, anthropometry)
        before = len(results.rows)
        events, bouts, observations = analyze_gait(results, clip, config)
        theta = analyze_trunk(results, clip, config)
        sway_start = len(results.rows)
        analyze_sway(results, clip, config)
        interval_source = config.get('scored_interval_source')
        if interval_source:
            timing_note = f' Scoring interval from paired trial {interval_source["trial"]}; alignment_status={interval_source["alignment_status"]}; independently_validated={interval_source["independently_validated"]}. Only timing is transferred; feature values use video pose.'
            if interval_source.get('clipped_to_pose'):
                timing_note += ' Mapped scoring interval restricted to this camera pose extent; full paired duration is unavailable in this view.'
            for row in results.rows[sway_start:]:
                row['notes'] += timing_note
        signals = analyze_joints(results, clip, observations, config)
        analyze_arms(results, clip, observations)
        analyze_clearance_proxy(results, clip, observations, config)
        rises = analyze_rises(results, clip, config)
        turns = analyze_turns(results, clip, config)
        analyze_task_annotations(results, clip, config)
        pelvis = center(clip, 'left_hip', 'right_hip')
        shoulders = center(clip, 'left_shoulder', 'right_shoulder')
        series = dict(time_s=clip['times'], source_track_id=clip['ids'], pelvis_u_px=pelvis[:, 0], pelvis_v_px=pelvis[:, 1],
                      shoulder_u_px=shoulders[:, 0], shoulder_v_px=shoulders[:, 1],
                      trunk_image_inclination_degree=theta, **signals)
        for side in ('left', 'right'):
            for landmark in ('ankle', 'heel', 'big_toe', 'wrist'):
                values = point(clip, f'{side}_{landmark}')
                series[f'{side}_{landmark}_u_px'], series[f'{side}_{landmark}_v_px'] = values[:, 0], values[:, 1]
        filename = f'details/{clip["channel"]}_{clip["task"]}_trajectories.csv'
        write_csv(output / filename, [dict(zip(series, values)) for values in zip(*series.values())])
        for row in results.rows[before:]:
            if row['category'].startswith('09.') and not row.get('details_file'):
                row['details_file'] = filename
        if clip['task'] in ('walking', 'sit_to_stand', '360_turn'):
            plot_file = f'details/{clip["channel"]}_{clip["task"]}_review.png'
            plots.append(plot_file)
            plot_signals(output / plot_file, clip, events, rises, turns)
        pose = folder / 'pose_clean.h5'
        inputs.append(dict(clip=key, frames=len(clip['times']), duration_s=float(clip['times'][-1] - clip['times'][0]),
                           pose=str(pose), pose_size=pose.stat().st_size, pose_mtime_ns=pose.stat().st_mtime_ns,
                           source_video=clip['metadata']['source_video'], metadata_sha256=hashlib.sha256((folder / 'metadata.json').read_bytes()).hexdigest(),
                           pose_review_status=clip['metadata'].get('participant_selection', {}).get('review_status'),
                           event_candidates=len(events), candidate_rises=len(rises), candidate_turns=len(turns), measurement_config=config))
        print(f'{subject} {key}: {len(events)} gait events, {len(rises)} rises, {len(turns)} turns, {len(results.rows) - before} measurements', flush=True)
    clinical_provenance = {}
    if not getattr(args, 'no_clinical', False):
        clinical_rows, clinical_provenance = read_clinical(subject, getattr(args, 'clinical_dir', None) or args.data_root / 'Demographic_files')
        mapping = {'Fried frailty phenotype score': (17, 'Fried frailty phenotype score'), 'Clinical Frailty Scale score': (17, 'Clinical Frailty Scale score'), 'Muscle thickness': (18, 'Muscle thickness'), 'Recorded clinical gait speed': (1, 'Gait/walking speed'), 'Recorded grip strength': (19, 'Recorded grip strength')}
        for item in clinical_rows:
            category, metric = mapping[item['feature']]
            if category in catalog and metric in catalog[category]['metrics']:
                results.add(category, metric, item['feature'], item['value'], item['unit'], n=item['n'], status=item['status'], modality='clinical_record', source_clinical=item['source'], source_field=item['source_field'], source_page=item['source_page'], source_status=item['source_status'], method=item['method'], notes=item['notes'])
    complete_catalog(results)
    frame_files = save_frames(results, args.frames)
    for category, entry in catalog.items():
        rows = [row for row in results.rows if row['category'].startswith(f'{category:02d}.')]
        write_csv(output / f'{category:02d}_{slug(entry["title"])}.csv', rows, FIELDS)
    manifest = dict(subject=subject, generated_at_utc=datetime.now(timezone.utc).isoformat(),
                    modalities=sorted({row.get('modality', 'video_pose') for row in results.rows}), category_count=len(catalog), metric_count=sum(len(entry['metrics']) for entry in catalog.values()), clinical_provenance=clinical_provenance,
                    rows=len(results.rows), status_counts=dict(Counter(row['status'] for row in results.rows)),
                    definition_file=str(args.definitions), definition_sha256=hashlib.sha256(args.definitions.read_bytes()).hexdigest(),
                    source_code_sha256={name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                                        for name in ('extract_movement_features.py', 'feature_math.py', 'toe_proxy.py', 'balance_math.py', 'sway_catalog.py', 'sway_math.py', 'sway_models.py', 'sway_extraction.py', 'video_task_features.py', 'muscle_features.py', 'imu_feature_math.py', 'frame_visualization.py', 'clinical_features.py')},
                    annotations_file=str(args.annotations) if args.annotations else None,
                    annotations_sha256=hashlib.sha256(args.annotations.read_bytes()).hexdigest() if args.annotations else None,
                    muscle_config_file=str(muscle_config_path), muscle_config_sha256=hashlib.sha256(muscle_config_path.read_bytes()).hexdigest(), anthropometry=anthropometry,
                    inputs=inputs, annotated_frames=frame_files, review_plots=plots,
                    settings=dict(frame_selection=args.frames, sample_sd_ddof=1, temporal_step_limits_s=[.20, 1.5],
                                  temporal_stride_limits_s=[.7, 2.5], min_projected_walking_bout_s=2.5, toe_proxy=TOE_PROXY_SETTINGS, sway_parameters=SWAY_PARAMETERS, extended_sway_parameters=SWAY_SETTINGS),
                    limits=['No calibration supplied unless explicitly recorded in annotations.',
                            'Each camera is analyzed independently; do not count cameras as independent trials.',
                            'Automatic events and turn intervals are estimates requiring video review.',
                            'No IMU-derived measurements or IMU event times are substituted for video results.',
                            'The 5 Hz cleaned pose filter and pose errors affect excursions and path lengths.',
                            'Pending full-overlay pose review remains a limitation of these outputs.'])
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    if args.html_report:
        write_report(results, frame_files, manifest)
    print(f'Saved {len(catalog)} category CSVs to {output} and {len(frame_files)} annotated JPEGs to {output / "frames"}', flush=True)
    if args.html_report:
        print(f'Saved optional HTML report to {output / "report.html"}', flush=True)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--subjects', '--subject-id', nargs='+', default=['03'], help='03, 003, Sub003, a list, or all')
    parser.add_argument('--data-root', type=Path, default=DEFAULT_DATA, help='Directory containing preprocessed SubXXX folders')
    parser.add_argument('--output', type=Path, default=VIDEO_OUTPUT)
    parser.add_argument('--definitions', type=Path, default=PROJECT / 'moevemnt_features/movement_feature.md')
    parser.add_argument('--clinical-dir', type=Path, help='Reviewed clinical files; default <data-root>/Demographic_files')
    parser.add_argument('--no-clinical', action='store_true', help='Omit recorded clinical measurements')
    parser.add_argument('--channels', nargs='+', default=['all'], help='all or e.g. 1 3 5')
    parser.add_argument('--annotations', type=Path, help='Optional subject/clip event, task and measured calibration JSON')
    parser.add_argument('--muscle-config', type=Path, default=DEFAULT_CONFIG, help='Shared functional power inputs, reviewed geometry and per-subject clips')
    parser.add_argument('--frames', choices=['best', 'all', 'none'], default='best', help='Representative annotated frames per task and metric family')
    parser.add_argument('--html-report', action='store_true', help='Also generate report.html; JPEGs are saved in frames/ independently')
    args = parser.parse_args()
    catalog = read_catalog(args.definitions)
    annotations = json.loads(args.annotations.read_text()) if args.annotations else {}
    subjects = sorted(path.name for path in args.data_root.glob('Sub*') if any(
        (folder / 'metadata.json').is_file() and not (folder / '.pose_publish.json').exists()
        for folder in (path / 'video_pose').glob('ch*/*') if (folder / 'pose_clean.h5').is_file())) if args.subjects == ['all'] else [
        f'Sub{int(subject.lower().removeprefix("sub")):03d}' for subject in args.subjects]
    if not subjects:
        raise FileNotFoundError(f'No subjects with video_pose directories in {args.data_root}')
    for subject in dict.fromkeys(subjects):
        process_subject(subject, args, catalog, annotations)


if __name__ == '__main__':
    main()
