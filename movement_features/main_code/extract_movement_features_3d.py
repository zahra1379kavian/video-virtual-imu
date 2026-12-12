#!/usr/bin/env python3
"""Extract relative movement features from saved D3DP HDF5 outputs, preserving gaps and provenance."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import h5py
import numpy as np

from clinical_features import sha256
from feature_paths import D3DP_OUTPUT
from d3dp_feature_math import BONES, SIDES, angular_velocity, bout_ranges, check_cycles, check_windows, cycle_values, inference_window_breaks, paired_cycle_values, relative_geometry, relative_travel, smooth_pose, symmetric_difference, waveform_correlation
from extract_movement_features import DEFAULT_DATA, load_clip, reviewed_events, write_csv
from feature_math import angle, rise_events, segments, statistics, temporal_observations, walking_events


HERE = Path(__file__).resolve().parent
PUBLICATIONS = dict(d3dp='https://arxiv.org/abs/2303.11579', gait='https://doi.org/10.1038/s41746-025-02211-y', arms='https://pmc.ncbi.nlm.nih.gov/articles/PMC2818433/')
LIMITS = 'Estimated geometric 3D features; accuracy is unvalidated in this cohort. Camera coordinates, learned scale, no global translation or floor. Relative frame uses hip line and pelvis-to-thorax; proxies are not anatomical joint rotations.'
FIELDS = ['subject', 'task', 'channel', 'modality', 'feature', 'measure', 'side', 'value', 'unit', 'n', 'sample_sd', 'status', 'coverage', 'interpolated_fraction', 'recovered_input_fraction', 'start_s', 'end_s', 'event_status', 'details_file', 'source_pose', 'source_pose_sha256', 'method', 'publication', 'notes']
UNSUPPORTED = ['absolute_pelvis_sway', 'walking_distance', 'calibrated_gait_speed', 'sit_to_stand_pelvis_velocity', 'sit_to_stand_power', 'ankle_dorsiflexion', 'foot_progression_angle', 'minimum_toe_clearance', 'margin_of_stability']


def load_d3dp(path):
    with h5py.File(path, 'r') as handle:
        metadata = json.loads(handle['metadata_json'][()])
        names = json.loads(handle.attrs['joint_names'])
        coordinates = handle.attrs.get('coordinate_system', metadata.get('coordinates'))
        if coordinates != 'pelvis_relative_camera_space':
            raise ValueError(f'Expected pelvis-relative camera coordinates, received {coordinates}')
        times, xyz = handle['timestamps'][:], handle['pose/xyz'][:].astype(float)
        valid = handle['pose/valid'][:].astype(bool)
        tracks, labels = handle['track_id'][:], handle['pose/segment_id'][:]
        interpolated = handle['input/interpolated'][:].astype(bool)
        recovered = handle['input/recovered'][:].astype(bool) if 'input/recovered' in handle else np.zeros(interpolated.shape, dtype=bool)
        spread = handle['pose/hypothesis_std'][:].astype(float)
    required = {'pelvis', 'spine', 'thorax'} | {f'{side}_{joint}' for side in SIDES for joint in ['hip', 'knee', 'ankle', 'shoulder', 'elbow', 'wrist']}
    if len(set(names)) != len(names) or not required.issubset(names) or xyz.shape != (len(times), len(names), 3) or spread.shape != xyz.shape:
        raise ValueError('Missing/duplicate D3DP landmarks or inconsistent coordinate dimensions')
    if len(times) < 2 or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError('At least two finite, strictly increasing timestamps are required')
    if valid.shape != times.shape or tracks.shape != times.shape or labels.shape != times.shape or interpolated.shape[0] != len(times) or recovered.shape != interpolated.shape:
        raise ValueError('D3DP masks, labels and timestamps have inconsistent dimensions')
    valid &= np.isfinite(xyz).all(axis=(1, 2)) & (tracks >= 0) & (labels >= 0)
    xyz[~valid] = np.nan
    pairs = {}
    breaks = inference_window_breaks(times, metadata)
    windows = np.cumsum(breaks)
    identities = np.array([pairs.setdefault((int(track), int(label), int(window)), len(pairs)) if usable else -1 for track, label, window, usable in zip(tracks, labels, windows, valid)])
    return dict(path=path, metadata=metadata, names=names, xyz=xyz, times=times, valid=valid, identities=identities, tracks=tracks, interpolated=interpolated, recovered=recovered, spread=spread, window_breaks=breaks)


def load_source_pose(clip):
    source = Path(clip['metadata'].get('source_pose', ''))
    if not source.is_file() or not (source.parent / 'metadata.json').is_file():
        return None, 'source_2d_unavailable'
    if source.name != 'pose_clean.h5' or sha256(source) != clip['metadata'].get('source_pose_sha256'):
        return None, 'source_2d_unmatched_or_not_clean'
    if (source.parent / '.pose_publish.json').exists() or sha256(source.parent / 'metadata.json') != clip['metadata'].get('source_metadata_sha256'):
        return None, 'source_metadata_unmatched_or_publishing'
    original = load_clip(source.parent)
    if not np.array_equal(original['times'], clip['times']) or not np.array_equal(original['ids'], clip['tracks']):
        return None, 'source_timestamps_or_identities_unmatched'
    return original, 'matched_source_2d'


def source_events(clip, original, annotations):
    if clip['task'] != 'walking' or original is None:
        return [], clip['source_status'] if original is None else 'not_applicable'
    config = annotations.get(clip['subject'], {}).get('clips', {}).get(f"{clip['channel']}/{clip['task']}", {})
    if 'events' in config:
        events = reviewed_events(original, config)
    else:
        events, _ = walking_events(original['points'], original['times'], original['ids'], original['names'], config.get('walking_intervals_s'))
    reviewed = bool(events) and all(item.get('reviewed', False) for item in events)
    return events, 'reviewed_video_events' if reviewed else 'candidate_2d_events_need_review'


def add_row(rows, clip, feature, measure, values, unit, side='', method='', publication='', status=None, details_file='', notes=''):
    reason = clip.get('excluded_features', {}).get(feature)
    if reason:
        values, status = [], 'unavailable'
        notes += ' Rejected by source review: ' + reason
    if feature == 'thigh_outward_proxy':
        notes += ' Signed elevation out of torso sagittal plane: atan2(outward, hypot(forward, up)), bounded to -90..90 degrees; not anatomical hip abduction.'
    stats = statistics(values)
    usable = clip['valid']
    status = status or ('estimated_3d_needs_validation' if stats['n'] else 'unavailable')
    row = {key: clip[key] for key in ['subject', 'task', 'channel']}
    row.update(modality='video_pose_3d', feature=feature, measure=measure, side=side, value=stats['mean'], unit=unit, n=stats['n'], sample_sd=stats['sd'], status=status, coverage=float(usable.mean()), event_status=clip['event_status'], details_file=details_file, source_pose=str(clip['path']), source_pose_sha256=clip['sha256'], method=method, publication=publication, notes=(notes + ' ' + LIMITS).strip())
    row.update(interpolated_fraction=float(clip['interpolated'][usable].any(axis=1).mean()) if usable.any() else 0.0, recovered_input_fraction=float(clip['recovered'][usable].any(axis=1).mean()) if usable.any() else 0.0, start_s=float(clip['times'][0]), end_s=float(clip['times'][-1]))
    rows.append(row)
    return row


def extract_clip(clip, output, args, annotations):
    times, identities = clip['times'], clip['identities']
    xyz, filtered = smooth_pose(clip['xyz'], times, identities, args.cutoff_hz)
    signals, wrists, ankles, scale = relative_geometry(xyz, clip['names'])
    config = annotations.get(clip['subject'], {}).get('clips', {}).get(f'{clip["channel"]}/{clip["task"]}', {})
    review = config.get('pose_3d_review', {})
    clip['excluded_features'] = {}
    if review:
        if not review.get('reviewed') or review['source_pose_sha256'] != clip['sha256']:
            raise ValueError('3D feature review must be reviewed and match the exact source pose hash')
        clip['excluded_features'] = review.get('excluded_features', {})
        for name in signals:
            feature = next((name.removeprefix(side + '_') for side in SIDES if name.startswith(side + '_')), name)
            if feature in clip['excluded_features']:
                signals[name][:] = np.nan
    original, clip['source_status'] = load_source_pose(clip)
    events, clip['event_status'] = source_events(clip, original, annotations)
    cycles = check_cycles(temporal_observations(events), times, identities, clip['valid'])
    rises = []
    if clip['task'] == 'sit_to_stand' and original is not None:
        candidates = rise_events(original['points'], original['times'], original['ids'], original['names'])
        rises = check_windows(candidates, times, identities, clip['valid'])
        clip['event_status'] = 'candidate_2d_rise_boundaries_need_review'
    details = Path(clip['subject']) / 'details' / f"{clip['channel']}_{clip['task']}"
    (output / details).mkdir(parents=True, exist_ok=True)
    write_csv(output / details / 'events.csv', events, ['event', 'side', 'frame', 'time_s', 'bout', 'reviewed', 'method'])
    write_csv(output / details / 'cycles.csv', cycles, ['side', 'start_s', 'end_s', 'duration_s', 'reviewed', 'accepted', 'rejection_reason', 'start_frame', 'end_frame'])
    write_csv(output / details / 'rises.csv', rises, ['side', 'start_s', 'end_s', 'duration_s', 'reviewed', 'accepted', 'rejection_reason', 'start_frame', 'end_frame'])
    rows, velocities = [], {}
    for name, signal in signals.items():
        side = next((side for side in SIDES if name.startswith(side + '_')), '')
        feature = name.removeprefix(side + '_') if side else name
        publication = PUBLICATIONS['gait'] if feature == 'knee_flexion' else ''
        signed = feature in ['thigh_forward_proxy', 'thigh_outward_proxy', 'shoulder_pelvis_twist_proxy']
        values = signal[np.isfinite(signal)]
        if signed:
            mean = float(np.degrees(np.arctan2(np.sin(np.radians(values)).mean(), np.cos(np.radians(values)).mean()))) if len(values) else None
            add_row(rows, clip, feature, 'circular_mean', [mean] if mean is not None else [], 'degree', side, 'Circular mean of signed geometric angle', publication, notes=f'{len(values)} contributing frames; n=1 circular summary when available.')
        else:
            add_row(rows, clip, feature, 'mean', values, 'degree', side, 'Mean of geometric angle across available frames', publication)
        if not signed:
            add_row(rows, clip, feature, 'peak', [float(np.max(values))] if len(values) else [], 'degree', side, 'Maximum geometric angle across available frames', publication)
        add_row(rows, clip, feature, 'mean_continuous_bout_ROM', bout_ranges(signal, times, identities, args.min_bout_seconds), 'degree', side, 'Mean unwrapped max-minus-min angle per continuous bout', publication, notes=f'Bouts must span at least {args.min_bout_seconds:g} s; these are not necessarily movement repetitions.')
        velocity = angular_velocity(signal, times, identities, filtered)
        velocities[name] = velocity
        add_row(rows, clip, feature, 'mean_absolute_angular_velocity', np.abs(velocity), 'degree/s', side, 'Gradient of unwrapped angle inside filtered segments; boundary samples excluded', publication, notes='Unavailable when smoothing is disabled or no sufficiently long segment can be filtered.')
        phase, waveforms, retained = cycle_values(signal, times, cycles, side or None, angular=True)
        filename = details / f'{name}_normalized.csv'
        if len(waveforms):
            write_csv(output / filename, [dict(phase_percent=p, mean_degree=m, sample_sd_degree=s, n_cycles=len(waveforms)) for p, m, s in zip(phase, waveforms.mean(axis=0), waveforms.std(axis=0, ddof=1) if len(waveforms) > 1 else np.full(101, np.nan))])
        add_row(rows, clip, feature, 'mean_stride_ROM', np.ptp(waveforms, axis=1), 'degree', side, 'Mean max-minus-min on 101-point same-foot IC-to-IC waveforms', publication, details_file=str(filename) if len(waveforms) else '', notes='Cycles crossing any missing prediction, identity, segment or time gap are excluded. Event candidates require review.')
        if clip['task'] == 'sit_to_stand':
            rise_waveforms = cycle_values(signal, times, rises, angular=True)[1]
            add_row(rows, clip, feature, 'mean_rise_ROM', np.ptp(rise_waveforms, axis=1), 'degree', side, 'Mean max-minus-min within complete candidate 2D seated-to-standing rise intervals', details_file=str(details / 'rises.csv'), notes='Uses source nose/shoulder event candidates; not reviewed seat-off boundaries. Incomplete 3D intervals excluded.')
    for side in SIDES:
        points = wrists[side]
        speed, duration = relative_travel(points, times, identities, args.min_bout_seconds)
        add_row(rows, clip, 'relative_wrist_travel', 'mean_path_speed', [speed] if speed is not None else [], 'leg_length/s', side, 'Sum of wrist increments in rotating torso/hip frame divided by usable duration and fixed median leg length', PUBLICATIONS['arms'], notes=f'Observed duration {duration:g} s; adaptation of pelvis-frame arm travel, not a reduction score.')
        for axis, axis_name in enumerate(['forward', 'right', 'up']):
            excursions = []
            for start, stop in segments(np.isfinite(points).all(axis=1), times, identities):
                if stop - start >= 2 and times[stop - 1] - times[start] >= args.min_bout_seconds:
                    excursions.append(float(np.ptp(points[start:stop, axis])))
            add_row(rows, clip, 'relative_wrist_excursion', axis_name + '_mean_bout_range', excursions, 'leg_length', side, 'Peak-to-peak wrist coordinate per continuous bout in rotating torso/hip frame', PUBLICATIONS['arms'])
        components = [cycle_values(points[:, axis], times, cycles, side)[1] for axis in range(3)]
        trajectory = np.stack(components, axis=2)
        travel = float(np.linalg.norm(np.diff(trajectory.mean(axis=0), axis=0), axis=1).sum()) if len(trajectory) else None
        add_row(rows, clip, 'relative_wrist_travel', 'stride_averaged_trajectory_travel', [travel] if travel is not None else [], 'leg_length', side, 'Total travel of mean 101-point wrist trajectory across ipsilateral strides', PUBLICATIONS['arms'], notes=f'{len(trajectory)} contributing cycles; n=1 averaged-trajectory summary when available.')
    reference_cycles = [cycle for cycle in cycles if cycle['accepted'] and cycle['side'] == 'left']
    left, right = paired_cycle_values(signals['left_knee_flexion'], signals['right_knee_flexion'], times, reference_cycles)
    differences = [symmetric_difference(np.ptp(l), np.ptp(r)) for l, r in zip(left, right)]
    add_row(rows, clip, 'bilateral_knee_ROM_asymmetry', 'mean_paired_stride_index', differences, '%', method='100*abs(ROM_L-ROM_R)/(0.5*(abs(ROM_L)+abs(ROM_R))) in the same left-stride window', notes='Exploratory geometric asymmetry; symmetric at zero; no diagnostic cutoff.')
    correlations = [waveform_correlation(l, r) for l, r in zip(left, right)]
    add_row(rows, clip, 'bilateral_knee_coordination', 'mean_stride_waveform_correlation', correlations, 'r', method='Arithmetic mean Pearson correlation of knee flexion waveforms within the same left-stride window', notes='Exploratory coordination descriptor; constant waveforms excluded.')
    for side, opposite in [('left', 'right'), ('right', 'left')]:
        arm, leg = paired_cycle_values(wrists[side][:, 0], ankles[opposite][:, 0], times, reference_cycles)
        correlations = [waveform_correlation(a, l) for a, l in zip(arm, leg)]
        add_row(rows, clip, 'contralateral_arm_leg_coordination', 'mean_stride_forward_trajectory_correlation', correlations, 'r', side, 'Arithmetic mean Pearson correlation of wrist and opposite ankle forward coordinates within the same left-stride window', notes='Exploratory relative-motion descriptor; not a validated clinical coordination score.')
    arm_differences = []
    for cycle in reference_cycles:
        start, stop = cycle['start_frame'], cycle['end_frame'] + 1
        paths = [wrists[side][start:stop] for side in SIDES]
        if all(np.isfinite(path).all() for path in paths):
            travels = [float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum()) for path in paths]
            arm_differences.append(symmetric_difference(*travels))
    add_row(rows, clip, 'bilateral_arm_travel_asymmetry', 'mean_paired_stride_index', arm_differences, '%', method='100*abs(travel_L-travel_R)/(0.5*(travel_L+travel_R)) within the same left-stride window', notes='Exploratory bilateral trajectory asymmetry; no reduction baseline or diagnostic cutoff.')
    bone_rows = []
    index = {name: i for i, name in enumerate(clip['names'])}
    for a, b in BONES:
        lengths = np.linalg.norm(clip['xyz'][:, index[a]] - clip['xyz'][:, index[b]], axis=1)
        stats = statistics(lengths)
        bone_rows.append(dict(bone=a + '__' + b, mean_training_scale=stats['mean'], sample_sd_training_scale=stats['sd'], cv_percent=stats['cv'], n=stats['n']))
    write_csv(output / details / 'bone_quality.csv', bone_rows)
    bone_cvs = [row['cv_percent'] for row in bone_rows if row['cv_percent'] is not None]
    add_row(rows, clip, 'bone_length_consistency', 'mean_bone_length_CV', bone_cvs, '%', method='Mean sample CV of ten raw predicted bone lengths over available frames', status='quality_indicator' if bone_cvs else 'unavailable', details_file=str(details / 'bone_quality.csv'), notes='Model consistency check; not an accuracy estimate or a clinical feature.')
    hypotheses = clip['metadata'].get('settings', {}).get('hypotheses', clip['metadata'].get('model', {}).get('hypotheses', 1))
    spread = np.linalg.norm(clip['spread'], axis=2).mean(axis=1) / scale
    spread[~clip['valid']] = np.nan
    add_row(rows, clip, 'hypothesis_spread', 'mean_coordinate_spread_norm', spread if hypotheses > 1 else [], 'leg_length', method='Mean joint norm of per-coordinate hypothesis population SD divided by fixed median leg length', status='uncalibrated_quality_indicator' if hypotheses > 1 and clip['valid'].any() else 'unavailable', notes=f'{hypotheses} hypotheses; spread is not an error bound or probability. One hypothesis cannot estimate spread.')
    for feature in UNSUPPORTED:
        add_row(rows, clip, feature, 'requires_additional_measurements', [], '', status='unavailable', notes='Required global translation, subject scale, floor/vertical, foot landmarks or support geometry is absent.')
    comparisons = []
    if original is not None:
        points = {name: original['points'][:, index] for index, name in enumerate(original['names'])}
        for side in SIDES:
            for joint, landmarks in [('knee', ['hip', 'knee', 'ankle']), ('elbow', ['shoulder', 'elbow', 'wrist'])]:
                projected = 180 - angle(*[points[f'{side}_{name}'] for name in landmarks])
                spatial = signals[f'{side}_{joint}_flexion']
                common = np.isfinite(projected) & np.isfinite(spatial)
                difference = spatial[common] - projected[common]
                comparisons.append(dict(joint=joint, side=side, n_common_frames=int(common.sum()), mean_difference_degree=float(difference.mean()) if len(difference) else None, mean_absolute_difference_degree=float(np.abs(difference).mean()) if len(difference) else None, correlation=waveform_correlation(projected[common], spatial[common]) if common.any() else None, interpretation='Projected-versus-spatial difference; 2D is not independent ground truth'))
    write_csv(output / details / 'comparison_2d_3d.csv', comparisons, ['joint', 'side', 'n_common_frames', 'mean_difference_degree', 'mean_absolute_difference_degree', 'correlation', 'interpretation'])
    if args.save_signals:
        signal_rows = []
        for frame, timestamp in enumerate(times):
            row = dict(frame_index=frame, time_s=timestamp, valid_3d=bool(clip['valid'][frame]), analysis_segment_id=int(identities[frame]), filtered=bool(filtered[frame]))
            row.update({name + '_degree': signal[frame] for name, signal in signals.items()})
            row.update({name + '_degree_s': signal[frame] for name, signal in velocities.items()})
            row.update({f'{side}_wrist_{axis_name}_leg_length': wrists[side][frame, axis] for side in SIDES for axis, axis_name in enumerate(['forward', 'right', 'up'])})
            signal_rows.append(row)
        write_csv(output / details / 'signals.csv', signal_rows)
    bouts = segments(clip['valid'], times, identities)
    summary = {key: clip[key] for key in ['subject', 'task', 'channel']}
    summary.update(frames=len(times), valid_frames=int(clip['valid'].sum()), coverage=float(clip['valid'].mean()), max_continuous_seconds=max((float(times[b - 1] - times[a]) for a, b in bouts), default=0), filtered_frames=int(filtered.sum()), candidate_cycles=len(cycles), accepted_cycles=sum(cycle['accepted'] for cycle in cycles), candidate_rises=len(rises), accepted_rises=sum(rise['accepted'] for rise in rises), event_status=clip['event_status'], source_status=clip['source_status'], source_pose=str(clip['path']), source_pose_sha256=clip['sha256'], fixed_leg_length_training_scale=scale if np.isfinite(scale) else None)
    summary['inference_window_breaks'] = int(clip['window_breaks'].sum())
    summary['excluded_features'] = clip['excluded_features']
    return rows, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=DEFAULT_DATA)
    parser.add_argument('--d3dp-root', type=Path, help='Alternative D3DP run containing SubXXX/chN/task/pose_3d.h5')
    parser.add_argument('--subjects', nargs='+', default=['all'])
    parser.add_argument('--cameras', '--channels', nargs='+', default=['all'])
    parser.add_argument('--tasks', nargs='+', default=['all'])
    parser.add_argument('--output', type=Path, default=D3DP_OUTPUT)
    parser.add_argument('--flat-output', action='store_true', help='Write directly into a new empty output directory; used for publishing one canonical refresh')
    parser.add_argument('--input-manifest', type=Path, help='Use the exact jobs from a completed D3DP inference manifest')
    parser.add_argument('--annotations', type=Path, help='Existing video event/interval annotations; otherwise use 2D event candidates')
    parser.add_argument('--cutoff-hz', type=float, default=5, help='4th-order zero-phase position filter within valid segments; zero disables filtering and angular velocities')
    parser.add_argument('--min-bout-seconds', type=float, default=1)
    parser.add_argument('--save-signals', action='store_true', help='Also export frame-level signals; potentially large for the full cohort')
    args = parser.parse_args()
    if args.cutoff_hz < 0 or args.min_bout_seconds <= 0:
        parser.error('Use nonnegative cutoff and positive minimum bout duration')
    selected = None if args.subjects == ['all'] else {f'Sub{int(name.lower().removeprefix("sub")):03d}' for name in args.subjects}
    cameras = None if args.cameras == ['all'] else {f'ch{name.lower().removeprefix("ch")}' for name in args.cameras}
    paths = sorted(args.d3dp_root.glob('Sub*/ch*/*/pose_3d.h5')) if args.d3dp_root else sorted(args.data_root.glob('Sub*/video_pose/d3dp/ch*/*/pose_3d.h5'))
    if args.input_manifest:
        inference = json.loads(args.input_manifest.read_text())
        if len(inference['results']) != len(inference['jobs']) or any(row['status'] not in ['completed', 'already_completed', 'no_valid_segments'] or row.get('video_status') == 'failed' for row in inference['results']):
            parser.error('The D3DP inference manifest is incomplete or contains failed clips')
        paths = sorted(Path(job['output']) for job in inference['jobs'])
    jobs = [path for path in paths if (selected is None or (path.parents[2].name if args.d3dp_root else path.parents[4].name) in selected) and (cameras is None or path.parents[1].name in cameras) and (args.tasks == ['all'] or path.parent.name in args.tasks)]
    if not jobs:
        parser.error('No matching D3DP output files found')
    output = args.output.resolve() if args.flat_output else args.output.resolve() / datetime.now(timezone.utc).strftime('run_%Y%m%dT%H%M%S_%fZ')
    if args.flat_output and output.exists() and any(output.iterdir()):
        parser.error('--flat-output requires a new or empty directory')
    output.mkdir(parents=True, exist_ok=args.flat_output)
    annotations = json.loads(args.annotations.read_text()) if args.annotations else {}
    manifest = dict(status='running', arguments={key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}, source_data_modified=False, limits=LIMITS, publications=PUBLICATIONS, clips=[], errors=[])
    manifest['code_sha256'] = {path.name: sha256(path) for path in [Path(__file__), HERE / 'd3dp_feature_math.py', HERE / 'feature_math.py', HERE / 'extract_movement_features.py']}
    if args.annotations:
        manifest['annotations_sha256'] = sha256(args.annotations)
    if args.input_manifest:
        manifest['inference_manifest_sha256'] = sha256(args.input_manifest)
    all_rows, summaries, by_subject = [], [], {}
    for path in jobs:
        subject = path.parents[2].name if args.d3dp_root else path.parents[4].name
        try:
            before = sha256(path)
            clip = load_d3dp(path)
            clip.update(subject=subject, channel=path.parents[1].name, task=path.parent.name, sha256=before)
            rows, summary = extract_clip(clip, output, args, annotations)
            if sha256(path) != before:
                raise RuntimeError('D3DP output changed during feature extraction; retry after inference completes')
            all_rows.extend(rows)
            by_subject.setdefault(subject, []).extend(rows)
            summaries.append(summary)
            manifest['clips'].append(dict(summary, metadata=clip['metadata']))
            print(f"3D {subject}/{clip['channel']}/{clip['task']}: {summary['valid_frames']}/{summary['frames']} frames, {summary['accepted_cycles']} complete cycles", flush=True)
        except (OSError, KeyError, ValueError, RuntimeError) as error:
            manifest['errors'].append(dict(subject=subject, source_pose=str(path), error=str(error)))
            print(f'3D failed {path}: {error}', flush=True)
    for subject, rows in by_subject.items():
        write_csv(output / subject / 'features_3d.csv', rows, FIELDS)
    write_csv(output / 'features_3d.csv', all_rows, FIELDS)
    write_csv(output / 'coverage.csv', summaries, ['subject', 'task', 'channel', 'frames', 'valid_frames', 'coverage', 'max_continuous_seconds', 'inference_window_breaks', 'filtered_frames', 'candidate_cycles', 'accepted_cycles', 'candidate_rises', 'accepted_rises', 'event_status', 'source_status', 'fixed_leg_length_training_scale', 'source_pose', 'source_pose_sha256'])
    manifest['status'] = 'completed_with_errors' if manifest['errors'] else 'complete'
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2, allow_nan=False) + '\n')
    print(f'D3DP features: {output}', flush=True)
    return int(bool(manifest['errors']))


if __name__ == '__main__':
    raise SystemExit(main())
