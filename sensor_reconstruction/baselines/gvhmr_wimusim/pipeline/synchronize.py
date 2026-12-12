"""Estimate session clocks from motion, then prepare source-based matched segments."""

import argparse
from collections import Counter, defaultdict
from itertools import combinations
import json
from pathlib import Path

import av
import h5py
import numpy as np

from .common import POSE_TASKS, code_manifest, sha256, subject_ids, write_csv, write_json
from .snapshot import Snapshot
from .turn_motion import turn_anchor
from .video import recorder_clock
from preprocessing.imu.sensor_video_alignment.align_imu_video import fit_automatic, read_imu, read_pose, segments
from preprocessing.imu.sensor_video_alignment.alignment_provenance import read_clip_provenance


SETTINGS = dict(fit_hz=30, offset_step_s=.005, min_coverage=.8, min_overlap_s=4, min_motion_rad_s=.05, min_correlation=.7, min_peak_margin=.05, peak_separation_s=1, max_gap_s=.1, boundary_s=.2)
ANCHOR_TASKS = {'turn_360', 'sit_to_stand'}


def fit_clock(anchors, tolerance_s=.25, max_drift_ppm=2000, min_span_s=60):
    """Require a unique clock supported by distinct turn and chair-rise clips."""
    if not anchors:
        return dict(status='unresolved', reasons=['No passing direct motion anchors.'], anchors=[])
    epoch = min(row['imu_us'] for row in anchors)
    x = np.array([(row['imu_us'] - epoch) / 1e6 for row in anchors])
    y = np.array([(row['recorder_us'] - epoch) / 1e6 for row in anchors])
    clips = [row['clip'] for row in anchors]
    hypotheses = [(i,) for i in range(len(anchors))] + [(i, j) for i, j in combinations(range(len(anchors)), 2) if clips[i] != clips[j]]
    candidates = {}
    for indices in hypotheses:
        chosen = list(indices)
        span = float(np.ptp(x[chosen]))
        rate = float(np.polyfit(x[chosen], y[chosen], 1)[0]) if span >= min_span_s else 1.0
        if abs(rate - 1) * 1e6 > max_drift_ppm:
            continue
        offset = float(np.mean(y[chosen] - rate * x[chosen]))
        support = tuple(np.flatnonzero(np.abs(y - offset - rate * x) <= tolerance_s))
        if len({clips[i] for i in support}) != len(support):
            continue
        candidates[support] = (offset, rate)
    if not candidates:
        return dict(status='unresolved', reasons=['Motion anchors conflict or cannot distinguish repeated attempts.'], anchors=anchors)
    best = max(len(indices) for indices in candidates)
    winners = [indices for indices in candidates if len(indices) == best]
    if len(winners) != 1:
        return dict(status='unresolved', reasons=['Equally supported incompatible session clocks.'], anchors=anchors)
    indices = list(winners[0])
    span = float(np.ptp(x[indices]))
    assumed = span < min_span_s
    rate = 1.0 if assumed else float(np.polyfit(x[indices], y[indices], 1)[0])
    offset = float(np.mean(y[indices] - rate * x[indices]))
    residual = y[indices] - offset - rate * x[indices]
    tasks = {anchors[i]['task'] for i in indices}
    complete = ANCHOR_TASKS <= tasks and abs(rate - 1) * 1e6 <= max_drift_ppm and max(abs(residual)) <= tolerance_s
    reasons = [] if complete else ['Both 360-turn and sit-to-stand motion must support one session clock within the drift and residual limits.']
    selected = [anchors[i] | dict(residual_s=float(error)) for i, error in zip(indices, residual)]
    return dict(status='estimated' if complete else 'provisional', epoch_us=epoch, offset_s=offset, rate=rate, rate_assumed=assumed, drift_ppm=(rate - 1) * 1e6, anchor_span_s=span, max_residual_s=float(max(abs(residual))), tolerance_s=tolerance_s, max_drift_ppm=max_drift_ppm, anchors=selected, rejected_anchors=[row for i, row in enumerate(anchors) if i not in indices], reasons=reasons, independently_validated=False, timing_uncertainty_s=None)


def motion_anchor(snapshot, record, pose_entry, clip_entry, provenance, clock):
    clean = snapshot.get(record['clean'])
    pose_path = snapshot.get(pose_entry['path'])
    metadata_path = str(Path(pose_entry['path']).parent / 'metadata.json')
    metadata = json.loads(snapshot.get(metadata_path).read_text()) if metadata_path in snapshot.entries else {}
    if metadata.get('subject') != record['subject'] or metadata.get('task') != POSE_TASKS[record['task']] or metadata.get('channel') != Path(pose_entry['path']).parent.parent.name:
        raise ValueError('Pose identity, task or camera differs from its frozen input identity.')
    recorded_stat = metadata.get('source_video_stat', {})
    if any(recorded_stat.get(key) != clip_entry[key] for key in ('size', 'mtime_ns')):
        raise ValueError('Pose metadata does not identify this frozen task video.')
    candidates = []
    if record['task'] == 'turn_360':
        candidates.append(turn_anchor(snapshot, record, pose_path))
    for side, sensor in ([] if record['task'] == 'turn_360' else [('left', '6306'), ('right', '6307')]):
        pose = read_pose(pose_path, dict(kind='thigh_velocity', side=side, sign=1), [], SETTINGS, automatic=True)
        pose['metadata'] = metadata
        if metadata.get('subject', record['subject']) != record['subject'] or metadata.get('task', POSE_TASKS[record['task']]) != POSE_TASKS[record['task']]:
            raise ValueError('Pose identity or task differs from the IMU trial.')
        for axis in 'xyz':
            imu = read_imu(clean, dict(kind='gyro', sensor=sensor, axis=axis, sign=1), [], SETTINGS)
            for local in (False, True):
                fit = fit_automatic(pose, imu, SETTINGS, local=local)
                candidates.append(fit | dict(side=side, sensor=sensor, axis=axis))
    best = max(candidates, key=lambda item: (item['status'] == 'estimated', item.get('correlation', -1)))
    alternatives = [item for item in candidates if item['status'] == 'estimated' and abs(item['offset_s'] - best.get('offset_s', 0)) >= SETTINGS['peak_separation_s']]
    if alternatives:
        best = best | dict(status='unresolved', reasons=['Different thigh/axis signals support incompatible offsets.'])
    report = dict(subject=record['subject'], session=record['session'], trial=record['trial'], task=record['task'], camera=Path(pose_entry['path']).parent.parent.name, clip=clip_entry['path'], pose=pose_entry['path'], source=provenance['source_file'], fit=best, candidates=candidates)
    if best['status'] == 'estimated':
        recorder = clock['recorder_origin_us'] + round((provenance['source_start_s'] + best['offset_s']) * 1e6)
        report.update(imu_us=record['origin_us'], recorder_us=recorder, offset_s=(recorder - record['origin_us']) / 1e6)
        if abs(report['offset_s']) > 7200:
            report['fit'] = best | dict(status='unresolved', reasons=['Motion match is over two hours from the recorder clock; session identity needs review.'])
    return report


def visible_intervals(pose_path, minimum_s=3):
    with h5py.File(pose_path, 'r') as handle:
        times = handle['timestamps'][:]
        if len(times) < 3 or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
            raise ValueError('Visibility requires finite, increasing decoded pose timestamps.')
        names = json.loads(handle.attrs['keypoint_names'])
        joints = [names.index(side + '_' + joint) for side in ('left', 'right') for joint in ('hip', 'knee')]
        valid = handle['flags/usable_raw'][:][:, joints].all(axis=1)
        valid &= ~handle['flags/interpolated'][:][:, joints].any(axis=1)
        valid &= np.isfinite(handle['keypoints/clean_xy'][:][:, joints]).all(axis=(1, 2))
        tracks = handle['track_id'][:]
        valid &= tracks >= 0
    return [(float(times[a]), float(times[b - 1])) for a, b in segments(times, valid, .1, tracks) if times[b - 1] - times[a] >= minimum_s]


def matched_segments(record, provenance, source_clock, session_clock, visibility):
    epoch, offset, rate = session_clock['epoch_us'], session_clock['offset_s'], session_clock['rate']
    available_start = record['origin_us'] if record['task'] == 'turn_360' else record.get('clean_start_us', record['origin_us'])
    start = (epoch - source_clock['recorder_origin_us']) / 1e6 + offset + rate * ((available_start - epoch) / 1e6)
    end = (epoch - source_clock['recorder_origin_us']) / 1e6 + offset + rate * ((record['end_us'] - epoch) / 1e6)
    intervals = [(provenance['source_start_s'] + a, provenance['source_start_s'] + b) for a, b in visibility] if record['task'] == 'walk' else [(start, end)]
    result = []
    for a, b in intervals:
        a, b = max(0, start, a), min(end, b)
        if b - a < 3:
            continue
        imu_start = epoch + round(((source_clock['recorder_origin_us'] - epoch) / 1e6 + a - offset) / rate * 1e6)
        imu_end = epoch + round(((source_clock['recorder_origin_us'] - epoch) / 1e6 + b - offset) / rate * 1e6)
        result.append(dict(subject=record['subject'], session=record['session'], trial=record['trial'], task=record['task'], source=provenance['source_file'], source_start_s=a, source_end_s=b, imu_start_us=imu_start, imu_end_us=imu_end, visibility='continuous usable hips and knees, no interpolated points or identity changes' if record['task'] == 'walk' else 'full IMU recording interval; full task visibility not asserted', complete_trial_in_segment=imu_start <= record['origin_us'] and imu_end >= record['end_us']))
    return result


def run(snapshot, output, subjects=None, tesseract='tesseract', zone='America/Vancouver', reuse_sources=None):
    subjects = subject_ids(subjects)
    if subjects and set(subjects) - set(snapshot.manifest['subjects']):
        raise ValueError('Requested participants are absent from the frozen snapshot.')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    (output / 'clocks').mkdir()
    write_json(output / 'report.json', dict(snapshot=str(snapshot.path), snapshot_sha256=sha256(snapshot.path), complete=False, stage='reading_sources'))
    clocks, provenance_cache, poses, clips, issues, anchors = {}, {}, {}, {}, [], []
    cached_clocks, cached_provenance = {}, {}
    if reuse_sources:
        reuse_sources = Path(reuse_sources)
        cached_report = json.loads((reuse_sources / 'report.json').read_text())
        if cached_report['snapshot_sha256'] != sha256(snapshot.path):
            raise ValueError('Cached source evidence belongs to a different snapshot.')
        cached_clocks = json.loads((reuse_sources / 'recorder_clocks.json').read_text())
        cached_provenance = {(row['subject'], row['camera'], row['task']): row for row in json.loads((reuse_sources / 'source_provenance.json').read_text())}
    selected = set(subjects or snapshot.manifest['subjects'])
    timing = snapshot.get(snapshot.files('timing')[0]['path'])
    for entry in snapshot.files('pose'):
        path = Path(entry['path'])
        poses[entry['subject'], path.parent.parent.name, path.parent.name] = entry
    for entry in snapshot.files('old_clip'):
        path = Path(entry['path'])
        clips[entry['subject'], path.parent.name, path.stem.lower()] = entry
    for entry in snapshot.files('source_video'):
        if entry['subject'] not in selected:
            continue
        path = Path(entry['path'])
        print(f'Recorder clock {entry["subject"]}/{path.name}', flush=True)
        try:
            source = snapshot.get(path)
            cached = cached_clocks.get(str(path))
            if cached and cached.get('source_sha256') == entry['sha256'] and cached['timezone'] == zone:
                clock = cached | dict(reused_evidence=str(reuse_sources))
            else:
                clock = recorder_clock(source, output / 'clocks' / (entry['subject'] + '_' + path.name.replace('.', '_')), zone, tesseract)
            clocks[str(path)] = clock | dict(source=str(path), source_sha256=entry['sha256'])
        except (ValueError, OSError, av.error.FFmpegError, StopIteration) as error:
            issues.append(dict(subject=entry['subject'], source=str(path), stage='recorder_clock', reason=str(error)))
        write_json(output / 'recorder_clocks.json', clocks)
    for key, clip in clips.items():
        subject, camera, task = key
        if subject not in selected or key not in poses:
            continue
        print(f'Verifying source {subject}/{camera}/{task}', flush=True)
        try:
            video = snapshot.get(clip['path'])
            evidence = cached_provenance.get(key) or read_clip_provenance(video, video.parents[2], timing)
            if evidence['status'] != 'auto_verified_clip_source':
                raise ValueError('; '.join(evidence['reasons']))
            source = evidence['source_file']
            # With --copy-all, map the preserved source path back to its manifest identity.
            original = next((path for path, item in snapshot.entries.items() if item.get('copy') and str(snapshot.folder / item['copy']) == source), source)
            if original not in clocks:
                raise ValueError('Verified source has no resolved frozen recorder clock.')
            snapshot.get(original)
            evidence['source_file'] = original
            provenance_cache[key] = evidence
        except (ValueError, OSError) as error:
            issues.append(dict(subject=subject, source=clip['path'], stage='clip_source', reason=str(error)))
        write_json(output / 'source_provenance.json', [{'subject': item[0], 'camera': item[1], 'task': item[2], **value} for item, value in provenance_cache.items()])
    records = [record for record in snapshot.manifest['trials'] if record['subject'] in selected]
    for record in records:
        if record['task'] not in ANCHOR_TASKS:
            continue
        for key, evidence in provenance_cache.items():
            if key[0] != record['subject'] or key[2] != POSE_TASKS[record['task']]:
                continue
            print(f'Motion anchor {record["subject"]}/{record["trial"]}/{key[1]}', flush=True)
            try:
                anchors.append(motion_anchor(snapshot, record, poses[key], clips[key], evidence, clocks[evidence['source_file']]))
            except (ValueError, KeyError, OSError) as error:
                issues.append(dict(subject=record['subject'], source=record['clean'], stage='motion', reason=str(error)))
    sessions, planned = [], []
    cameras = sorted({key[1] for key in clips})
    for subject, session in sorted({(record['subject'], record['session']) for record in records}):
        for camera in cameras:
            relevant = [row for row in anchors if (row['subject'], row['session'], row['camera']) == (subject, session, camera)]
            clock = fit_clock([row for row in relevant if row['fit']['status'] == 'estimated'])
            clock.update(subject=subject, session=session, camera=camera)
            sessions.append(clock)
            if clock['status'] != 'estimated':
                continue
            for record in records:
                if (record['subject'], record['session']) != (subject, session):
                    continue
                key = (subject, camera, POSE_TASKS[record['task']])
                if key not in provenance_cache:
                    continue
                evidence = provenance_cache[key]
                visibility = visible_intervals(snapshot.get(poses[key]['path'])) if record['task'] == 'walk' else []
                for segment in matched_segments(record, evidence, clocks[evidence['source_file']], clock, visibility):
                    segment.update(camera=camera, segment_id=f'{subject}_{record["trial"]}_{camera}_{len(planned):05d}')
                    planned.append(segment)
    write_json(output / 'recorder_clocks.json', clocks)
    write_json(output / 'source_provenance.json', [{'subject': key[0], 'camera': key[1], 'task': key[2], **value} for key, value in provenance_cache.items()])
    write_json(output / 'motion_anchors.json', anchors)
    write_json(output / 'session_clocks.json', sessions)
    write_json(output / 'segments.json', planned)
    write_csv(output / 'segments.csv', planned)
    write_csv(output / 'issues.csv', issues, ['subject', 'source', 'stage', 'reason'])
    report = dict(snapshot=str(snapshot.path), snapshot_sha256=sha256(snapshot.path), code_sha256=code_manifest(), motion_settings=SETTINGS, session_status=dict(Counter(row['status'] for row in sessions)), clock_sources=len(clocks), planned_segments=len(planned), issues=len(issues), complete=bool(sessions) and all(row['status'] == 'estimated' for row in sessions), interpretation='Only clocks with distinct direct turn and sit-to-stand support permit recutting. Provisional or conflicting clocks are retained without export. Camera clocks are estimated separately; no one-hour correction is hard-coded. Source-verified old clips locate motion evidence and visibility only. New cut boundaries come from IMU times intersected with that measured coverage. Automatic correlation does not independently validate timing.')
    write_json(output / 'report.json', report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('snapshot', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--subjects', nargs='+')
    parser.add_argument('--tesseract', default='tesseract')
    parser.add_argument('--timezone', default='America/Vancouver')
    parser.add_argument('--reuse-sources', type=Path, help='Reuse recorder readings and pixel checks from this identical snapshot; file hashes are rechecked')
    args = parser.parse_args()
    run(Snapshot(args.snapshot), args.output, args.subjects, args.tesseract, args.timezone, args.reuse_sources)


if __name__ == '__main__':
    main()
