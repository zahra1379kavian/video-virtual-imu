"""Freeze the development cohort and prepare a timestamped, participant-specific clip."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import av
import h5py
import numpy as np

from .common import HERE, read_csv, sha256, write_csv, write_json


PILOTS = {'Sub029': 'Required pole user', 'Sub032': 'Required walker user', 'Sub036': 'Required walker user', 'Sub030': 'Slow walking case; lowest existing paired-IMU walking speed', 'Sub033': 'Faster comparison case with paired walking and turning'}
AUDIT = HERE / 'Results/GVHMR_WIMUSim/runs/preprocessed_all'
OUTPUT = HERE / 'Results/GVHMR_WIMUSim/runs/pilot_20261027'


def person_boxes(keypoints):
    boxes = []
    for xy in keypoints:
        finite = np.isfinite(xy).all(axis=1)
        points = xy[finite]
        if len(points) < 15:
            raise ValueError('Too few participant keypoints for a reliable crop')
        if finite[:5].sum() < 3 and finite[[5, 6, 11, 12]].all():
            shoulders, hips = xy[[5, 6]].mean(0), xy[[11, 12]].mean(0)
            points = np.vstack([points, shoulders + .6 * (shoulders - hips)])
        boxes.append(np.r_[points.min(axis=0), points.max(axis=0)])
    return np.array(boxes)


def prepare(output, audit):
    output.mkdir(parents=True, exist_ok=True)
    snapshot = json.loads((audit / 'snapshot/snapshot.json').read_text())
    pairs = read_csv(audit / 'paired/pairs.csv')
    for subject in PILOTS:
        tasks = {r['task'] for r in pairs if r['subject'] == subject}
        if not {'walk', 'turn_360'} <= tasks:
            raise ValueError(f'{subject} lacks the required walking and turning pairs')
    cohort = [dict(subject=subject, split='pilot' if subject in PILOTS else 'main', reason=PILOTS.get(subject, 'Held out from procedure development')) for subject in snapshot['subjects']]
    lock = dict(pilot_subjects=sorted(PILOTS), main_subjects=[r['subject'] for r in cohort if r['split'] == 'main'], selection=PILOTS, snapshot_sha256=sha256(audit / 'snapshot/snapshot.json'), selection_uses_fall_labels=False, procedure_frozen=False)
    path = output / 'cohort_lock.json'
    if path.exists() and json.loads(path.read_text()) != lock:
        raise ValueError('Existing cohort lock differs; do not silently reselect participants')
    write_json(path, lock)
    write_csv(output / 'cohort.csv', cohort)
    write_inventory(output, snapshot, sorted(PILOTS))
    print(f'Locked {len(PILOTS)} pilots; {len(lock["main_subjects"])} main participants')


def write_inventory(output, snapshot, subjects):
    trials, sensors = [], {}
    root = Path(snapshot['data_root'])
    for subject in subjects:
        run = next(r['alignment_run'] for r in snapshot['trials'] if r['subject'] == subject)
        for path in sorted((root / subject / 'imu/alignedData' / run).rglob('*.h5')):
            with h5py.File(path) as handle:
                if 'Native' not in handle:
                    continue
                meta = json.loads(handle.attrs['alignment_metadata'])
                camera = meta['reference_camera']
                info = meta['configuration']['cameras'][camera]
                times = handle['Native/timestamps'][:]
                video = root / subject / camera / Path(info['source_video']).name
                pose = root / info['pose_file']
                trials.append(dict(subject=subject, task=meta['task'], condition=meta['condition'], trial=meta['id'], camera=camera, aligned=str(path), video=str(video), pose=str(pose), video_start_s=float(times[0]), video_end_s=float(times[-1]), video_available=video.is_file(), pose_available=pose.is_file(), source_status=handle.attrs.get('status', 'see_clean_source'), validation='pending_reconstruction', alignment_run=run))
                for sid, sensor in handle['Native/Sensors'].items():
                    sensors[sid] = str(sensor.attrs['position'])
    write_csv(output / 'task_inventory.csv', trials)
    write_csv(output / 'sensor_inventory.csv', [dict(sensor=sid, position=name) for sid, name in sorted(sensors.items())])
    print(f'Inventoried {len(trials)} aligned recordings for {len(subjects)} participants')


def prepare_clip(output, subject, start, end, audit, camera=None, task='walk', condition=None):
    output, audit = output.resolve(), audit.resolve()
    if subject not in PILOTS:
        from .study import validate_procedure
        lock = validate_procedure(output)
        if subject not in lock['main_subjects']:
            raise ValueError('Participant is outside the locked main cohort')
    snapshot = json.loads((audit / 'snapshot/snapshot.json').read_text())
    candidates = [r for r in read_csv(output / 'task_inventory.csv') if r['subject'] == subject and r['task'] == task and (condition is None or r['condition'] == condition)]
    if len(candidates) != 1:
        raise ValueError('Select exactly one inventoried trial; specify condition when needed')
    selected = candidates[0]
    record = dict(selected, reference_camera=selected['camera'])
    camera = camera or record['reference_camera']
    root = Path(snapshot['data_root'])
    with h5py.File(record['aligned']) as handle:
        alignment = json.loads(handle.attrs['alignment_metadata'])
        native_times = handle['Native/timestamps'][:]
    from .preprocessed import dataset_path
    configuration = alignment['configuration']['cameras'][camera]
    video = dataset_path(configuration['source_video'], root)
    pose = dataset_path(configuration['pose_file'], root)
    if camera != record['reference_camera'] and not (alignment.get('shared_camera_timeline') and camera in alignment.get('synchronized_cameras', [])):
        raise ValueError('Camera has no saved shared timeline with this aligned IMU')
    if not native_times[0] <= start < end <= native_times[-1]:
        raise ValueError('Clip must lie completely inside the existing paired coverage')
    identities = {r['path']: r for r in snapshot['files']}
    inputs = {str(path): sha256(path) for path in [video, pose, Path(record['aligned'])]}
    for path, digest in inputs.items():
        if path in identities and identities[path]['sha256'] != digest:
            raise ValueError(f'Frozen input changed: {path}')
    suffix = f'_{condition}' if task == 'sway' else ''
    folder = output / f'{subject}_{camera}_{task}{suffix}_{start:g}_{end:g}'
    folder.mkdir(parents=True, exist_ok=False)
    with h5py.File(pose) as handle:
        pose_times = handle['timestamps'][:]
        xy = handle['keypoints/clean_xy'][:, :23]
        usable = handle['flags/usable_raw'][:, :23]
        track = handle['track_id'][:]
    images, timestamps = [], []
    with av.open(str(video)) as container:
        stream = container.streams.video[0]
        stream.thread_count = 2
        container.seek(int(max(0, start - 1) * av.time_base))
        for frame in container.decode(stream):
            time = float(frame.pts * frame.time_base)
            if time >= end:
                break
            if time >= start:
                images.append(frame.to_ndarray(format='rgb24'))
                timestamps.append(time)
    times = np.array(timestamps)
    if len(times) < 32 or np.any(np.diff(times) <= 0) or np.max(np.diff(times)) > 0.1:
        raise ValueError('Clip has insufficient frames, invalid timestamps, or a gap exceeding 0.1 s')
    indices = np.searchsorted(pose_times, times - 1e-6)
    if np.max(np.abs(pose_times[indices] - times)) > 0.002:
        raise ValueError('Decoded video PTS do not match stored pose timestamps')
    if len(np.unique(track[indices])) != 1 or track[indices[0]] < 0:
        raise ValueError('Clip crosses an existing participant track break')
    boxes = person_boxes(xy[indices])
    # GVHMR expects 30 Hz. This is explicit resampling of decoded times, not an inferred source clock.
    model_times = times[0] + np.arange(int(np.floor((times[-1] - times[0]) * 30 + 1e-6)) + 1) / 30
    nearest = np.abs(model_times[:, None] - times).argmin(axis=1)
    height, width = images[0].shape[:2]
    clip = folder / 'input.mp4'
    with av.open(str(clip), 'w') as container:
        stream = container.add_stream('libx264', rate=30)
        stream.width, stream.height, stream.pix_fmt = width, height, 'yuv420p'
        stream.options = {'crf': '18', 'threads': '2', 'preset': 'veryfast'}
        for index in nearest:
            frame = av.VideoFrame.from_ndarray(images[index], format='rgb24')
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    np.savez_compressed(folder / 'timing.npz', source_timestamps=times, source_pose_indices=indices, model_timestamps=model_times, model_source_indices=nearest, bbx_xyxy=np.array(boxes)[nearest], usable=usable[indices][nearest])
    report = dict(subject=subject, task=task, condition=selected['condition'], trial=record['trial'], camera=camera, input=str(clip), aligned=record['aligned'], source_video=str(video), pose=str(pose), requested_interval_s=[start, end], decoded_interval_s=[float(times[0]), float(times[-1])], model_interval_s=[float(model_times[0]), float(model_times[-1])], model_frames=len(model_times), source_frames=len(times), max_resampling_error_s=float(np.max(np.abs(model_times - times[nearest]))), max_source_gap_s=float(np.max(np.diff(times))), input_sha256=inputs, clip_sha256=sha256(clip), timing_sha256=sha256(folder / 'timing.npz'), participant_track=int(track[indices[0]]), status='prepared_for_visual_review', camera_intrinsics='uncalibrated_upstream_estimate', static_camera=True, scope='development_pilot', created_utc=datetime.now(timezone.utc).isoformat())
    report.update(reference_camera=record['reference_camera'], camera_synchronization_basis=alignment.get('camera_synchronization_basis', 'reference_camera_only'), alignment_review='user_confirmed_complete; automated flags retained in source')
    report['encoding'] = dict(codec='libx264', crf=18, preset='veryfast', fps=30)
    report['bbox_rule'] = 'body_and_feet_extent; missing_face_head_margin_0.6_torso; upstream_1.2_crop_expansion'
    report['scope'] = 'development_pilot' if subject in PILOTS else 'main_evaluation'
    write_json(folder / 'clip.json', report)
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'clip'])
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--audit', type=Path, default=AUDIT)
    parser.add_argument('--subject', default='Sub030')
    parser.add_argument('--camera')
    parser.add_argument('--task', choices=['walk', 'turn_360', 'sit_to_stand', 'tug', 'sway'], default='walk')
    parser.add_argument('--condition')
    parser.add_argument('--start', type=float, default=214)
    parser.add_argument('--end', type=float, default=217.2)
    args = parser.parse_args()
    if args.action == 'prepare':
        prepare(args.output, args.audit)
    else:
        prepare_clip(args.output, args.subject, args.start, args.end, args.audit, args.camera, args.task, args.condition)


if __name__ == '__main__':
    main()
