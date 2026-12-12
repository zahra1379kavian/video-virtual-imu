"""Rank continuous participant tracks using video evidence, before IMU agreement is seen."""

import argparse
import json
from pathlib import Path

import av
import h5py
import numpy as np

from .common import read_csv, write_json
from .pilot import AUDIT, OUTPUT
from .preprocessed import dataset_path


def rank_trial(trial, root):
    with h5py.File(trial['aligned']) as handle:
        alignment = json.loads(handle.attrs['alignment_metadata'])
        native = handle['Native/timestamps'][:]
    candidates = []
    for camera, config in sorted(alignment['configuration']['cameras'].items()):
        if camera != alignment['reference_camera'] and not (alignment.get('shared_camera_timeline') and camera in alignment.get('synchronized_cameras', [])):
            continue
        pose, video = [dataset_path(config[key], root) for key in ['pose_file', 'source_video']]
        if not pose.is_file() or not video.is_file():
            continue
        with av.open(str(video)) as container:
            width, height = container.streams.video[0].width, container.streams.video[0].height
        with h5py.File(pose) as handle:
            times = handle['timestamps'][:]
            xy = handle['keypoints/clean_xy'][:, :23]
            usable = handle['flags/usable_raw'][:, :23]
            tracks = handle['track_id'][:]
        finite = np.isfinite(xy).all(2)
        # Optional facial/toe landmarks may be absent even in a clear whole-body view.
        core = [5, 6, 11, 12, 13, 14, 15, 16]
        available = (finite.sum(1) >= 15) & finite[:, core].all(1) & (tracks >= 0)
        available &= (times >= native[0]) & (times < native[-1] - 1 / 30)
        breaks = np.r_[True, (np.diff(tracks) != 0) | (np.diff(times) > .1) | (available[1:] != available[:-1]), True]
        edges = np.flatnonzero(breaks)
        inside = finite & (xy[:, :, 0] > width * .01) & (xy[:, :, 0] < width * .99) & (xy[:, :, 1] > height * .01) & (xy[:, :, 1] < height * .99)
        for start, end in zip(edges[:-1], edges[1:]):
            if not available[start] or end - start < 45:
                continue
            duration = float(times[end - 1] + 1 / 30 - times[start])
            coverage = duration / (native[-1] - native[0])
            visibility = float(inside[start:end, core].mean())
            confidence = float(usable[start:end, core].mean())
            hips = xy[start:end, [11, 12]].mean(1)
            body_height = np.nanmax(xy[start:end, :, 1], axis=1) - np.nanmin(xy[start:end, :, 1], axis=1)
            excursion = float(np.linalg.norm(np.percentile(hips, 95, axis=0) - np.percentile(hips, 5, axis=0)) / np.median(body_height))
            candidates.append(dict(subject=trial['subject'], task=trial['task'], condition=trial['condition'], camera=camera, start_s=float(times[start]), end_s=float(times[end - 1] + 1 / 30), duration_s=duration, coverage=float(coverage), core_inside_fraction=visibility, core_usable_fraction=confidence, pelvis_image_excursion_body_heights=excursion, score=float(coverage * visibility * confidence), participant_track=int(tracks[start])))
    return sorted(candidates, key=lambda row: (-row['score'], row['camera'], row['start_s']))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--audit', type=Path, default=AUDIT)
    parser.add_argument('--tasks', nargs='+', default=['turn_360', 'sit_to_stand', 'tug', 'sway'])
    args = parser.parse_args()
    root = Path(json.loads((args.audit / 'snapshot/snapshot.json').read_text())['data_root'])
    rows = []
    for trial in read_csv(args.output / 'task_inventory.csv'):
        if trial['task'] not in args.tasks:
            continue
        ranked = rank_trial(trial, root)
        rows.append(dict(subject=trial['subject'], task=trial['task'], condition=trial['condition'], candidates=ranked[:10], status='requires_visual_review' if ranked else 'no_continuous_track'))
        print(trial['subject'], trial['task'], trial['condition'], ranked[0] if ranked else 'NO CANDIDATE', flush=True)
    write_json(args.output / 'ranked_candidates.json', rows)


if __name__ == '__main__':
    main()
