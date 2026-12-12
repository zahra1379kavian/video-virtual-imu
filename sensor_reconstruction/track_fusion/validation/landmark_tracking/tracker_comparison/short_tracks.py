"""Recover RMS-eligible paired clips shorter than the archived tracker's ten-second input."""
import argparse
import json

import cv2
import h5py
import numpy as np
import pandas as pd

from shin_tracks import OUT, TRACKERS, step1
from sensor_reconstruction.track_fusion.body_model_enhancement.gvhmr_wimusim.trunk_tracking import step1 as upstream


def paired_frames(row, rgb):
    with h5py.File(row['pose']) as h:
        pose_start, pose_end = h['timestamps'][0], h['timestamps'][-1]
    lo = max(pose_start, row['camera_start_s'] - 1.)
    hi = min(pose_end, row['camera_end_s'] + 1.)
    padded = row | dict(camera_start_s=lo, camera_end_s=hi, paired_start_s=lo, paired_end_s=hi)
    images, times, xy, usable, origin, _ = upstream.tracking.read_clip(padded, rgb=rgb)
    select = (times >= row['camera_start_s'] - 1e-8) & (times <= row['camera_end_s'] + 1e-8)
    times = times[select]
    if len(times) < 3 or times[-1] - times[0] < 2.6 or np.max(np.diff(times)) > .12:
        raise ValueError('Insufficient continuous coverage for guarded RMS')
    boundary = max(times[0] - row['camera_start_s'], row['camera_end_s'] - times[-1])
    if boundary > .05 or (times[-1] - times[0]) / (row['camera_end_s'] - row['camera_start_s']) < .95:
        raise ValueError('Paired short clip fails existing coverage or boundary check')
    return images[select], times, xy[select], usable[select], origin


def run(device):
    cv2.setNumThreads(1)
    manifest = pd.read_csv(step1.MANIFEST)
    short = manifest[(manifest.status == 'ready') & ((manifest.paired_end_s - manifest.paired_start_s) < 10)]
    for row in short.to_dict('records'):
        for tracker in TRACKERS:
            archived = step1.TRACKS / tracker / row['view_id'] / 'summary.json'
            receipt = json.loads(archived.read_text())
            if receipt['status'] != 'failed_qc' or '300 frames' not in receipt['error']:
                continue
            folder = OUT / 'short_tracks' / tracker / row['view_id']
            folder.mkdir(parents=True, exist_ok=True)
            if (folder / 'summary.json').exists():
                continue
            try:
                frames, times, xy, usable, origin = paired_frames(row, tracker == 'cotracker')
                if tracker == 'cotracker':
                    model = step1.cotracker(upstream, device)
                    tracks = upstream.tracking.cotracker_tracks(frames, xy, usable, model, device, upstream.SETTINGS)
                elif tracker == 'lk':
                    tracks = upstream.tracking.lk_tracks(frames, times, xy, usable, upstream.SETTINGS)
                else:
                    tracks = dict(displacement_px=upstream.keypoint_displacement(xy, usable))
                metrics, _ = upstream.summarize_signals(times, upstream.signal_displacement(tracks, tracker), xy, usable)
                np.savez_compressed(folder / 'tracks.npz', times=times + row['camera_offset_s'], camera_times=times, xy=xy, usable=usable, crop_origin_px=origin, **tracks)
                receipt.update(metrics, status='completed', frames=len(times), device=device if tracker == 'cotracker' else 'cpu')
                receipt.pop('error', None)
            except ValueError as error:
                receipt.update(status='failed_qc', error=str(error))
            receipt['duration_rule'] = 'At least 2.6 s of paired frames for RMS. Power follows the frozen 10 s window minimum.'
            step1.write_json(folder / 'summary.json', receipt)
            print(row['view_id'], tracker, receipt['status'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='cuda:0')
    run(parser.parse_args().device)
