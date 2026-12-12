"""Run resumable GPU shards of AllTracker on the clock-checked standing manifest."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
from time import monotonic

import cv2
import numpy as np
import pandas as pd

from run_standing import HERE, MANIFEST, sha256
from alltracker_tracking import CONFIDENCE, ITERATIONS, SIZE, WINDOW, load_model, torso_tracks
from sensor_reconstruction.track_fusion.body_model_enhancement.gvhmr_wimusim.trunk_tracking import step1 as upstream
from sensor_reconstruction.track_fusion.body_model_enhancement.gvhmr_wimusim.trunk_tracking import trunk_tracking as tracking

sys.path.insert(0, str(HERE / 'tracker_comparison'))
from short_tracks import paired_frames


def decode(row):
    if sha256(Path(row['source_video'])) != row['video_sha256'] or sha256(Path(row['pose'])) != row['pose_sha256']:
        raise OSError('Video or pose differs from the manifest')
    if row['paired_end_s'] - row['paired_start_s'] < 10:
        return paired_frames(row, rgb=True)
    return tracking.read_clip(row, rgb=True)[:5]


def torso_geometry(xy, usable):
    torso = xy[:, tracking.TORSO]
    valid = usable[:, tracking.TORSO].all(1) & np.isfinite(torso).all((1, 2))
    shoulder, pelvis = torso[:, :2].mean(1), torso[:, 2:].mean(1)
    length = np.median(np.linalg.norm(shoulder[valid] - pelvis[valid], axis=1))
    height = np.linalg.norm(xy[:, 0] - xy[:, [15, 16]].mean(1), axis=1)
    estimated = not np.isfinite(height).any()
    if estimated:
        head = shoulder + upstream.SETTINGS['missing_head_trunk_fraction'] * (shoulder - pelvis)
        height = np.linalg.norm(head - xy[:, [15, 16]].mean(1), axis=1)
    height = np.nanmedian(height) if np.isfinite(height).any() else np.nan
    return dict(trunk_length_px=float(length) if np.isfinite(length) and length > 0 else None, body_height_px=float(height) if np.isfinite(height) and height > 0 else None, body_height_estimated=estimated)


def reusable(folder, identity):
    receipt = folder / 'summary.json'
    if not receipt.is_file():
        return False
    previous = json.loads(receipt.read_text())
    if previous['identity'] != identity:
        raise ValueError('Tracking configuration changed for ' + folder.name + '. Use a new output directory.')
    return previous['status'] == 'failed_qc' or (previous['status'] == 'completed' and (folder / 'tracks.npz').is_file())


def view_identity(row, config):
    keys = ['video_sha256', 'pose_sha256', 'camera_start_s', 'camera_end_s', 'camera_offset_s']
    return config | {key: row[key] for key in keys}


def save_view(folder, row, identity, decoded, model, device, native):
    start = monotonic()
    folder.mkdir(parents=True, exist_ok=True)
    receipt = {key: row[key] for key in ['view_id', 'subject', 'scope', 'condition', 'camera']}
    receipt.update(tracker='alltracker', identity=identity, device=device, gpu=os.environ.get('CUDA_VISIBLE_DEVICES', device))
    try:
        images, times, xy, usable, origin = decoded.result()
        result = torso_tracks(model, images, xy, usable, identity['minimum_band_points'], native)
        receipt.update(torso_geometry(xy, usable), frames=len(times), query_frame=result['query_frame'])
        for index, band in enumerate(['shoulder', 'pelvis']):
            receipt[band + '_tracked_fraction'] = float(np.isfinite(result['displacement_px'][:, index]).all(1).mean())
            receipt[band + '_median_points'] = float(np.median(result['band_points'][:, index]))
        temporary = folder / 'tracks.tmp.npz'
        np.savez_compressed(temporary, times=times + row['camera_offset_s'], camera_times=times, xy=xy, usable=usable, crop_origin_px=origin, **result)
        temporary.replace(folder / 'tracks.npz')
        receipt['status'] = 'completed'
    except ValueError as error:
        receipt.update(status='failed_qc', error=str(error))
    except (OSError, RuntimeError, cv2.error) as error:
        receipt.update(status='failed_runtime', error=str(error))
    receipt['elapsed_s'] = monotonic() - start
    upstream.write_json(folder / 'summary.json', receipt)
    return receipt


def run(args):
    cv2.setNumThreads(1)
    repo, checkpoint = args.repo.resolve(), args.checkpoint.resolve()
    if subprocess.check_output(['git', '-C', str(repo), 'status', '--porcelain'], text=True):
        raise ValueError('AllTracker upstream checkout has local changes')
    commit = subprocess.check_output(['git', '-C', str(repo), 'rev-parse', 'HEAD'], text=True).strip()
    files = [Path(__file__), HERE / 'alltracker_tracking.py', HERE / 'step2/short_tracks.py', Path(tracking.__file__)]
    config = dict(model_commit=commit, checkpoint_sha256=sha256(checkpoint), code={path.name: sha256(path) for path in files}, model_size='native' if args.native_resolution else SIZE, confidence=CONFIDENCE, window=WINDOW, iterations=ITERATIONS, precision='float32', minimum_band_points=upstream.SETTINGS['minimum_band_points'])
    rows = pd.read_csv(args.manifest).query('status == "ready"').sort_values('view_id')
    if rows.view_id.duplicated().any():
        raise ValueError('Manifest contains duplicate view IDs')
    if args.views:
        rows = rows.set_index('view_id', drop=False).loc[args.views]
    rows = rows.iloc[args.shard::args.shards].to_dict('records')
    root = args.output / 'tracks/alltracker'
    pending = [(row, view_identity(row, config), root / row['view_id']) for row in rows]
    pending = [item for item in pending if not reusable(item[2], item[1])]
    print(f'Shard {args.shard + 1}/{args.shards}: {len(pending)} pending of {len(rows)} on {args.device}', flush=True)
    if not pending:
        return
    model = load_model(repo, checkpoint, args.device)
    failures = []
    with ThreadPoolExecutor(max_workers=1) as cpu:
        decoded = cpu.submit(decode, pending[0][0])
        for index, (row, identity, folder) in enumerate(pending, 1):
            current = decoded
            if index < len(pending):
                decoded = cpu.submit(decode, pending[index][0])
            result = save_view(folder, row, identity, current, model, args.device, args.native_resolution)
            print(f"{index}/{len(pending)} {row['view_id']} {result['status']} {result['elapsed_s']:.1f}s {result.get('error', '')}", flush=True)
            if result['status'] == 'failed_runtime':
                failures.append(row['view_id'])
    if failures:
        raise RuntimeError('Retryable tracking failures: ' + ', '.join(failures))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, default=MANIFEST)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--native-resolution', action='store_true')
    parser.add_argument('--shard', type=int, default=0)
    parser.add_argument('--shards', type=int, default=1)
    parser.add_argument('--views', nargs='+')
    args = parser.parse_args()
    if not 0 <= args.shard < args.shards:
        parser.error('Shard must be between 0 and shards minus one')
    run(args)
