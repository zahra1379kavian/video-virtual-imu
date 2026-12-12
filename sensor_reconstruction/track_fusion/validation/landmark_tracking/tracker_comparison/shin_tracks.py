"""Measure mid-shin displacement at the same decoded timestamps as the archived torso tracks."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path
import sys
import time

import av
import cv2
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import run_standing as step1

OUT = step1.OUTPUT / 'tracker_comparison'
SHINS = OUT / 'shin_tracks'
TRACKERS = ['lk', 'cotracker', 'keypoints']


def torso_folder(tracker, view):
    short = OUT / 'short_tracks' / tracker / view
    return short if (short / 'summary.json').is_file() else step1.TRACKS / tracker / view


def points_on_shin(joints, n):
    knee, ankle = joints
    along = ankle - knee
    across = np.array([-along[1], along[0]])
    u, v = np.meshgrid(np.linspace(.32, .68, n), np.linspace(-.065, .065, n))
    return (knee + u[..., None] * along + v[..., None] * across).astype('float32')


def track_lk(frames, joints, good, times):
    xy = np.full((len(times), 2), np.nan)
    points = None
    previous = None
    centre = np.zeros(2)
    last = -np.inf
    params = dict(winSize=(21, 21), maxLevel=3, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, .01))
    for i, rgb in enumerate(frames):
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        if points is not None:
            forward, ok, _ = cv2.calcOpticalFlowPyrLK(previous, gray, points, None, **params)
            reverse, back, _ = cv2.calcOpticalFlowPyrLK(gray, previous, forward, None, **params)
            keep = (ok[:, 0] & back[:, 0]).astype(bool) & (np.linalg.norm(reverse[:, 0] - points[:, 0], axis=1) < .3)
            if keep.sum() >= 5:
                centre += np.median((forward - points)[keep, 0], axis=0)
                xy[i] = centre
                points = forward[keep]
            else:
                points = None
        if good[i] and (points is None or times[i] - last >= 2):
            grid = points_on_shin(joints[i], 2)
            mask = np.zeros(gray.shape, 'uint8')
            cv2.fillConvexPoly(mask, np.rint(grid[[0, 0, 1, 1], [0, 1, 1, 0]]).astype('int32'), 255)
            points = cv2.goodFeaturesToTrack(gray, 300, .01, 3, mask=mask, blockSize=3)
            if i == 0 and points is not None and len(points) >= 5:
                xy[i] = 0
            last = times[i]
        previous = gray
    return xy


def prepare(row, scratch):
    cv2.setNumThreads(1)
    view = row.view_id
    meta = SHINS / f'{view}.json'
    receipts = {k: torso_folder(k, view) for k in TRACKERS}
    ok = [k for k, folder in receipts.items() if (folder / 'summary.json').exists() and json.loads((folder / 'summary.json').read_text())['status'] == 'completed']
    if meta.exists():
        previous = json.loads(meta.read_text())
        needs_pixels = 'cotracker' in ok and previous['status'] == 'prepared' and not (SHINS / f'{view}_co.npz').exists()
        if previous['trackers'] == ok and (not needs_pixels or (scratch / (view + '.npy')).exists()):
            return
    info = dict(view_id=view, trackers=ok)
    if ok:
        folder = receipts[ok[0]]
        with np.load(folder / 'tracks.npz') as tracks:
            times = tracks['times']
            stamps = tracks['camera_times']
            xy = tracks['xy'] + tracks['crop_origin_px']
            usable = tracks['usable']
        legs = [[13, 15], [14, 16]]
        masks = [usable[:, k].all(1) & np.isfinite(xy[:, k]).all((1, 2)) for k in legs]
        leg = int(masks[1].sum() > masks[0].sum())
        joints, good = xy[:, legs[leg]], masks[leg]
        info.update(side=['left', 'right'][leg], pose_fraction=float(good.mean()))
        if good.mean() >= .9:
            centres = joints.mean(1)
            keypoints = np.where(good[:, None], centres, np.nan)
            data = dict(times=times, keypoints=keypoints)
            need_rgb = 'cotracker' in ok or 'lk' in ok
            if need_rgb:
                mid = centres[good]
                radius = max(32, int(np.ceil(.40 * np.median(np.linalg.norm(joints[good, 1] - joints[good, 0], axis=1)))))
                lo = np.floor(mid.min(0) - radius).astype(int).clip(0)
                hi = np.ceil(mid.max(0) + radius).astype(int)
                frames = []
                with av.open(row.source_video) as container:
                    stream = container.streams.video[0]
                    stream.thread_count = 2
                    hi = np.minimum(hi, [stream.width, stream.height])
                    container.seek(int(max(0, stamps[0] - 1) / float(stream.time_base)), stream=stream)
                    for frame in container.decode(stream):
                        stamp = float(frame.pts * frame.time_base)
                        if stamp < stamps[0] - 1e-6:
                            continue
                        if stamp > stamps[-1] + 1e-6:
                            break
                        if len(frames) >= len(stamps) or abs(stamps[len(frames)] - stamp) > 1e-6:
                            raise ValueError('Decoded shin and torso clocks differ for ' + view)
                        frames.append(frame.to_ndarray(format='rgb24')[lo[1]:hi[1], lo[0]:hi[0]].copy())
                if len(frames) != len(stamps):
                    raise ValueError('Incomplete decoded shin coverage for ' + view)
                if 'lk' in ok:
                    data['lk'] = track_lk(frames, joints - lo, good, times)
                if 'cotracker' in ok:
                    i = np.flatnonzero(good)[0]
                    points = points_on_shin(joints[i] - lo, 5).reshape(-1, 2)
                    # A fixed native crop avoids inducing displacement by following the leg with the frame.
                    shape = np.array([frames[0].shape[1], frames[0].shape[0]])
                    scale = 159 / (shape - 1)
                    pixels = np.stack([cv2.resize(f, (160, 160), interpolation=cv2.INTER_LINEAR) for f in frames])
                    np.save(scratch / (view + '.npy'), pixels)
                    data.update(query=points * scale, query_frame=i, scale=scale)
            np.savez_compressed(SHINS / f'{view}.npz', **data)
            info.update(status='prepared')
        else:
            info.update(status='insufficient_shin_landmarks')
    else:
        info.update(status='no_accepted_torso')
    step1.write_json(meta.with_suffix('.tmp'), info)
    meta.with_suffix('.tmp').replace(meta)


def run_co(rows, scratch, device):
    import torch
    from sensor_reconstruction.track_fusion.body_model_enhancement.gvhmr_wimusim.trunk_tracking import step1 as upstream
    torch.set_num_threads(1)
    model = step1.cotracker(upstream, device)
    model.interp_shape = model.model.model_resolution = (160, 160)
    pending = {row.view_id for row in rows}
    done = 0
    while pending:
        available = [v for v in sorted(pending) if (SHINS / f'{v}.json').exists()]
        if not available:
            time.sleep(2)
        for view in available:
            meta = json.loads((SHINS / f'{view}.json').read_text())
            pending.remove(view)
            target = SHINS / f'{view}_co.npz'
            if meta['status'] != 'prepared' or 'cotracker' not in meta['trackers'] or target.exists():
                continue
            with np.load(SHINS / f'{view}.npz') as d:
                query, start, scale = d['query'].astype('float32'), int(d['query_frame']), d['scale']
            pixels = np.load(scratch / (view + '.npy'), mmap_mode='r')
            xy = np.full((len(pixels), 2), np.nan)
            initial = query.copy()
            alive = np.ones(len(query), bool)
            with torch.inference_mode():
                for i in range(start, len(xy) - 1, 119):
                    x = torch.from_numpy(pixels[i:i + 120].copy()).permute(0, 3, 1, 2)[None].to(device, torch.float32)
                    q = np.column_stack([np.zeros(len(query)), query]).astype('float32')
                    tracks, vis = model(x, queries=torch.from_numpy(q)[None].to(device))
                    points, visible = tracks[0].cpu().numpy(), vis[0].cpu().numpy() & alive
                    for j, seen in enumerate(visible):
                        if seen.sum() >= 5:
                            xy[i + j] = np.median((points[j, seen] - initial[seen]) / scale, axis=0)
                    alive &= visible[-1]
                    query = points[-1]
            with target.with_suffix('.tmp').open('wb') as f:
                np.savez_compressed(f, cotracker=xy)
            target.with_suffix('.tmp').replace(target)
            done += 1
            if done % 10 == 0:
                print(f'Finished {done} CoTracker shin clips on {device}', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=['prepare', 'cotracker'])
    p.add_argument('--scratch', type=Path, required=True)
    p.add_argument('--workers', type=int, default=5)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--shard', type=int, default=0)
    p.add_argument('--shards', type=int, default=1)
    args = p.parse_args()
    table = pd.read_csv(step1.MANIFEST)
    rows = list(table[table.status == 'ready'].to_dict('records'))[args.shard::args.shards]
    from types import SimpleNamespace
    rows = [SimpleNamespace(**row) for row in rows]
    SHINS.mkdir(parents=True, exist_ok=True)
    args.scratch.mkdir(parents=True, exist_ok=True)
    if args.stage == 'prepare':
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for i, _ in enumerate(pool.map(partial(prepare, scratch=args.scratch), rows), 1):
                if i % 20 == 0:
                    print(f'Prepared {i}/{len(rows)} shin views', flush=True)
    else:
        run_co(rows, args.scratch, args.device)


if __name__ == '__main__':
    main()
