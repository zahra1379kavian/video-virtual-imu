"""Full-resolution image motion for sixteen sets of patches (body and background)."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import os

import cv2
import numpy as np
import pandas as pd

from .inputs import CAMERAS, PARTS, RUN, catalog, inventory, landmarks, pose, torso_size


def centers(xy):
    pairs = [(landmarks(xy, a), landmarks(xy, b), f, w) for a, b, f, w in PARTS.values()]
    origin = np.stack([a + (b - a) * f for a, b, f, _ in pairs])
    vector = np.stack([b - a for a, b, _, _ in pairs])
    return origin, vector


def choose_background(xy, width, height):
    points = xy[np.isfinite(xy).all(2)]
    grid = np.array([(w * width, h * height) for h in [.13, .35, .58, .81] for w in [.12, .34, .66, .88]])
    if not len(points):
        return grid[:3]
    d2 = ((grid[:, None] - points[None]) ** 2).sum(2)
    return grid[np.argsort(np.quantile(d2, .02, axis=1))[-3:]]


def seed(image, origin, vec, trunk, background):
    w = image.shape[1]
    h = image.shape[0]
    points, groups = [], []
    for k, (p, u) in enumerate(zip(np.vstack([origin, background]), np.vstack([vec, np.zeros((len(background), 2))]))):
        if not np.isfinite(p).all():
            continue
        radius = max(6, min(60, trunk * list(PARTS.values())[k][3])) if k < len(PARTS) else 32
        unit = u / max(np.linalg.norm(u), 1)
        extent = .24 * min(np.linalg.norm(u), trunk) if k < len(PARTS) else 0.
        bounds = np.minimum(np.abs(unit) * extent + radius + 3, 115)
        x0, y0 = np.maximum(np.floor(p - bounds).astype(int), 1)
        x1, y1 = np.minimum(np.ceil(p + bounds).astype(int), [w - 1, h - 1])
        if x1 - x0 < 5 or y1 - y0 < 5:
            continue
        box = image[y0:y1, x0:x1]
        mask = np.zeros(box.shape, np.uint8)
        a, b = [tuple(np.round(v).astype(int)) for v in [p - unit * extent - [x0, y0], p + unit * extent - [x0, y0]]]
        cv2.line(mask, a, b, 255, round(2 * radius))
        corners = cv2.goodFeaturesToTrack(box, 36, .015, 3, mask=mask, blockSize=3)
        if corners is not None:
            points.extend(corners[:, 0] + [x0, y0])
            groups.extend([k] * len(corners))
    return np.asarray(points, np.float32).reshape(-1, 2), np.asarray(groups, int)


def rigid_delta(points, next_points, center):
    p = points - center
    q = next_points - center
    dp, dq = p - p.mean(0), q - q.mean(0)
    norm = np.sum(dp * dp)
    if norm < 20:
        return np.r_[np.median(q - p, axis=0), np.nan, np.nan]
    a = np.sum(dp * dq) / norm
    b = np.sum(dp[:, 0] * dq[:, 1] - dp[:, 1] * dq[:, 0]) / norm
    matrix = np.array([[a, -b], [b, a]])
    shift = np.median(q - p @ matrix.T, axis=0)
    return np.r_[shift, np.arctan2(b, a), np.hypot(a, b) - 1]


def flow(previous, image, points, shifts):
    lo = np.maximum(np.floor(np.minimum(points, points + shifts).min(0)).astype(int) - 42, 0)
    hi = np.minimum(np.ceil(np.maximum(points, points + shifts).max(0)).astype(int) + 43, image.shape[::-1])
    region = np.s_[lo[1]:hi[1], lo[0]:hi[0]]
    args = dict(winSize=(17, 17), maxLevel=2, criteria=(3, 16, .02), flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
    a = (points - lo).astype(np.float32)
    b = a + shifts.astype(np.float32)
    moved, ok, err = cv2.calcOpticalFlowPyrLK(previous[region], image[region], a, b, **args)
    back, ok_back, _ = cv2.calcOpticalFlowPyrLK(image[region], previous[region], moved, a.copy(), **args)
    valid = ok[:, 0].astype(bool) & ok_back[:, 0].astype(bool) & (np.linalg.norm(back - a, axis=1) <= .7) & (err[:, 0] < 27)
    return moved + lo, valid


def track(job):
    row, output = job
    file = output / 'tracks' / (row.view_id + '.npz')
    if file.exists():
        return row.view_id, 'cached'
    cv2.setNumThreads(1)
    times, xy = pose(row.pose)
    cap = cv2.VideoCapture(row.source_video, cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
    if not cap.isOpened():
        return row.view_id, 'decode_open_failed'
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not np.isfinite(fps) or fps < 10:
        cap.release()
        return row.view_id, 'invalid_video_rate'
    first = max(0, int(np.floor((row.camera_start_s - .22) * fps)))
    last = min(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), int(np.ceil((row.camera_end_s + .22) * fps)) + 1)
    cap.set(cv2.CAP_PROP_POS_FRAMES, first)
    local = np.arange(first, last) / fps
    if not len(local):
        cap.release()
        return row.view_id, 'no_frames'
    i = np.searchsorted(times, local).clip(1, len(times) - 1)
    near = np.where(np.abs(times[i] - local) < np.abs(times[i - 1] - local), i, i - 1)
    sampled = xy[near].copy()
    sampled[np.abs(times[near] - local) > .7 / fps] = np.nan
    body = torso_size(sampled)
    trunk = np.nanmedian(body)
    if not np.isfinite(trunk) or trunk < 12:
        cap.release()
        return row.view_id, 'no_scaled_torso'
    background = choose_background(sampled[::5], cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    size = len(PARTS) + len(background)
    deltas = np.full((len(local), size, 4), np.nan)
    counts = np.zeros((len(local), size), dtype=np.int16)
    previous, points = None, np.empty((0, 2))
    groups = np.empty(0, dtype=int)
    prev_center = np.full((size, 2), np.nan)
    n = 0
    try:
        for j, landmarks_at_frame in enumerate(sampled):
            ok, frame = cap.read()
            if not ok:
                break
            n += 1
            image = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            origin, vectors = centers(landmarks_at_frame)
            center = np.vstack([origin, background])
            if previous is not None and len(points):
                target_shift = center[groups] - prev_center[groups]
                target_shift = np.nan_to_num(target_shift).clip(-80., 80.)
                next_points, keep = np.empty_like(points), np.zeros(len(points), bool)
                categories = [groups < len(PARTS), *[groups == k for k in range(len(PARTS), size)]]
                for select in categories:
                    if select.any():
                        next_points[select], keep[select] = flow(previous, image, points[select], target_shift[select])
                for k in np.unique(groups[keep]):
                    idx = (groups == k) & keep
                    counts[j, k] = idx.sum()
                    if counts[j, k] >= 4 and np.isfinite(center[k]).all():
                        deltas[j, k] = rigid_delta(points[idx], next_points[idx], prev_center[k])
                points, groups = next_points[keep], groups[keep]
            if j % 5 == 0 or len(points) < 12:
                points, groups = seed(image, origin, vectors, body[j] if np.isfinite(body[j]) else trunk, background)
            previous, prev_center = image, center
    finally:
        cap.release()
    if n < 30:
        return row.view_id, 'short_decode'
    temp = file.with_suffix('.partial.npz')
    np.savez_compressed(temp, times=local[:n] + row.camera_offset_s, xy=sampled[:n], deltas=deltas[:n], counts=counts[:n], fps=fps)
    os.replace(temp, file)
    return row.view_id, 'tracked'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--output', type=type(RUN), default=RUN)
    parser.add_argument('--development', action='store_true')
    args = parser.parse_args()
    output = args.output
    (output / 'tracks').mkdir(parents=True, exist_ok=True)
    if (output / 'manifest.csv').exists():
        manifest = pd.read_csv(output / 'manifest.csv')
    else:
        manifest = inventory(catalog(), output)
    print(manifest.groupby(['task', 'status']).size().to_string(), flush=True)
    ready = manifest[manifest.status.eq('ready')]
    if args.development:
        ready = ready[ready.scope.eq('development')]
    jobs = [(r, output) for r in ready.itertuples(index=False, name='View')]
    # Namedtuples generated by pandas are not portable across spawned workers.
    from types import SimpleNamespace
    jobs = [(SimpleNamespace(**r._asdict()), path) for r, path in jobs]
    receipts = []
    with ProcessPoolExecutor(args.workers) as pool:
        for i, result in enumerate(pool.map(track, jobs), 1):
            receipts.append(result)
            if i % 20 == 0 or i == len(jobs):
                print(f'{i}/{len(jobs)} camera views, latest {result[1]}', flush=True)
    pd.DataFrame(receipts, columns=['view_id', 'tracking_status']).to_csv(output / 'tracking_status.csv', index=False)


if __name__ == '__main__':
    main()
