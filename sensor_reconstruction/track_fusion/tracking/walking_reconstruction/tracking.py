"""Full walking clips, using moving upper-body and foot crops on the checked camera clock."""

import argparse
from fcntl import LOCK_EX, LOCK_NB, flock
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pandas as pd
import torch

from motion import FEET, INDEX, TRUNK, interp, projection
from shared.inputs import PARTS, RUN, STORAGE, landmarks, torso_size
from shared.tracking import centers, seed
from tracker_benchmark.tracker_pilot import SIZE, cotracker, deltas, load_model, upstream

HERE = Path(__file__).resolve().parent
GROUPS = [TRUNK, list(FEET.values())]
CHUNK = 48


def crop_geometry(xy, joints):
    hip = landmarks(xy, [11, 12])
    upper = landmarks(xy, [5, 6])
    feet = landmarks(xy, [19, 22])
    pivots = [.25 * hip + .75 * upper, feet]
    torso = np.nanmedian(torso_size(xy))
    basis = projection(xy, joints)
    if basis:
        axes, _ = basis
        projected = (joints - joints[:, [0]]) @ axes.T
        shoulder = projected[:, [16, 17]].mean(1)
        scale = torso_size(xy) / np.linalg.norm(shoulder, axis=1).clip(.1)
        anchors = [.75 * shoulder, projected[:, [10, 11]].mean(1)]
        for i, anchor in enumerate(anchors):
            predicted = hip + anchor * scale[:, None]
            pivots[i] = np.where(np.isfinite(predicted), predicted, pivots[i])
    result = []
    for pivot, width in zip(pivots, [2.2, 2.2]):
        good = np.isfinite(pivot).all(1)
        if good.any():
            pivot = interp(np.arange(len(xy)), np.flatnonzero(good), pivot[good])
        result.append((np.nan_to_num(pivot), int(np.clip(torso * width, 96, 960))))
    return result


def estimate(frames, coords, origins, side, sites, model, dense, device):
    scale = SIZE / side
    p, vec = centers((coords[0] - origins[0]) * scale)
    p[[i for sid, i in INDEX.items() if sid not in sites]] = np.nan
    gray = cv2.cvtColor(frames[0], cv2.COLOR_RGB2GRAY)
    span = np.nan_to_num(torso_size(coords[:1])[0] * scale, nan=100.)
    points, groups = seed(gray, p, vec, span, np.empty((0, 2)))
    if len(points) < 4:
        return {}
    queries = np.column_stack([np.zeros(len(points)), points]).astype(np.float32)
    video = torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2)[None].float()
    with torch.inference_mode():
        estimates = {}
        if model is not None:
            pos, vis = model(video.to(device), queries=torch.from_numpy(queries)[None].to(device))
            estimates['cotracker'] = deltas(pos[0].cpu().numpy(), vis[0].cpu().numpy().astype(bool), groups)
        flow, confidence, _, _ = dense.forward_sliding(video, iters=4)
    pixels = np.unique(np.column_stack([groups, np.rint(points).astype(int).clip(0, SIZE - 1)]), axis=0)
    ids, x, y = pixels.T
    vectors = flow[0].numpy()[:, :, y, x].transpose(0, 2, 1)
    seen = confidence[0, :, 1].numpy()[:, y, x] > .1
    seen[0] = True
    alltracker = deltas(vectors + pixels[:, 1:], seen, ids)
    origin_shift = np.diff(origins, axis=0, prepend=origins[:1])[:, None]
    estimates['alltracker'] = alltracker
    return {name: delta / scale + origin_shift for name, delta in estimates.items()}


def track(row, output, model, dense, device):
    with np.load(RUN / 'tracks' / (row.view_id + '.npz')) as f:
        xy, times, fs = f['xy'], f['times'], float(f['fps'])
    with np.load(Path(row.frozen_clip) / 'simulation/kinematics.npz') as f:
        joints = interp(times, f['times'], f['joints'])
    geometry = crop_geometry(xy, joints)
    cap = cv2.VideoCapture(row.source_video, cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
    cap.set(cv2.CAP_PROP_POS_FRAMES, round((times[0] - row.camera_offset_s) * fs))
    tracks = {name: np.full((len(times), len(PARTS), 2), np.nan, np.float32) for name in ['cotracker', 'alltracker']}
    crops = [[], []]
    last = 0
    try:
        for j in range(len(times)):
            ok, frame = cap.read()
            if not ok:
                raise OSError(f'Frame {j} missing in {row.view_id}')
            for i, (pivot, side) in enumerate(geometry):
                origin = np.rint(pivot[j] - side / 2)
                affine = np.column_stack([np.eye(2), -origin]) * (SIZE / side)
                crop = cv2.warpAffine(frame, affine, (SIZE, SIZE))
                crops[i].append(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
            if len(crops[0]) < CHUNK and j + 1 < len(times):
                continue
            for i, (pivot, side) in enumerate(geometry):
                if j - last >= 2:
                    origins = np.rint(pivot[last:j + 1] - side / 2)
                    predictions = estimate(crops[i], xy[last:j + 1], origins, side, GROUPS[i], model, dense, device)
                    ids = [INDEX[s] for s in GROUPS[i]]
                    for name, delta in predictions.items():
                        tracks[name][last + 1:j + 1, ids] = delta[1:, ids]
                crops[i] = crops[i][-1:]
            last = j
    finally:
        cap.release()
    temp = output.with_suffix('.partial.npz')
    np.savez_compressed(temp, times=times, **tracks)
    temp.replace(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cohort', choices=['development', 'evaluation'], required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--reverse', action='store_true', help='Process the queue from its other end on a second GPU.')
    args = parser.parse_args()
    output = HERE / 'results/neural_tracks'
    output.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    ready = pd.read_csv(RUN / 'manifest.csv').query("task == 'walk' and status == 'ready' and scope == @args.cohort")
    model = cotracker(upstream, args.device)
    dense = load_model(STORAGE / 'upstream/alltracker', STORAGE / 'upstream/checkpoints/alltracker.pth', args.device)
    queue = ready.to_dict('records')
    if args.reverse:
        queue.reverse()
    for i, row in enumerate(queue, 1):
        path = output / (row['view_id'] + '.npz')
        if path.exists():
            continue
        with path.with_suffix('.lock').open('a') as lock:
            try:
                flock(lock, LOCK_EX | LOCK_NB)
            except BlockingIOError:
                continue
            if not path.exists():
                track(SimpleNamespace(**row), path, model, dense, args.device)
                print(f'{i}/{len(ready)} {path.stem}', flush=True)



if __name__ == '__main__':
    main()
