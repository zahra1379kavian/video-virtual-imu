"""Track the same visible anatomical sites for chair rise, turn and TUG."""

from study_paths import TRACKING_CACHE

import argparse
from fcntl import LOCK_EX, LOCK_NB, flock
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pandas as pd
import torch

from motion import INDEX, THIGHS, TRUNK
from shared.inputs import PARTS, RUN, STORAGE, landmarks, torso_size
from walking_reconstruction.tracking import CHUNK, SIZE, cotracker, estimate, load_model, upstream

OUT = TRACKING_CACHE / 'stage_4_5/results'
TASKS = ['sit_to_stand', 'turn_360', 'tug']


def track(row, path, model, dense, device):
    with np.load(RUN / 'tracks' / (row.view_id + '.npz')) as f:
        xy, t, fs = f['xy'], f['times'], float(f['fps'])
    sites = TRUNK if row.task == 'turn_360' else TRUNK + THIGHS
    upper, hip = landmarks(xy, [5,6]), landmarks(xy, [11,12])
    pivot = .7 * upper + .3 * hip if row.task == 'turn_360' else .2 * upper + .8 * hip
    width = int(np.clip(np.nanmedian(torso_size(xy)) * (2.45 if row.task == 'turn_360' else 3.4), 128, 1280))
    good = np.isfinite(pivot).all(1)
    origins = np.rint(np.stack([np.interp(t,t[good],axis[good]) for axis in pivot.T],axis=1) - width/2)
    cap = cv2.VideoCapture(row.source_video, cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
    cap.set(cv2.CAP_PROP_POS_FRAMES, round((t[0] - row.camera_offset_s) * fs))
    tracks = {m:np.full((len(t),len(PARTS),2),np.nan,np.float32) for m in ['cotracker','alltracker']}
    start = 0
    frames = []
    try:
        for j, origin in enumerate(origins):
            ok, frame = cap.read()
            if not ok:
                raise OSError(f'Decoding failed at {j} in {row.view_id}')
            transform = np.column_stack([np.eye(2), -origin]) * (SIZE / width)
            frames.append(cv2.cvtColor(cv2.warpAffine(frame, transform, (SIZE,SIZE)), cv2.COLOR_BGR2RGB))
            if len(frames) < CHUNK and j + 1 < len(t):
                continue
            if j - start >= 2:
                span = slice(start,j+1)
                estimates = estimate(frames,xy[span],origins[span],width,sites,model,dense,device)
                for method, delta in estimates.items():
                    tracks[method][start+1:j+1] = delta[1:]
            frames, start = frames[-1:], j
    finally:
        cap.release()
    temp = path.with_suffix('.partial.npz')
    np.savez_compressed(temp, times=t, **tracks)
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--reverse', action='store_true')
    args = parser.parse_args()
    directory = OUT / 'neural_tracks'
    directory.mkdir(parents=True,exist_ok=True)
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    model = cotracker(upstream,args.device)
    dense = load_model(STORAGE/'upstream/alltracker',STORAGE/'upstream/checkpoints/alltracker.pth',args.device)
    ready = pd.read_csv(RUN/'manifest.csv').query("task in @TASKS and status=='ready'")
    for scope in ['development','evaluation']:
        rows = ready[ready.scope.eq(scope)].to_dict('records')
        if args.reverse:
            rows.reverse()
        for row in rows:
            path = directory / (row['view_id'] + '.npz')
            if path.exists():
                continue
            with path.with_suffix('.lock').open('a') as lock:
                try:
                    flock(lock, LOCK_EX | LOCK_NB)
                except BlockingIOError:
                    continue
                if not path.exists():
                    track(SimpleNamespace(**row),path,model,dense,args.device)
                    print(scope, row['view_id'], flush=True)


if __name__ == '__main__':
    main()
