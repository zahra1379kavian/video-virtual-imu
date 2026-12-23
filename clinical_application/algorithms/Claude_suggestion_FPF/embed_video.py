"""Frozen MotionBERT embeddings of the stored 2D video keypoints. Reads no fall label and no worn sensor.

Step 1 (`parts`): one pooled vector per participant, test and camera, kept per body joint.
Step 2 (`join`):  one vector per participant and test, from the cameras named in CAMERAS_OF.
"""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch

from .encoder import sha256
from .paths import DATA_ROOT, LOCAL, PREPROCESSED, STORE
from .pose import CAMERAS, CHECKPOINT, FOLDERS, FRAMES, GAP, MINIMUM_USABLE, SHORTEST, load_encoder, read_keypoints, windows

CHECKPOINT_SHA256 = '02a9ee017e5c9d688b5dd41e0055bddb75b6eee7f5eed326a8cdc6e5bf08eaf8'
PARTS = STORE / 'video_parts'
MINIMUM_PEOPLE = .9     # a camera is used for a test only if it gives a usable window for 90 % of the people
COLUMNS = [f'e{index:03d}' for index in range(512)]


def embed_windows(model, pieces, batch=16):
    """Mean over frames of the encoder output, per body joint: (windows, 17, 512)."""
    device = next(model.parameters()).device
    out = [None] * len(pieces)
    with torch.inference_mode():
        full = [index for index, piece in enumerate(pieces) if len(piece) == FRAMES]
        for start in range(0, len(full), batch):
            chosen = full[start:start + batch]
            x = torch.from_numpy(np.stack([pieces[index] for index in chosen]).astype(np.float32)).to(device)
            y = model.get_representation(x).mean(1).cpu().numpy()
            for index, value in zip(chosen, y):
                out[index] = value
        for index, piece in enumerate(pieces):
            if out[index] is None:
                x = torch.from_numpy(piece[None].astype(np.float32)).to(device)
                out[index] = model.get_representation(x).mean(1)[0].cpu().numpy()
    return np.stack(out) if out else np.empty((0, 17, 512), dtype=np.float32)


def parts(subjects, device):
    assert sha256(CHECKPOINT) == CHECKPOINT_SHA256
    model = load_encoder(device)
    PARTS.mkdir(parents=True, exist_ok=True)
    rows, vectors = [], []
    for subject in subjects:
        for task, folder in FOLDERS.items():
            for camera in CAMERAS:
                path = PREPROCESSED / subject / 'video_pose' / camera / folder / 'pose_clean.h5'
                if not path.is_file():
                    continue
                times, body = read_keypoints(path)
                rate = 1 / np.median(np.diff(times)) if len(times) > 1 else np.nan
                pieces = windows(body)
                found = embed_windows(model, pieces)
                rows.append(dict(subject=subject, task=task, camera=camera, frames=len(body), rate=rate, usable=float(body[..., 2].mean()) if len(body) else 0., windows=len(pieces), row=len(vectors) if len(pieces) else -1))
                if len(pieces):
                    vectors.append(found.mean(0))
        print(subject, 'done', flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(PARTS / 'parts.csv', index=False)
    np.save(PARTS / 'parts.npy', np.stack(vectors).astype(np.float32))
    return table


def cameras_of(table, people):
    """Cameras used for each test: those with a usable window for at least 90 % of the people. No label is read."""
    seen = table.loc[table.windows > 0].groupby(['task', 'camera']).subject.nunique() / people
    return {task: sorted(seen.loc[task][seen.loc[task] >= MINIMUM_PEOPLE].index) for task in FOLDERS if task in seen.index.get_level_values(0)}


def join(pooling='joint_mean', output=LOCAL):
    """One vector per participant and test: mean over the chosen cameras (each camera counts once)."""
    table, vectors = pd.read_csv(PARTS / 'parts.csv'), np.load(PARTS / 'parts.npy')
    people = table.subject.nunique()
    chosen = cameras_of(table, people)
    rows = []
    for (subject, task), group in table.loc[table.windows > 0].groupby(['subject', 'task']):
        group = group.loc[group.camera.isin(chosen.get(task, []))]
        if not len(group):
            continue
        value = vectors[group.row.to_numpy()].mean(0)          # (17, 512)
        value = value.mean(0) if pooling == 'joint_mean' else value.reshape(-1)
        rows.append(dict(subject=subject, task=task, source='video', cameras=len(group), windows=int(group.windows.sum())) | dict(zip([f'e{index:03d}' for index in range(len(value))], value.astype(float))))
    result = pd.DataFrame(rows)
    path = Path(output) / 'embeddings_video.csv'
    if pooling == 'joint_mean':
        result.to_csv(path, index=False)
        manifest = dict(created_utc=datetime.now(timezone.utc).isoformat(), checkpoint=str(CHECKPOINT), checkpoint_sha256=CHECKPOINT_SHA256, fall_labels_read=False, encoder_weights_changed=False, frames=FRAMES, minimum_usable=MINIMUM_USABLE, gap_frames=GAP, shortest_frames=SHORTEST, minimum_people=MINIMUM_PEOPLE, pooling='mean over frames, windows, joints; then mean over the cameras', parts_sha256=sha256(PARTS / 'parts.npy'), code_sha256={name: sha256(Path(__file__).parent / name) for name in ['embed_video.py', 'pose.py', 'third_party/motionbert_dstformer.py', 'third_party/motionbert_drop.py']}, cameras=chosen, sha256=sha256(path), rows=len(result), by_task=result.groupby('task').subject.nunique().to_dict())
        (Path(output) / 'embedding_video_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    return result, chosen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('step', choices=['parts', 'join'])
    parser.add_argument('--subjects', nargs='*')
    parser.add_argument('--device', default='cuda:1')
    args = parser.parse_args()
    started = time.monotonic()
    if args.step == 'parts':
        subjects = args.subjects or pd.read_csv(DATA_ROOT / 'labels.csv', usecols=['subject']).subject.tolist()
        table = parts(subjects, args.device)
        print(table.groupby(['task', 'camera']).agg(files=('frames', 'size'), frames=('frames', 'median'), usable=('usable', 'median'), windows=('windows', 'median'), people_with_window=('windows', lambda s: int((s > 0).sum()))).round(2).to_string())
    else:
        result, chosen = join()
        print(json.dumps(chosen, indent=1))
        print(result.groupby('task').agg(people=('subject', 'nunique'), cameras=('cameras', 'median'), windows=('windows', 'median')).to_string())
    print('finished after', round(time.monotonic() - started), 's')


if __name__ == '__main__':
    main()
