"""Raw GVHMR files for the clips whose motion was stored without them, so that HTD-Refine can run on them.

The recovered walking bouts and TUG passes were made by
sensor_reconstruction/.../clip_recovery/recover_motion.py::predict, which runs GVHMR on tracked joints and image
crops of the original recording and keeps only the world-frame motion. HTD-Refine also needs the camera-frame
result, the intrinsics, the boxes and the frames. This script repeats `predict` step for step (same tracks, boxes,
crops, model and settings) and additionally writes, per stored motion:
    private/raw/<motion>/input.mp4                    the frames of the 30 Hz model grid
    private/raw/<motion>/gvhmr/hmr4d_results.pt       smpl_params_global, smpl_params_incam, K_fullimg
    private/raw/<motion>/gvhmr/preprocess/bbx.pt      bbx_xys
    private/raw/<motion>/check.json                   largest difference to the stored motion
Nothing in the study store is changed. A repeat counts as the same motion only if it reproduces the stored one
(check.json); the stored motion stays the baseline everywhere.

Usage: gvhmr_raw.py WORKER WORKERS [LIMIT]
"""
import json
import os
import sys
from functools import lru_cache
from pathlib import Path

import av
import numpy as np
import pandas as pd
import torch
from scipy.interpolate import interp1d
from scipy.ndimage import median_filter

import recover_recordings as r

HERE = Path(__file__).resolve().parent
RAW = HERE / 'private/raw'
sys.path.insert(0, str(r.EXT.parent / 'validation/landmark_tracking/coverage_checks/clip_recovery'))
import recover_motion as mm  # noqa: E402
from inputs import tracks  # noqa: E402

tracks = lru_cache(3)(tracks)


def jobs():
    """One row per stored motion that the catalogue uses and that has no raw files."""
    import vimu
    cat = vimu.catalog()
    need = set(cat.motion_source.dropna())
    rows = {}
    bouts = r.OUT / 'bouts'
    for name in ('selection.csv', 'extended.csv'):
        for row in pd.read_csv(bouts / name).to_dict('records'):
            rows[str(bouts / 'motions' / (row['clip_id'] + '.npz'))] = row
    for path in sorted(r.COVER.glob('*_selection.json')):
        for row in json.loads(path.read_text()):
            if {'subject', 'task', 'camera', 'start', 'end', 'pose', 'video', 'track'} <= set(row):
                rows.setdefault(str(r.COVER / 'motions' / f"{row['subject']}_{row['task']}_{row['camera']}_{row['start']:.3f}.npz"), row)
    found = [(m, rows[m]) for m in sorted(need) if m in rows]
    return found, sorted(m for m in need if m not in rows and m.endswith('.npz'))


def predict_raw(row, appearance, model, dest):
    """recover_motion.predict, unchanged in what the model sees, with the frames and the full result kept."""
    t, xy, ids, good = tracks(row['pose'])
    indices = np.flatnonzero((t >= row['start']) & (t <= row['end']) & good & (ids == row['track']))
    grid = row['start'] + np.arange(int(np.floor((row['end'] - row['start']) * 30)) + 1) / 30
    nearest = np.searchsorted(t[indices], grid).clip(1, len(indices) - 1)
    nearest -= np.abs(t[indices[nearest - 1]] - grid) < np.abs(t[indices[nearest]] - grid)
    observed = xy[indices[nearest]]
    lo, hi = np.nanmin(observed, axis=1), np.nanmax(observed, axis=1)
    xyxy = torch.tensor(np.column_stack([lo, hi])).float()
    boxes = mm.get_bbx_xys_from_xyxy(xyxy)
    boxes = torch.from_numpy(median_filter(boxes.numpy(), size=(3, 1)))
    coord = observed[:, :17]
    finite = np.isfinite(coord).all(axis=2) & (np.abs(t[indices[nearest]] - grid)[:, None] < 0.11)
    kp = torch.tensor(np.dstack([np.nan_to_num(coord), finite]), dtype=torch.float32)
    stride = 1 if row['task'] == 'walk' else 3
    sampled = set(np.unique(np.r_[np.arange(0, len(grid), stride), len(grid) - 1]).tolist())
    target = t[indices[nearest]]
    crops, done = [], 0
    video = dest / 'input.tmp.mp4'
    with av.open(row['video']) as container, av.open(str(video), 'w', format='mp4') as out:
        stream = container.streams.video[0]
        stream.thread_count = 2
        width, height = stream.width, stream.height
        writer = out.add_stream('libx264', rate=30)
        writer.width, writer.height, writer.pix_fmt = width, height, 'yuv420p'
        writer.options = {'crf': '20', 'preset': 'veryfast'}
        container.seek(int(max(0, grid[0] - 0.4) * av.time_base))
        for frame in container.decode(stream):
            pts = float(frame.pts * frame.time_base)
            if pts < target[done] - 0.002:
                continue
            img = None
            while done < len(grid) and target[done] <= pts + 0.002:
                if img is None:
                    img = frame.to_ndarray(format='rgb24')
                if done in sampled:
                    assert abs(pts - target[done]) < 0.004
                    patch, _ = mm.crop_and_resize(img, boxes[done, :2].numpy(), float(boxes[done, 2]), 256, enlarge_ratio=1.0)
                    crops.append(patch)
                for packet in writer.encode(av.VideoFrame.from_ndarray(img, format='rgb24')):
                    out.mux(packet)
                done += 1
            if done == len(grid):
                break
        for packet in writer.encode():
            out.mux(packet)
    assert done == len(grid) and len(crops) == len(sampled), (done, len(grid), len(crops))
    order = np.array(sorted(sampled))
    features = []
    for start in range(0, len(crops), 32):
        batch = (torch.from_numpy(np.stack(crops[start:start + 32])) / 255.0 - mm.IMAGE_MEAN) / mm.IMAGE_STD
        features.append(appearance.extract_video_features(batch.permute(0, 3, 1, 2), None).float())
    emb = interp1d(order, torch.cat(features).numpy(), axis=0)(np.arange(len(grid))).astype('float32')
    length = len(grid)
    K = mm.estimate_K(width, height).repeat(length, 1, 1)
    data = dict(length=torch.tensor(length), bbx_xys=boxes, kp2d=kp, K_fullimg=K,
                cam_angvel=mm.compute_cam_angvel(torch.eye(3).repeat(length, 1, 1)), f_imgseq=torch.from_numpy(emb))
    pred = model.predict(data, static_cam=True)
    keep = {k: {a: b.detach().cpu() for a, b in pred[k].items()} for k in ('smpl_params_global', 'smpl_params_incam')}
    keep['K_fullimg'] = K.cpu()
    (dest / 'gvhmr/preprocess').mkdir(parents=True, exist_ok=True)
    torch.save(keep, dest / 'gvhmr/hmr4d_results.pt')
    torch.save({'bbx_xyxy': xyxy, 'bbx_xys': boxes}, dest / 'gvhmr/preprocess/bbx.pt')
    video.replace(dest / 'input.mp4')
    g = keep['smpl_params_global']
    rotations = torch.cat([g['global_orient'][:, None], g['body_pose'].reshape(length, 21, 3)], dim=1).numpy()
    return grid + row['offset'], g['transl'].numpy().astype(float), rotations.astype(float), g['betas'].reshape(-1, 10).mean(0).numpy()


def main(worker, workers, limit=None):
    torch.set_num_threads(1)
    mm.cv2.setNumThreads(1)
    os.chdir(r.FROZEN / 'reconstruct_sensors_by_camera/vendor/GVHMR')
    mm.register_store_gvhmr()
    with mm.hydra.initialize_config_module(version_base='1.3', config_module='hmr4d.configs'):
        cfg = mm.hydra.compose(config_name='demo', overrides=['static_cam=True', 'video_name=followup_raw'])
    model = mm.hydra.utils.instantiate(cfg.model, _recursive_=False)
    model.load_pretrained_model(cfg.ckpt_path)
    model.eval().cuda()
    appearance = mm.Extractor(tqdm_leave=False)
    found, missing = jobs()
    if worker == 0:
        print('motions with a recipe', len(found), 'without', len(missing), flush=True)
    todo = found[worker::workers][:limit]
    with torch.inference_mode():
        for motion, row in todo:
            dest = RAW / Path(motion).stem
            if (dest / 'check.json').exists():
                continue
            dest.mkdir(parents=True, exist_ok=True)
            try:
                times, transl, rotations, betas = predict_raw(row, appearance, model, dest)
                with np.load(motion) as f:
                    same = len(f['times']) == len(times)
                    note = dict(motion=motion, frames=len(times), same_length=bool(same))
                    if same:
                        note.update(time=float(np.abs(f['times'] - times).max()),
                                    translation=float(np.abs(f['translation'] - transl).max()),
                                    rotation=float(np.abs(f['rotations'] - rotations).max()),
                                    betas=float(np.abs(f['betas'] - betas).max()))
            except Exception as error:
                note = dict(motion=motion, error=f'{type(error).__name__}: {error}'[:300])
            (dest / 'check.json').write_text(json.dumps(note))
            print(Path(motion).stem, {k: (round(v, 7) if isinstance(v, float) else v) for k, v in note.items() if k != 'motion'}, flush=True)


if __name__ == '__main__':
    main(int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else None)
