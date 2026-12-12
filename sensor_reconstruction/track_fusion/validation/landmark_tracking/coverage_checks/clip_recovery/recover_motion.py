"""Extend GVHMR to visible intervals of full trials using tracked COCO joints and video appearance."""

import argparse
import json
import os
from pathlib import Path

import av
import cv2
import hydra
import numpy as np
import torch
from scipy.interpolate import interp1d
from scipy.ndimage import median_filter

from inputs import CACHE, MODEL, OUT, tracks
from height_gait import PROJECT
from hmr4d.configs import register_store_gvhmr
from hmr4d.model.gvhmr.gvhmr_pl_demo import DemoPL  # Registers the Hydra model configuration.
from hmr4d.network.hmr2.utils.preproc import IMAGE_MEAN, IMAGE_STD, crop_and_resize
from hmr4d.utils.body_model.smplx_lite import SmplxLite
from hmr4d.utils.geo.hmr_cam import estimate_K, get_bbx_xys_from_xyxy
from hmr4d.utils.geo_transform import compute_cam_angvel
from hmr4d.utils.preproc import Extractor


def motion_path(row):
    return CACHE / 'motions' / f"{row['subject']}_{row['task']}_{row['camera']}_{row['start']:.3f}.npz"


def predict(row, appearance, model, body):
    t, xy, ids, good = tracks(row['pose'])
    indices = np.flatnonzero((t >= row['start']) & (t <= row['end']) & good & (ids == row['track']))
    grid = row['start'] + np.arange(int(np.floor((row['end'] - row['start']) * 30)) + 1) / 30
    nearest = np.searchsorted(t[indices], grid).clip(1, len(indices) - 1)
    nearest -= np.abs(t[indices[nearest - 1]] - grid) < np.abs(t[indices[nearest]] - grid)
    observed = xy[indices[nearest]]
    lo, hi = np.nanmin(observed, axis=1), np.nanmax(observed, axis=1)
    boxes = get_bbx_xys_from_xyxy(torch.tensor(np.column_stack([lo, hi])).float())
    boxes = torch.from_numpy(median_filter(boxes.numpy(), size=(3, 1)))
    coord = observed[:, :17]
    finite = np.isfinite(coord).all(axis=2) & (np.abs(t[indices[nearest]] - grid)[:, None] < 0.11)
    kp = torch.tensor(np.dstack([np.nan_to_num(coord), finite]), dtype=torch.float32)
    # Appearance changes slowly. Keep measured joint movement at the full 30 Hz model rate.
    stride = 1 if row['task'] == 'walk' else 3
    sampled = np.unique(np.r_[np.arange(0, len(grid), stride), len(grid) - 1])
    crops = []
    with av.open(row['video']) as container:
        stream = container.streams.video[0]
        stream.thread_count = 2
        width, height = stream.width, stream.height
        container.seek(int(max(0, grid[0] - 0.4) * av.time_base))
        for frame in container.decode(stream):
            pts = float(frame.pts * frame.time_base)
            if pts < t[indices[nearest[sampled[len(crops)]]]] - 0.002:
                continue
            img = frame.to_ndarray(format='rgb24')
            while len(crops) < len(sampled) and t[indices[nearest[sampled[len(crops)]]]] <= pts + 0.002:
                i = sampled[len(crops)]
                assert abs(pts - t[indices[nearest[i]]]) < 0.004
                center = boxes[i, :2].numpy()
                patch, _ = crop_and_resize(img, center, float(boxes[i, 2]), 256, enlarge_ratio=1.0)
                crops.append(patch)
            if len(crops) == len(sampled):
                break
    assert len(crops) == len(sampled)
    features = []
    for start in range(0, len(crops), 32):
        batch = (torch.from_numpy(np.stack(crops[start : start + 32])) / 255.0 - IMAGE_MEAN) / IMAGE_STD
        features.append(appearance.extract_video_features(batch.permute(0, 3, 1, 2), None).float())
    emb = interp1d(sampled, torch.cat(features).numpy(), axis=0)(np.arange(len(grid))).astype('float32')
    length = len(grid)
    data = dict(length=torch.tensor(length), bbx_xys=boxes, kp2d=kp, K_fullimg=estimate_K(width, height).repeat(length, 1, 1), cam_angvel=compute_cam_angvel(torch.eye(3).repeat(length, 1, 1)), f_imgseq=torch.from_numpy(emb))
    pred = model.predict(data, static_cam=True)['smpl_params_global']
    v = {k: x.detach().cpu() for k, x in pred.items()}
    betas = v['betas'].reshape(-1, 10).mean(0)
    rotations = torch.cat([v['global_orient'][:, None], v['body_pose'].reshape(length, 21, 3)], dim=1)
    return dict(times=grid + row['offset'], translation=v['transl'].numpy().astype(float), rotations=rotations.numpy().astype(float), rest=body.get_skeleton(betas).numpy()[:22].astype(float), parents=body.parents.numpy()[:22], betas=betas.numpy(), units='m')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--subject')
    parser.add_argument('--additions-only', action='store_true')
    args = parser.parse_args()
    os.chdir(PROJECT / 'vendor/GVHMR')
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    register_store_gvhmr()
    with hydra.initialize_config_module(version_base='1.3', config_module='hmr4d.configs'):
        config = hydra.compose(config_name='demo', overrides=['static_cam=True', 'video_name=coverage'])
    model = hydra.utils.instantiate(config.model, _recursive_=False)
    model.load_pretrained_model(config.ckpt_path)
    model = model.eval().cuda()
    appearance = Extractor(tqdm_leave=False)
    body = SmplxLite(model_path=MODEL)
    (CACHE / 'motions').mkdir(exist_ok=True)
    with torch.inference_mode():
        for path in sorted(CACHE.glob('*_selection.json')):
            if args.additions_only and 'alternate' not in path.name and path.name != 'Sub021_walk_selection.json':
                continue
            for row in json.loads(path.read_text()):
                if args.subject and row['subject'] != args.subject:
                    continue
                dest = motion_path(row)
                if dest.exists():
                    continue
                motion = predict(row, appearance, model, body)
                temp = dest.with_suffix('.tmp.npz')
                np.savez_compressed(temp, **motion)
                temp.replace(dest)
                print(dest.name, flush=True)


if __name__ == '__main__':
    main()
