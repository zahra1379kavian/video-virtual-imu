"""Recover chair events from actual video frames when cleaned limb tracks disappear at the chair."""

import json
import os
from pathlib import Path

import av
import cv2
import h5py
import hydra
import numpy as np
import pandas as pd
import torch
from scipy.interpolate import interp1d
from scipy.ndimage import median_filter

from inputs import CACHE, MODEL, OUT, RUNS, clock_map, inventory
from recover_motion import PROJECT, Extractor, IMAGE_MEAN, IMAGE_STD, SmplxLite, compute_cam_angvel, crop_and_resize, estimate_K, get_bbx_xys_from_xyxy, register_store_gvhmr
from hmr4d.utils.preproc import VitPoseExtractor


def select(row):
    first = json.loads((CACHE / f'{row.subject}_{row.task}_selection.json').read_text())
    cams = ['ch5'] if row.task == 'tug' else [first[0]['camera']]
    if row.task == 'sit_to_stand':
        old = list((RUNS / 'main_20261027').glob(f'{row.subject}_ch*_sit_to_stand_*/clip.json'))
        if not old:
            old = list((RUNS / 'pilot_clock_checked_20261027').glob(f'{row.subject}_ch*_sit_to_stand_*/clip.json'))
        cams = list(dict.fromkeys([json.loads(old[0].read_text())['camera']] + cams)) if old else cams
    output = []
    for cam in cams:
        if row.subject == 'Sub006' and cam == 'ch2':
            continue
        path = Path(row.pose).parents[2] / cam / Path(row.pose).parent.name / 'pose_raw.h5'
        video = Path(row.video).parents[1] / cam / Path(row.video).name
        if not path.exists() or not video.exists():
            continue
        mapping = clock_map(row, cam, True)
        if mapping is None:
            continue
        off, unc = mapping
        with h5py.File(path) as h:
            t = h['timestamps'][:]
        start = max(t[0], row.video_start_s - off - 3)
        end = min(t[-1], row.video_end_s - off + 3)
        span = row.video_end_s - row.video_start_s
        windows = [(start, min(end, row.video_start_s - off + 0.36 * span + 1)), (max(start, row.video_end_s - off - 0.36 * span - 1), end)] if row.task == 'tug' else [(start, end)]
        for a, b in windows:
            if b - a > 2.0:
                output.append(dict(subject=row.subject, task=row.task, condition=row.condition, cohort=row.cohort, camera=cam, reference_camera=row.camera, offset=off, uncertainty=unc, pose=str(path), video=str(video), aligned=row.aligned, start=float(a), end=float(b), trial_start=row.video_start_s, trial_end=row.video_end_s, variant='roi'))
    return output


def body_motion(row, appearance, pose, model, body):
    with h5py.File(row['pose']) as h:
        ts = h['timestamps'][:]
        raw = h['bbox'][:]
    inside = (ts >= row['start'] - 1e-5) & (ts <= row['end'] + 1e-5)
    ok = np.isfinite(raw).all(1) & inside & ((raw[:, 3] - raw[:, 1]) > 35)
    if ok.sum() < 8:
        return None
    # The box only localizes image crops. ViTPose measures the person again from the pixels at every sampled time.
    times = ts[inside]
    bbox = np.column_stack([np.interp(times, ts[ok], col[ok]) for col in raw.T])
    boxes = get_bbx_xys_from_xyxy(torch.from_numpy(median_filter(bbox.astype('float32'), size=(5, 1))))
    stride = row.get('frame_stride', 2)
    sample = np.unique(np.r_[np.arange(0, len(times), stride), len(times) - 1])
    crops = []
    with av.open(row['video']) as cont:
        stream = cont.streams.video[0]
        stream.thread_count = 2
        width, height = stream.width, stream.height
        cont.seek(max(0, int((times[0] - 0.3) * av.time_base)))
        for frame in cont.decode(stream):
            stamp = float(frame.pts * frame.time_base)
            i = sample[len(crops)]
            if stamp < times[i] - 0.002:
                continue
            assert abs(stamp - times[i]) < 0.004
            patch, _ = crop_and_resize(frame.to_ndarray(format='rgb24'), boxes[i, :2].numpy(), float(boxes[i, 2]), 256, enlarge_ratio=1.0)
            crops.append(patch)
            if len(crops) == len(sample):
                break
    assert len(crops) == len(sample)
    joints, emb = [], []
    for lo in range(0, len(crops), 16):
        batch = ((torch.from_numpy(np.stack(crops[lo : lo + 16])) / 255.0 - IMAGE_MEAN) / IMAGE_STD).permute(0, 3, 1, 2)
        joints.append(pose.extract(batch, boxes[sample[lo : lo + 16]]))
        emb.append(appearance.extract_video_features(batch, None))
    grid = times[0] + np.arange(int((times[-1] - times[0]) * 30) + 1) / 30
    interp = lambda t, x: torch.as_tensor(interp1d(t, x, axis=0)(grid), dtype=torch.float32)
    kp = interp(times[sample], torch.cat(joints))
    observed = (kp[:, [5, 6, 11, 12, 13, 14], 2].numpy() > 0.25).sum(1) >= 4
    data = dict(length=torch.tensor(len(grid)), bbx_xys=interp(times, boxes), kp2d=kp, K_fullimg=estimate_K(width, height).repeat(len(grid), 1, 1), cam_angvel=compute_cam_angvel(torch.eye(3).repeat(len(grid), 1, 1)), f_imgseq=interp(times[sample], torch.cat(emb)))
    pred = model.predict(data, static_cam=True)['smpl_params_global']
    v = {k: x.detach().cpu() for k, x in pred.items()}
    betas = v['betas'].mean(0)
    rotations = torch.cat([v['global_orient'][:, None], v['body_pose'].reshape(len(grid), 21, 3)], dim=1)
    return dict(times=grid + row['offset'], translation=v['transl'].numpy().astype(float), rotations=rotations.numpy().astype(float), rest=body.get_skeleton(betas).numpy()[:22].astype(float), parents=body.parents.numpy()[:22], betas=betas.numpy(), observed=observed, units='m')


def main():
    table = pd.read_csv(OUT / 'chair.csv')
    missing = table[table.current.isna() | table.real.isna()]
    keys = set(zip(missing.subject, missing.task))
    rows = [r for r in inventory().itertuples() if (r.subject, r.task) in keys]
    os.chdir(PROJECT / 'vendor/GVHMR')
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    register_store_gvhmr()
    with hydra.initialize_config_module(version_base='1.3', config_module='hmr4d.configs'):
        cfg = hydra.compose(config_name='demo', overrides=['static_cam=True', 'video_name=coverage'])
    model = hydra.utils.instantiate(cfg.model, _recursive_=False)
    model.load_pretrained_model(cfg.ckpt_path)
    model = model.eval().cuda()
    appearance = Extractor(tqdm_leave=False)
    pose = VitPoseExtractor(tqdm_leave=False)
    body = SmplxLite(model_path=MODEL)
    with torch.inference_mode():
        for r in rows:
            manifest = CACHE / f'{r.subject}_{r.task}_roi.json'
            valid = []
            for row in select(r):
                name = CACHE / 'motions' / f"{r.subject}_{r.task}_{row['camera']}_roi_{row['start']:.3f}.npz"
                if not name.exists():
                    motion = body_motion(row, appearance, pose, model, body)
                    if motion is None:
                        continue
                    tmp = name.with_suffix('.tmp.npz')
                    np.savez_compressed(tmp, **motion)
                    tmp.replace(name)
                valid.append(row | dict(path=str(name)))
            manifest.write_text(json.dumps(valid, indent=2))
            print(r.subject, r.task, 'chair windows', len(valid), flush=True)


if __name__ == '__main__':
    main()
