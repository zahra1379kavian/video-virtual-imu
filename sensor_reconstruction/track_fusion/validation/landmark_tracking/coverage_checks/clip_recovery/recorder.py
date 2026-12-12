"""Reconstruct missing chair endpoints from the original recorder before and after the task cut."""

import os
from pathlib import Path
import subprocess

import av
import cv2
import h5py
import hydra
import numpy as np
import pandas as pd
import torch

from chair_roi import Extractor, PROJECT, SmplxLite, VitPoseExtractor, body_motion, register_store_gvhmr
from chair_validation import measures, synthetic
from inputs import CACHE, HERE, MODEL, OUT, clock_map, inventory

RAW = CACHE / 'raw_chair'
PAD = 8


def clock_seconds(text):
    minutes, seconds = map(float, text.split(':'))
    return minutes * 60 + seconds


def sample_images(path, box, targets):
    frames = {}
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.thread_count = 2
        for frame in container.decode(stream):
            t = float(frame.pts * frame.time_base)
            i = np.searchsorted(targets, t + 0.002) - 1
            if i < 0 or i in frames or t - targets[i] > 0.11:
                continue
            x, y, right, bottom = box
            crop = frame.to_ndarray(format='rgb24')[y:bottom, x:right]
            frames[i] = cv2.resize(crop, (36, 42), interpolation=cv2.INTER_AREA).astype(float)
            if len(frames) == len(targets):
                break
    return frames


def prepare(row, cam):
    root = Path(row.video).parents[3]
    task = Path(row.video).stem
    segments = (HERE.parents[4] / 'video_segmentation_tool/video_prepdro_timing.txt').read_text().splitlines()
    matches = [s.split(',') for s in segments if s.startswith(row.subject[3:] + ',all,' + task + ',')]
    assert len(matches) == 1
    _, _, _, start, end, src = matches[0]
    start, end = clock_seconds(start), clock_seconds(end)
    source = root / src.strip().replace('ch*', cam)
    video = RAW / f'{row.subject}_{row.task}_{cam}.mp4'
    if not video.exists():
        temp = video.with_suffix('.partial.mp4')
        subprocess.run(['/usr/local/fsl/bin/ffmpeg', '-nostdin', '-loglevel', 'error', '-ss', str(start - PAD), '-i', str(source), '-t', '40', '-an', '-vf', 'fps=15', '-threads', '3', '-preset', 'veryfast', '-crf', '18', '-y', str(temp)], check=True)
        temp.replace(video)
    pose = Path(row.pose).parents[2] / cam / Path(row.pose).parent.name / 'pose_raw.h5'
    with h5py.File(pose) as h:
        boxes = h['bbox'][:]
    anchor = boxes[-100:] if row.task == 'tug' else boxes
    left, top, right, bottom = np.nanmedian(anchor, axis=0)
    # The stationary chair identifies the image region. Body keypoints are measured again from every crop.
    height = bottom - top
    box = np.array([max(0, left - 0.34 * height), max(0, top - 0.55 * height), right + 0.34 * height, bottom + 0.12 * height])
    repeated = row.subject == 'Sub006' and row.task == 'tug'
    with av.open(str(video)) as container:
        if repeated:
            # Chair location marked on the original frame. The clinician is seated beside the participant.
            stream = container.streams.video[0]
            box = np.array([0.40, 0.208, 0.50, 0.655]) * [stream.width, stream.height, stream.width, stream.height]
        t = np.array([float(f.pts * f.time_base) for f in container.decode(video=0)])
    np.testing.assert_allclose(np.diff(t), 1 / 15, atol=0.001)
    targets = np.arange(1, min(end - start - 1, 18), 1.4)
    saved = sample_images(Path(row.video).parents[1] / cam / Path(row.video).name, box.astype(int), targets)
    nearby = (targets[:, None] + PAD + np.array([-0.13, -0.0667, 0.0, 0.0667, 0.13])).ravel()
    large = sample_images(video, box.astype(int), nearby)
    errors = [min(np.sqrt(np.mean((frame - large[j]) ** 2)) for j in range(i * 5, i * 5 + 5) if j in large) for i, frame in saved.items()]
    assert len(errors) >= 6 and np.median(errors) < 6, (row.subject, errors)
    pose_source = video.with_suffix('.bout.h5' if repeated else '.h5')
    with h5py.File(pose_source, 'w') as h:
        h['timestamps'] = t
        h['bbox'] = np.tile(box, (len(t), 1))
    offset, bound = clock_map(row, cam, True)
    mapped = offset - PAD
    lo, hi = row.video_start_s, row.video_end_s
    span = hi - lo
    windows = [(0.0, min(t[-1], end - start + 2 * PAD))] if row.task == 'sit_to_stand' else [(0.0, lo + 0.4 * span - mapped), (hi - 0.4 * span - mapped - 2.0, min(t[-1], end - start + 2 * PAD))]
    if repeated:
        windows = [(max(0.0, lo - mapped - 2.0), min(t[-1], hi - mapped + 2.0))]
    return [dict(subject=row.subject, task=row.task, camera=cam, video=str(video), source=str(source), pose=str(pose_source), start=max(0.0, a), end=min(t[-1], b), offset=mapped, uncertainty=bound, frame_stride=1, original_segment_start_s=start, overlap_pixel_rmse=float(np.median(errors))) for a, b in windows]


def main():
    RAW.mkdir(exist_ok=True)
    files = ['chair.csv', 'chair_alternate.csv', 'chair_crop.csv', '../strict/participant_predictions.csv']
    seen = pd.concat([pd.read_csv(OUT / name) for name in files], ignore_index=True).dropna(subset=['real', 'current'])
    complete = set(seen.loc[seen.feature.isin(['five_rise_duration', 'tug_total_duration']), ['subject', 'task']].itertuples(index=False, name=None))
    rows = [r for r in inventory().query("task in ['sit_to_stand','tug']").itertuples() if (r.subject, r.task) not in complete]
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
    records, evidence, repetitions = [], [], []
    with torch.inference_mode():
        for row in rows:
            cam = 'ch3' if row.task == 'sit_to_stand' else 'ch5'
            repeated = row.subject == 'Sub006' and row.task == 'tug'
            windows = prepare(row, cam)
            parts = []
            for i, item in enumerate(windows):
                suffix = f'bouts_{i}' if repeated else str(i)
                path = RAW / f'{row.subject}_{row.task}_{cam}_{suffix}.npz'
                if not path.exists():
                    motion = body_motion(item, appearance, pose, model, body)
                    if motion is None:
                        continue
                    temp = path.with_suffix('.partial.npz')
                    np.savez_compressed(temp, **motion)
                    temp.replace(path)
                for chunk in synthetic(dict(path=path)):
                    parts.append(chunk.assign(block=len(parts)))
                evidence.append(item | dict(motion=str(path)))
            if not parts:
                continue
            native = pd.read_csv(CACHE / f'{row.subject}_{row.task}_native_thigh.csv.gz')
            camera = pd.concat(parts, ignore_index=True)
            real = measures(native, 'real', row)
            virtual = measures(camera, 'current', row)
            rule = 'original_recorder_chair_vitpose_gvhmr'
            if repeated:
                # The participant sits between two walks. The middle seated interval separates the filmed attempts.
                mid = 13.35
                f = 'tug_total_duration'
                estimates = []
                for attempt, (lo, hi) in enumerate([(row.video_start_s, mid), (mid, row.video_end_s)], start=1):
                    trial = row._replace(video_start_s=lo, video_end_s=hi)
                    signals = [(native, 'real'), (camera, 'current')]
                    observed = [measures(b[b.t.between(lo - 0.45, hi + 0.45)], key, trial)[f] for b, key in signals]
                    av, va = observed
                    repetitions.append(dict(subject=row.subject, attempt=attempt, real=av[0], real_start=av[1], real_end=av[2], current=va[0], virtual_start=va[1], virtual_end=va[2]))
                    if np.isfinite([av[0], va[0]]).all():
                        estimates.append(observed)
                for i, result in enumerate([real, virtual]):
                    result[f] = estimates[0][i] if len(estimates) == 1 else (np.mean([pair[i][0] for pair in estimates]) if estimates else np.nan, np.nan, np.nan)
                rule = 'mean_of_paired_individual_tug_attempts'
            for f, (value, start, end) in virtual.items():
                actual, a, b = real[f]
                records.append(dict(subject=row.subject, cohort=row.cohort, task=row.task, condition=row.condition, feature=f, real=actual, current=value, height=value, height_standing=value, real_start=a, real_end=b, virtual_start=start, virtual_end=end, camera=cam, rule=rule, reference_rule='native_full_trial'))
            print(row.subject, row.task, virtual, flush=True)
    pd.DataFrame(records).to_csv(OUT / 'chair_recorder.csv', index=False)
    pd.DataFrame(repetitions).to_csv(OUT / 'tug_repetitions.csv', index=False)
    pd.DataFrame(evidence).to_csv(OUT / 'recorder_windows.csv', index=False)


if __name__ == '__main__':
    main()
