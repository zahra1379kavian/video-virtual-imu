"""Compare the three trackers on matched standing windows and body patches."""

from study_paths import TRACKING_CACHE

import argparse
from fcntl import LOCK_EX, LOCK_NB, flock
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pandas as pd
import torch

from motion import FEET, INDEX, ground_axes, integrated, standing_values
from run_standing import cotracker
from alltracker_tracking import load_model
from sensor_reconstruction.track_fusion.body_model_enhancement.gvhmr_wimusim.trunk_tracking import step1 as upstream
from shared.background import view_data
from shared.evaluation import band, held_half_share, load_pair, longest, rms
from shared.inputs import PARTS, RUN, STORAGE, catalog, torso_size
from shared.tracking import centers, seed
from tracker_benchmark.standing import camera_inputs

HERE = Path(__file__).resolve().parent
SIZE = 320
SECONDS = 12.
CHUNK = 120
TRACKERS = ('lk', 'cotracker', 'alltracker')


def decode(track):
    row, fs = track['row'], track['fs']
    first = np.searchsorted(track['t'], row.paired_start_s)
    last = min(len(track['t']), first + round(SECONDS * fs))
    sl = slice(first, last)
    coords = track['xy'][sl]
    points = coords[np.isfinite(coords).all(2)]
    scale = np.nanmedian(torso_size(coords))
    cap = cv2.VideoCapture(row.source_video, cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
    limit = [cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)]
    lo = np.maximum(0, np.floor(points.min(0) - .32 * scale)).astype(int)
    hi = np.minimum(limit, np.ceil(points.max(0) + .32 * scale)).astype(int)
    cap.set(cv2.CAP_PROP_POS_FRAMES, round((track['t'][first] - row.camera_offset_s) * fs))
    frames = []
    try:
        for _ in range(last - first):
            ok, frame = cap.read()
            if not ok:
                break
            crop = frame[lo[1]:hi[1], lo[0]:hi[0]]
            frames.append(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
    finally:
        cap.release()
    if len(frames) != last - first:
        raise ValueError(f'Incomplete decoded pilot interval for {row.view_id}')
    return frames, coords - lo, sl, scale


def deltas(points, visible, groups):
    change = np.diff(points, axis=0)
    valid = visible[1:] & visible[:-1] & np.isfinite(change).all(2)
    result = np.full((len(points), len(PARTS), 2), np.nan)
    for index in np.unique(groups):
        cols = np.flatnonzero(groups == index)
        for time in np.flatnonzero(valid[:, cols].sum(1) >= 4):
            result[time + 1, index] = np.median(change[time, cols[valid[time, cols]]], axis=0)
    return result


def neural_tracks(frames, coords, torso, model, dense, device):
    result = {name: np.full((len(frames), len(PARTS), 2), np.nan) for name in TRACKERS[1:]}
    shape = frames[0].shape[:2]
    scale = (SIZE - 1) / (np.array(shape[::-1]) - 1)
    small = np.stack([cv2.resize(frame, (SIZE, SIZE)) for frame in frames])
    for start in range(0, len(frames) - 1, CHUNK - 1):
        end = min(start + CHUNK, len(frames))
        origin, vectors = centers(coords[start])
        gray = cv2.cvtColor(frames[start], cv2.COLOR_RGB2GRAY)
        points, groups = seed(gray, origin, vectors, torso, np.empty((0, 2)))
        if not len(points):
            continue
        queries = np.column_stack([np.zeros(len(points)), points * scale]).astype(np.float32)
        video = torch.from_numpy(small[start:end]).permute(0, 3, 1, 2)[None].float()
        with torch.inference_mode():
            positions, confidence = model(video.to(device), queries=torch.from_numpy(queries)[None].to(device))
            co = deltas(positions[0].cpu().numpy() / scale, confidence[0].cpu().numpy().astype(bool), groups)
            flow, visibility, _, _ = dense.forward_sliding(video, iters=4)
        cells = np.rint(points * scale).astype(int).clip(0, SIZE - 1)
        pixels, unique = np.unique(np.column_stack([groups, cells]), axis=0, return_index=True)
        _, x, y = pixels.T
        flow = flow[0].numpy()[:, :, y, x].transpose(0, 2, 1)
        conf = visibility[0, :, 1].numpy()[:, y, x] > .1
        conf[0] = True
        alltracker = deltas((flow + cells[unique]) / scale, conf, groups[unique])
        result['cotracker'][start + 1:end] = co[1:]
        result['alltracker'][start + 1:end] = alltracker[1:]
    return result


def compare(row, track, section, neural, stage_0):
    real, base = load_pair(row)
    _, _, levers, _ = camera_inputs(row, [track['row']], stage_0, base['video_t'])
    coords = track['xy'][section]
    stature = row['height_m'] if np.isfinite(row['height_m']) else row['mesh_height_m']
    axes = ground_axes(coords, np.isfinite(coords).all(2)) * (1.6 / stature)
    fs, times, native = track['fs'], track['t'][section], base['video_t']
    background = np.nan_to_num(track['background'][section])
    noise_free = {'lk': track['shifts'][section]} | {name: delta - background[:, None, :] for name, delta in neural.items()}
    rows = []
    for sid in PARTS:
        if sid in FEET.values():
            continue
        motions = [integrated(delta[:, INDEX[sid]], fs, 2.) for delta in noise_free.values()]
        good = np.logical_and.reduce([np.isfinite(motion).all(1) for motion in motions])
        cameras = longest(good)
        if cameras.stop - cameras.start < 6 * fs:
            continue
        sensor = real['sensors'][sid]
        channels = sensor['values']['Accelerometer']
        valid = real['valid'] & sensor['valid'] & base['valid'] & base['sensors'][sid]['valid'] & np.isfinite(channels).all(1)
        sl = longest(valid & (native >= times[cameras.start]) & (native <= times[cameras.stop - 1]))
        if sl.stop - sl.start < 6 * base['fs']:
            continue
        known = band(channels[sl], base['fs'], .1, 1.)
        for name, motion in zip(TRACKERS, motions):
            projected = np.linalg.solve(axes, motion[cameras].T).T
            shift = np.column_stack([np.interp(native, times[cameras], col) for col in projected.T])
            values = standing_values(base['sensors'][sid]['values'], shift, levers[sid], np.diff(native), 1.)
            acceleration = band(values['Accelerometer'][sl], base['fs'], .1, 1.)
            rows.append(dict(clip_id=row['clip_id'], subject=row['subject'], condition=row['condition'], camera=track['row'].camera, sensor=sid, tracker=name, seconds=len(known) / base['fs'], size_ratio=rms(acceleration) / max(rms(known), 1e-10), waveform_share=held_half_share(acceleration, known)))
    return rows


def run(source, output, device):
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    clips = catalog().query("task == 'sway' and cohort == 'development'").sort_values(['subject', 'condition'])
    ready = pd.read_csv(source / 'manifest.csv').query("task == 'sway' and scope == 'development' and status == 'ready'")
    repo = STORAGE / 'upstream/alltracker'
    weights = STORAGE / 'upstream/checkpoints/alltracker.pth'
    model = cotracker(upstream, device)
    dense = load_model(repo, weights, device)
    rows, views = [], []
    for i, row in enumerate(clips.to_dict('records'), 1):
        cameras = ready[ready.clip_id.eq(row['clip_id'])].sort_values('height_px', ascending=False)
        candidates = view_data(row, [SimpleNamespace(**view) for view in cameras.to_dict('records')], source)
        for track in candidates:
            xy = track['xy']
            try:
                ground_axes(xy, np.isfinite(xy).all(2))
            except ValueError:
                continue
            break
        else:
            raise ValueError(f"No development view with usable geometry for {row['clip_id']}")
        frames, coords, section, torso = decode(track)
        neural = neural_tracks(frames, coords, torso, model, dense, device)
        result = compare(row, track, section, neural, source)
        rows.extend(result)
        views.append(dict(clip_id=row['clip_id'], view_id=track['row'].view_id, matched_patches=len(result) // len(TRACKERS)))
        print(f"{i}/{len(clips)} development clips, {len(result) // len(TRACKERS)} matched patches", flush=True)
    scores = pd.DataFrame(rows)
    scores.to_csv(output / 'tracker_pilot_clips.csv', index=False)
    pd.DataFrame(views).to_csv(output / 'tracker_pilot_coverage.csv', index=False)
    summary = scores.groupby(['condition', 'sensor', 'tracker']).agg(n=('clip_id', 'size'), median_share=('waveform_share', 'median'), median_size_ratio=('size_ratio', 'median'))
    summary.to_csv(output / 'tracker_pilot_summary.csv')
    record = dict(device=device, gpu=torch.cuda.get_device_name(device), size=SIZE, seconds=SECONDS, chunk_frames=CHUNK, code_sha256=sha256(Path(__file__).read_bytes()).hexdigest())
    (output / 'tracker_pilot_settings.json').write_text(json.dumps(record, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage-0', type=Path, default=RUN)
    parser.add_argument('--output', type=Path, default=TRACKING_CACHE / 'stage_2/results')
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / 'tracker_pilot.lock').open('a') as lock:
        flock(lock, LOCK_EX | LOCK_NB)
        run(args.stage_0.resolve(), args.output.resolve(), args.device)
