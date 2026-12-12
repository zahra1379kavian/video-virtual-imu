"""Compare standing-sway trackers against the recorded lumbar IMU on development clips."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from time import monotonic

import cv2
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from run_standing import MANIFEST, TRACKS, fit_gain, sha256
from alltracker_tracking import SIZE as MODEL_SIZE, dense_tracks, load_model as load_alltracker, torso_bands
from standing import average_views, pendulum, view_motion
from sensor_reconstruction.track_fusion.body_model_enhancement.gvhmr_wimusim.trunk_tracking import step1 as upstream
from sensor_reconstruction.track_fusion.body_model_enhancement.gvhmr_wimusim.trunk_tracking import trunk_tracking as tracking
from sensor_reconstruction.report_pilot import agreement

sys.path.insert(0, str(Path(__file__).resolve().parent / 'tracker_comparison'))
from sweep import FEATURES, HEIGHT, clip_trials, targets


TRACKERS = ['lk', 'ecc', 'phase', 'alltracker', 'tapnext']
LEARNED = ['alltracker', 'tapnext']
TAPNEXT_BATCH = 8


def ecc_tracks(frames, masks):
    displacement = np.full((len(frames), 2, 2), np.nan)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 40, 1e-6)
    for band, mask in enumerate(masks):
        if np.count_nonzero(mask) < 12:
            continue
        x, y, w, h = cv2.boundingRect(mask)
        roi = np.s_[max(y - 16, 0):y + h + 16, max(x - 16, 0):x + w + 16]
        template, mask = frames[0][roi], mask[roi]
        warp = np.eye(2, 3, dtype=np.float32)
        for index, frame in enumerate(frames):
            try:
                correlation, candidate = cv2.findTransformECC(template, frame[roi], warp.copy(), cv2.MOTION_TRANSLATION, criteria, mask, 3)
            except cv2.error as error:
                if error.code != cv2.Error.StsNoConv:
                    raise
                continue
            if correlation >= .8 and np.isfinite(candidate).all():
                warp = candidate
                displacement[index, band] = warp[:, 2]
    return displacement


def load_model(method, repo, checkpoint, device):
    if method == 'alltracker':
        return load_alltracker(repo, checkpoint, device)
    import torch

    sys.path.insert(0, str(repo.resolve()))
    from tapnet.tapnext.tapnext_torch import TAPNext
    from tapnet.tapnext.tapnext_torch_utils import restore_model_from_jax_checkpoint

    model = restore_model_from_jax_checkpoint(TAPNext(image_size=(MODEL_SIZE, MODEL_SIZE)), checkpoint)
    torch.cuda.set_device(device)
    return model.to(device).eval()


def learned_tracks(method, model, frames, masks, device, native):
    if method == 'alltracker':
        return dense_tracks(model, frames, masks, upstream.SETTINGS['minimum_band_points'], native)[0]
    import torch

    h, w = frames.shape[1:3]
    scale = MODEL_SIZE / np.array([w, h])
    resize = (MODEL_SIZE, MODEL_SIZE)
    video = np.stack([cv2.resize(frame, resize) for frame in frames])
    masks = np.stack([cv2.resize(mask, resize, interpolation=cv2.INTER_NEAREST) for mask in masks])
    video = torch.from_numpy(video)[None].float()
    points = [np.column_stack(np.nonzero(mask)[::-1]) for mask in masks]
    points = [band[np.linspace(0, len(band) - 1, min(24, len(band)), dtype=int)] for band in points]
    queries = np.concatenate(points)
    labels = np.repeat([0, 1], [len(band) for band in points])
    x, y = queries.T
    query = torch.from_numpy(np.column_stack([np.zeros(len(x)), y + .5, x + .5])).to(device=device, dtype=torch.float32)[None]
    video = video.to(device).div_(127.5).sub_(1)
    positions, visibility = [], []
    state = None
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.float16):
        for chunk in video.split(TAPNEXT_BATCH, dim=1):
            xy, _, logits, state = model(chunk, query_points=query if state is None else None, state=state)
            positions.append(xy[0].flip(-1).float().cpu().numpy())
            visibility.append(logits[0, :, :, 0].cpu().numpy() > 0)
    positions = np.concatenate(positions)
    movement = positions - positions[0]
    visible = np.concatenate(visibility)
    observed = (movement + queries) / scale
    visible &= np.isfinite(observed).all(2) & (observed >= 0).all(2) & (observed < [w, h]).all(2)
    displacement = np.full((len(frames), 2, 2), np.nan)
    for index in range(len(frames)):
        for band in range(2):
            keep = visible[index] & (labels == band)
            if keep.sum() >= upstream.SETTINGS['minimum_band_points']:
                displacement[index, band] = np.median(movement[index, keep], axis=0) / scale
    return displacement


def run(args):
    cv2.setNumThreads(1)
    args.output.mkdir(parents=True, exist_ok=False)
    manifest = pd.read_csv(args.manifest).set_index('view_id').loc[args.views].reset_index()
    model = load_model(args.method, args.repo, args.checkpoint, args.device) if args.method in LEARNED else None
    method = 'alltracker_native' if args.native_resolution else args.method
    info = dict(method=method, views=args.views, manifest_sha256=sha256(args.manifest), code_sha256=sha256(Path(__file__)), device=args.device if model is not None else 'cpu')
    if model is not None:
        commit = subprocess.check_output(['git', '-C', str(args.repo), 'rev-parse', 'HEAD'], text=True).strip()
        info.update(model_commit=commit, checkpoint_sha256=sha256(args.checkpoint), model_size='native' if args.native_resolution else MODEL_SIZE, tapnext_batch=TAPNEXT_BATCH)
    (args.output / 'run.json').write_text(json.dumps(info, indent=2) + '\n')
    records = []
    for row in manifest.itertuples(index=False):
        start = monotonic()
        if sha256(Path(row.source_video)) != row.video_sha256 or sha256(Path(row.pose)) != row.pose_sha256:
            raise ValueError('Video or pose hash differs from manifest for ' + row.view_id)
        observed, base = clip_trials(manifest.loc[manifest.view_id == row.view_id])
        actual = observed['sensors']['6360']['values']
        real = targets(observed, actual['Accelerometer'], actual['Gyroscope'])
        result = dict(view_id=row.view_id, subject=row.subject, condition=row.condition, camera=row.camera, method=method)
        result.update({f'real_{key}': value for key, value in zip(FEATURES, real)})
        records.append(result)
        try:
            frames, times, xy, usable, _, _ = tracking.read_clip(row._asdict(), rgb=model is not None)
            result['frames'] = len(times)
            start_tracking = monotonic()
            if args.method == 'lk':
                displacement = tracking.lk_tracks(frames, times, xy, usable, upstream.SETTINGS)['displacement_px']
            elif args.method == 'phase':
                from sensor_reconstruction.track_fusion.body_model_enhancement.gvhmr_wimusim.trunk_tracking.phase_tracking import phase_tracks

                displacement = phase_tracks(frames, xy, usable, upstream.SETTINGS)['displacement_px']
            else:
                valid = usable[:, tracking.TORSO].all(1) & np.isfinite(xy[:, tracking.TORSO]).all((1, 2))
                seed = np.flatnonzero(valid)[0]
                masks = torso_bands(frames.shape[1:3], xy[seed, tracking.TORSO])
                if model is None:
                    tracked = ecc_tracks(frames[seed:], masks)
                else:
                    tracked = learned_tracks(args.method, model, frames[seed:], masks, args.device, args.native_resolution)
                displacement = np.pad(tracked, ((seed, 0), (0, 0), (0, 0)), constant_values=np.nan)
            result['tracking_s'] = monotonic() - start_tracking
            result['pelvis_tracked_fraction'] = np.isfinite(displacement[:, 1]).all(1).mean()
            times = times + row.camera_offset_s
            np.savez_compressed(args.output / (row.view_id + '.npz'), times=times, displacement_px=displacement)
            track = dict(times=times, displacement_px=displacement, xy=xy, usable=usable)
            grid, motion, _ = view_motion(track, {}, 'pelvis', 1., HEIGHT)
            keep, values = average_views([(grid, motion)], base['video_t'])
            if not keep.all():
                raise ValueError('Tracking does not span the fixed native comparison interval')
            signal = pendulum(base['video_t'], values)
            pred = targets(base, signal['Accelerometer'], signal['Gyroscope'])
            result.update({key: value for key, value in zip(FEATURES, pred)})
            result['status'] = 'completed' if np.isfinite(pred[2]) else 'no_standing_features'
        except ValueError as error:
            result.update(status='unusable', reason=str(error))
        result['elapsed_s'] = monotonic() - start
        pd.DataFrame(records).to_csv(args.output / 'clips.csv', index=False)
        print(row.view_id, result['status'], round(result['elapsed_s'], 1), result.get('reason', ''), flush=True)


def paired_agreement(data):
    rows = []
    for condition, group in data.groupby('condition'):
        attempted = group.groupby('method').size()
        for feature in FEATURES:
            actual = group.groupby('view_id')[f'real_{feature}'].first()
            estimates = group.pivot(index='view_id', columns='method', values=feature) if feature in group else pd.DataFrame()
            estimates = estimates.reindex(index=actual.index, columns=list(dict.fromkeys(data.method)))
            for challenger in estimates.columns.drop('lk'):
                paired = estimates[['lk', challenger]].join(actual.rename('real')).dropna()
                for method in ['lk', challenger]:
                    real, predicted = paired.real, paired[method]
                    stats = agreement(real.to_numpy(), predicted.to_numpy())
                    rho = spearmanr(real, predicted).statistic if len(real) >= 3 else np.nan
                    rows.append(dict(condition=condition, feature=feature, challenger=challenger, method=method, n_attempted=attempted.get(method, 0), n_available=estimates[method].count(), n_paired=len(real), mae=stats['mae'], icc_a1=stats['icc_a1'], spearman_rho=rho))
    return pd.DataFrame(rows)


def scaled_clips(data, manifest):
    # The smoke views have matching archived Lucas–Kanade landmarks and frame clocks.
    manifest = pd.read_csv(manifest).set_index('view_id', drop=False)
    eligible = data.dropna(subset=['horizontal', 'real_horizontal']).rename(columns={'horizontal': 'virtual_rms', 'real_horizontal': 'real_rms'})
    groups = dict(tuple(eligible.groupby(['method', 'condition'])))
    scaled = data.copy()
    scaled[FEATURES] = np.nan
    scaled['gain'] = np.nan
    for view_id, rows in eligible.groupby('view_id'):
        _, base = clip_trials(manifest.loc[[view_id]])
        valid = base['valid']
        with np.load(TRACKS / 'lk' / view_id / 'tracks.npz') as archived:
            geometry = {key: archived[key] for key in ['times', 'xy', 'usable']}
        for row in rows.itertuples():
            train = groups[row.method, row.condition]
            train = train[train.subject != row.subject]
            if len(train) < 2:
                continue
            _, gain = fit_gain(train, row, ['virtual_rms'])
            with np.load(row.folder / (view_id + '.npz')) as tracks:
                np.testing.assert_allclose(tracks['times'], geometry['times'], atol=1e-6, rtol=0)
                displacement = tracks['displacement_px']
            grid, motion, _ = view_motion(geometry | dict(displacement_px=displacement), {}, 'pelvis', 1., HEIGHT)
            _, values = average_views([(grid, motion)], base['video_t'])
            signal = pendulum(base['video_t'], values)
            acc, gyro = signal['Accelerometer'], signal['Gyroscope']
            centre = acc[valid, :2].mean(0)
            acc[:, :2] = centre + gain * (acc[:, :2] - centre)
            scaled.loc[row.Index, FEATURES] = targets(base, acc, gyro)
            scaled.loc[row.Index, 'gain'] = gain
    scaled['status'] = np.where(np.isfinite(scaled.horizontal), 'completed', 'unavailable_scaled_features')
    return scaled.drop(columns='folder')


def compare(args):
    tables = [pd.read_csv(path / 'clips.csv').set_index('view_id').sort_index() for path in args.compare]
    reference = ['real_' + name for name in FEATURES]
    baseline = pd.concat(tables).query('method == "lk"')[reference]
    for table, path in zip(tables, args.compare):
        expected = sorted(json.loads((path / 'run.json').read_text())['views'])
        if list(table.index) != expected or not table[reference].equals(baseline.reindex(table.index)):
            raise ValueError('Missing views or mismatched reference samples in ' + str(path))
        table['folder'] = path
    data = pd.concat(tables).reset_index()
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    data.drop(columns='folder').to_csv(output / 'clips.csv', index=False)
    paired_agreement(data).to_csv(output / 'agreement.csv', index=False)
    if args.scaled:
        scaled = scaled_clips(data, args.manifest)
        scaled.to_csv(output / 'scaled_clips.csv', index=False)
        paired_agreement(scaled).to_csv(output / 'scaled_agreement.csv', index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--method', choices=TRACKERS)
    parser.add_argument('--manifest', type=Path, default=MANIFEST)
    parser.add_argument('--views', nargs='+')
    parser.add_argument('--repo', type=Path)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--native-resolution', action='store_true', help='Run AllTracker without resizing the torso crop.')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--compare', type=Path, nargs='+')
    parser.add_argument('--scaled', action='store_true', help='Also compare after a gain fit on the other participants in each eye condition.')
    args = parser.parse_args()
    if args.compare:
        compare(args)
    else:
        if not args.views or not args.method or (args.method in LEARNED and not (args.repo and args.checkpoint)):
            parser.error('Tracking requires a method and view IDs. Learned trackers also require a repository and checkpoint.')
        if args.native_resolution and args.method != 'alltracker':
            parser.error('Native resolution is available for AllTracker.')
        run(args)


if __name__ == '__main__':
    main()
