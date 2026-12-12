"""Apply the locked eyes-closed Step 2 winner to recovered reference-clock intervals."""

import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from inputs import MODEL, OUT, RUNS, clock_map, inventory
from height_gait import STEP3, load_trial, virtual_imu
from signals import blocks, crop_video, motion_arrays, virtual_trial

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tracker_comparison'))
from sweep import FEATURES, average_views, pendulum, step1, targets, view_motion
from sensor_reconstruction.track_fusion.body_model_enhancement.gvhmr_wimusim.trunk_tracking import step1 as upstream


def run():
    cv2.setNumThreads(1)
    old = STEP3.parent / 'tracker_comparison'
    refs = pd.read_csv(old / 'references.csv')
    inputs = pd.read_csv(old / 'inputs_original.csv.gz')
    train = inputs.query("condition=='eyes_closed' and tracker=='lk' and camera=='average' and motion=='pelvis' and upper_hz==1").merge(refs, on=['subject', 'condition'])
    train = train.rename(columns={'pendulum_horizontal': 'virtual_rms', 'real_horizontal': 'real_rms'}).dropna(subset=['virtual_rms', 'real_rms'])
    assert not set(train.subject) & {'Sub009', 'Sub022'}
    _, gain = step1.fit_gain(train, None, ['virtual_rms'])
    results = []
    views_log = []
    for row in inventory().query("condition=='eyes_closed' and subject in ['Sub009','Sub022']").itertuples():
        folder = next(f for f in (RUNS / 'main_20261027').glob(row.subject + '_ch*_sway_eyes_closed_*') if (f / 'gvhmr/hmr4d_results.pt').is_file())
        cam = folder.name.split('_')[1]
        off, uncertainty = clock_map(row, cam)
        path = folder / 'simulation/motion.npz'
        if path.exists():
            m = motion_arrays(path, off)
        else:
            m = virtual_imu.load_gvhmr(folder / 'gvhmr/hmr4d_results.pt', folder / 'timing.npz', MODEL)
            m['times'] += off
        actual = load_trial(row.aligned)
        t = max(blocks(actual, m), key=len)
        base = virtual_trial(actual, m, t)
        lo, hi = base['video_t'][[0, -1]]
        views = []
        for k in ['ch1', 'ch2', 'ch3']:
            path = Path(row.pose).parents[2] / k / Path(row.pose).parent.name / 'pose_clean.h5'
            vid = Path(row.video).parents[1] / k / Path(row.video).name
            if not path.is_file() or not vid.is_file():
                continue
            timing = clock_map(row, k, True)
            if timing is None:
                continue
            offset, bound = timing
            args = dict(pose=str(path), source_video=str(vid), paired_start_s=lo, paired_end_s=hi, camera_start_s=lo - offset, camera_end_s=hi - offset)
            log = dict(subject=row.subject, camera=k, offset_s=offset, uncertainty_s=bound)
            try:
                frames, stamps, xy, usable, _, _ = upstream.tracking.read_clip(args)
                track = upstream.tracking.lk_tracks(frames, stamps, xy, usable, upstream.SETTINGS)
                track.update(times=stamps + offset, xy=xy, usable=usable)
                grid, values, _ = view_motion(track, {}, 'pelvis', 1.0, 0.9)
                views.append((grid, values))
                log['status'] = 'used'
            except ValueError as e:
                log['status'] = str(e)
            views_log.append(log)
        if not views:
            continue
        base = crop_video(base, lo + 0.30, hi - 0.30)
        real = crop_video(actual, base['video_t'][0], base['video_t'][-1])
        valid = real['valid'] & real['sensors']['6360']['valid'] & base['valid']
        base['valid'] = valid
        real['valid'] = valid
        use, move = average_views(views, base['video_t'])
        assert use.all()
        phys = pendulum(base['video_t'], move)
        acc = phys['Accelerometer'].copy()
        centre = acc[valid, :2].mean(0)
        acc[:, :2] = centre + gain * (acc[:, :2] - centre)
        pred = targets(base, acc, phys['Gyroscope'])
        original = base['sensors']['6360']['values']
        sensor = real['sensors']['6360']['values']
        ref = targets(real, sensor['Accelerometer'], sensor['Gyroscope'])
        baseline = targets(base, original['Accelerometer'], original['Gyroscope'])
        for f, a, b, c in zip(step1.TARGETS, ref, baseline, pred):
            results.append(dict(subject=row.subject, cohort=row.cohort, task='sway', condition=row.condition, feature=f, real=a, current=b, height=b, height_standing=c, rule='locked_step2_lk_gain', gain=gain, training_n=len(train), start_s=real['video_t'][0], end_s=real['video_t'][-1], views=len(views)))
    pd.DataFrame(views_log).to_csv(OUT / 'standing_views.csv', index=False)
    pd.DataFrame(results).to_csv(OUT / 'standing_added.csv', index=False)


if __name__ == '__main__':
    run()
