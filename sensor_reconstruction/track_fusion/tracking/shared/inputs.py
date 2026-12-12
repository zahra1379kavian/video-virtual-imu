"""Build the five-camera inventory from the frozen paired clips and recorder clocks."""

from study_paths import FUSION_ARCHIVE, TRACKING_CACHE

from study_paths import STUDY_STORE

import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
ARCHIVE = FUSION_ARCHIVE
STORAGE = STUDY_STORE
OUTPUTS = STORAGE / 'outputs'
ROOTS = {name: OUTPUTS / f'{run}_clock_checked_20261027' for name, run in [('development', 'pilot'), ('evaluation', 'main')]}
FROZEN = ROOTS['evaluation'] / 'frozen_project_v3'
RUN = TRACKING_CACHE / 'results'
STANDING = ARCHIVE / 'Results/GVHMR_WIMUSim_enhancement/analysis/step1/manifest.csv'
CAMERAS = ['ch1', 'ch2', 'ch3', 'ch4', 'ch5']
CLOCKS = [STORAGE / 'clock_maps_20261027', OUTPUTS / 'step3_coverage_20261124/clocks']
PARTS = {'6360': ([11, 12], [5, 6], .12, .21), '7490': ([5, 6], [11, 12], .23, .22), '7507': ([1, 2], [5, 6], .03, .14), '6306': ([11], [13], .48, .12), '6307': ([12], [14], .48, .12), '7450': ([13], [15], .62, .09), '7464': ([14], [16], .62, .09), '7469': ([19], [17, 18], .47, .15), '7452': ([22], [20, 21], .47, .15), '7457': ([5], [7], .46, .10), '7461': ([6], [8], .46, .10), '7468': ([7], [9], .76, .09), '7467': ([8], [10], .76, .09), '7449': ([9], [7], -.19, .07), '7445': ([10], [8], -.19, .07)}


def pose(path):
    with h5py.File(path) as h:
        times = h['timestamps'][:]
        xy = h['keypoints/clean_xy'][:, :23].astype(float)
        ids = h['track_id'][:]
    xy[ids < 0] = np.nan
    return times, xy


def torso_size(xy):
    return np.linalg.norm(landmarks(xy, [5, 6]) - landmarks(xy, [11, 12]), axis=-1)


def landmarks(xy, inds):
    if len(inds) == 1:
        return xy[..., inds[0], :]
    a, b = xy[..., inds[0], :], xy[..., inds[1], :]
    return np.where(np.isfinite(a), np.where(np.isfinite(b), (a + b) / 2, a), b)


def read_clock(key):
    for folder in CLOCKS:
        path = folder / key / 'clock.json'
        if not path.exists():
            continue
        c = json.loads(path.read_text())
        ticks = c.get('ticks', [])
        consistent = len({v['window'] for v in ticks}) >= 2 and len(ticks) >= 4 and c.get('read_fraction', 0) >= .8 and c.get('displayed_clock_consistency', 0) >= .95
        if c.get('status') == 'accepted' or (consistent and c.get('uncertainty_bound_s', np.inf) <= .15):
            return c['clock_origin_epoch_s'], c['uncertainty_bound_s'], str(path)
    return np.nan, np.nan, ''


def catalog():
    data = []
    for cohort, root in ROOTS.items():
        table = pd.read_csv(root / 'dataset_catalog.csv')
        heights = pd.read_csv(root / 'body_scale_by_participant.csv').set_index('subject')
        table['height_m'] = table.subject.map(heights.recorded_height_m)
        table['mesh_height_m'] = table.subject.map(heights.canonical_mesh_height_median_m)
        data.append(table.assign(cohort=cohort))
    frame = pd.concat(data, ignore_index=True)
    frame['clip_id'] = frame['clip'].map(lambda p: Path(p).name)
    return frame


def inventory(clips, output):
    standing = pd.read_csv(STANDING).set_index('view_id')
    saved = [pd.read_csv(root / 'camera_clock_offsets.csv') for root in ROOTS.values()]
    clocks = pd.concat(saved).drop_duplicates(['subject', 'task', 'condition', 'camera', 'reference_camera']).set_index(['subject', 'task', 'condition', 'camera', 'reference_camera'])
    rows = []
    for r in clips.itertuples(index=False):
        clip = json.loads((Path(r.clip) / 'clip.json').read_text())
        source, pos = Path(clip['source_video']), Path(clip['pose'])
        for cam in CAMERAS:
            prefix = f'{r.subject}_{r.task}_{r.condition}_'
            key = prefix + cam
            path = pos.parents[2] / cam / pos.parent.name / pos.name
            video = source.parents[1] / cam / source.name
            offset, uncertainty, clock = np.nan, np.nan, ''
            if cam == r.reference_camera:
                offset, uncertainty, clock = 0., 0., 'reference_camera'
            elif key in standing.index and standing.loc[key, 'reference_camera'] == r.reference_camera and standing.loc[key, 'status'] == 'ready':
                s = standing.loc[key]
                offset, uncertainty, clock = float(s.camera_offset_s), float(s.clock_uncertainty_s), s.clock_path
            else:
                k = (r.subject, r.task, r.condition, cam, r.reference_camera)
                if k in clocks.index and pd.notna(clocks.loc[k, 'offset_s']):
                    s = clocks.loc[k]
                    offset, uncertainty, clock = float(s.offset_s), float(s.uncertainty_bound_s), 'frozen_clock_conversion'
                else:
                    a, au, clock = read_clock(key)
                    b, bu, _ = read_clock(prefix + r.reference_camera)
                    offset, uncertainty = a - b, au + bu
            saved_view = standing.loc[key] if key in standing.index else {}
            hashes = clip.get('input_sha256', {})
            status = 'ready' if np.isfinite(offset) else 'unchecked_clock'
            start, end = r.paired_start_s, r.paired_end_s
            x = dict(scope=r.cohort, view_id=f'{r.clip_id}__{cam}', clip_id=r.clip_id, subject=r.subject, task=r.task, condition=r.condition, camera=cam, reference_camera=r.reference_camera, paired_start_s=start, paired_end_s=end, frozen_clip=r.clip, source_video=str(video), pose=str(path), clock_path=clock, camera_offset_s=offset, clock_uncertainty_s=uncertainty, camera_start_s=start - offset, camera_end_s=end - offset, height_m=r.height_m, status=status)
            x.update(pose_sha256=hashes.get(str(path), saved_view.get('pose_sha256', '')), video_sha256=hashes.get(str(video), saved_view.get('video_sha256', '')), reference_clock_path=saved_view.get('reference_clock_path', ''), clock_sha256=saved_view.get('clock_sha256', ''), reference_clock_sha256=saved_view.get('reference_clock_sha256', ''), coverage_clock='checked' if np.isfinite(offset) else 'unshifted estimate')
            if not path.is_file() or not video.is_file():
                rows.append(x | dict(status='missing_pose_or_video'))
                continue
            t, xy = pose(path)
            q = offset if np.isfinite(offset) else 0.
            inside = (t + q >= start) & (t + q <= end)
            xy = xy[inside]
            visible = np.isfinite(xy).all(2)
            trunk = np.isfinite(torso_size(xy))
            feet = visible[:, 17:20].any(1) & visible[:, 20:23].any(1)
            heights = torso_size(xy[trunk]) / .30
            x.update(torso_fraction=trunk.mean() if len(trunk) else 0., feet_fraction=feet.mean() if len(feet) else 0., height_px=np.median(heights) if len(heights) else np.nan)
            if status == 'ready' and (not len(trunk) or trunk.mean() < .12):
                x['status'] = 'insufficient_torso_visibility'
            rows.append(x)
    manifest = pd.DataFrame(rows)
    manifest.to_csv(output / 'manifest.csv', index=False)
    return manifest
