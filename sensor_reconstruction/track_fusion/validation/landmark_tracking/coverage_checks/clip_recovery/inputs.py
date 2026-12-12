"""Select observed video intervals using tracking and recorder clocks, before reading feature values."""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys

import h5py
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from height_gait import COHORTS, FROZEN, STEP3, RUNS
from sensor_reconstruction.common import sha256
from sensor_reconstruction.setup_pilot import STORAGE

CACHE = STORAGE / 'outputs/step3_coverage_20261124'
OUT = STEP3 / 'coverage'
CLOCKS = STORAGE / 'clock_maps_20261027'
LOCAL_CLOCKS = CACHE / 'clocks'
MODEL = STORAGE / 'checkpoints/body_models/smplx/SMPLX_NEUTRAL.npz'


def inventory():
    rows = []
    for cohort, root in COHORTS.items():
        folder = RUNS / 'pilot_20261027' if cohort == 'development' else root
        rows.append(pd.read_csv(folder / 'task_inventory.csv').assign(cohort=cohort))
    table = pd.concat(rows, ignore_index=True)
    # The long Sub021 video contains two disjoint attempts. The session clock locates both.
    anchor = table.query("subject=='Sub021' and task=='tug'").iloc[0]
    folders = Path(anchor.aligned).parents[1]
    logs = [json.loads(f.read_text()) for f in folders.glob('*_MLK_Walk/alignment.json')]
    chosen = [j for j in logs if j['imu_end_s'] - j['imu_start_s'] >= 350]
    if len(chosen) == 1 and not ((table.subject == 'Sub021') & (table.task == 'walk')).any():
        j = chosen[0]
        cam = j['reference_camera']
        mapping = j['imu_camera_maps'][cam]
        assert mapping['method'] == 'shared_source_clock_transfer' and mapping['coverage'] > 0.99 and mapping['rate'] == 1
        offset = mapping['offset_s']
        others = [q['imu_camera_maps'][cam]['offset_s'] + q['imu_end_s'] for q in logs if q['id'] != j['id']]
        assert all(x < offset + j['imu_start_s'] for x in others)
        pose = Path(mapping['pose_source'])
        rec = dict(subject='Sub021', task='walk', condition='6min', trial=j['id'], camera=cam, aligned=j['imu_source'], video=mapping['provenance']['video_file'], pose=str(pose), video_start_s=offset + j['imu_start_s'], video_end_s=offset + j['imu_end_s'], cohort='evaluation', clean_clock_offset=offset + j['cut_elapsed_s'])
        table = pd.concat([table, pd.DataFrame([rec])], ignore_index=True)
    return table


def read_clock(row, cam, measure):
    key = '_'.join([row.subject, row.task, row.condition, cam])
    for root in [CLOCKS, LOCAL_CLOCKS]:
        path = root / key / 'clock.json'
        if path.exists():
            return json.loads(path.read_text())
    if not measure:
        return {}
    video = Path(row.video).parents[1] / cam / Path(row.video).name
    if not video.is_file():
        return {}
    job = dict(key=key, subject=row.subject, task=row.task, condition=row.condition, camera=cam, session=row.trial.split('_')[1].split('-')[0], video=str(video), video_sha256=sha256(video))
    code = 'import sys,json;from pathlib import Path;sys.path.insert(0,sys.argv[1]);from sensor_reconstruction.clock_overlay import measure;measure(json.loads(sys.argv[2]),Path(sys.argv[3]))'
    subprocess.run([str(STORAGE / 'envs/clock_ocr/bin/python'), '-c', code, str(FROZEN), json.dumps(job), str(LOCAL_CLOCKS)], check=True)
    return json.loads((LOCAL_CLOCKS / key / 'clock.json').read_text())


def clock_map(row, cam, measure=False):
    if cam == row.camera:
        return 0.0, 0.0
    clocks = [read_clock(row, k, measure) for k in [cam, row.camera]]

    # Accept consistent recorder ticks even if the old 80-ms origin-spread rule failed.
    def usable(c):
        ticks = c.get('ticks', [])
        return c.get('status') == 'accepted' or (len({v['window'] for v in ticks}) >= 2 and len(ticks) >= 4 and c['read_fraction'] >= 0.8 and c['displayed_clock_consistency'] >= 0.95 and c['uncertainty_bound_s'] <= 0.15)

    if not all(map(usable, clocks)):
        return None
    return clocks[0]['clock_origin_epoch_s'] - clocks[1]['clock_origin_epoch_s'], sum(c['uncertainty_bound_s'] for c in clocks)


def tracks(path):
    with h5py.File(path) as h:
        t = h['timestamps'][:]
        xy = h['keypoints/clean_xy'][:, :23]
        ids = h['track_id'][:]
    finite = np.isfinite(xy).all(axis=2)
    # Enough of the participant to locate a body crop, including a torso and a leg landmark.
    good = (ids >= 0) & (finite[:, [5, 6, 11, 12]].sum(1) >= 2) & finite[:, 13:17].any(1) & (finite[:, :17].sum(1) >= 6)
    return t, xy, ids, good


def ranges(t, good, ids):
    indices = np.flatnonzero(good)
    gaps = (np.diff(t[indices]) > 0.25) | (np.diff(ids[indices]) != 0)
    return [g for g in np.split(indices, np.flatnonzero(gaps) + 1) if len(g) and t[g[-1]] - t[g[0]] >= 1.5]


def walking_windows(t, xy, ids, good):
    # A stationary track can have excellent visibility. Require actual progression and visible feet.
    pelvis = np.nanmean(xy[:, 11:13], axis=1)
    shoulder = np.nanmean(xy[:, 5:7], axis=1)
    candidates = []
    for g in ranges(t, good, ids):
        for start in np.arange(t[g[0]], t[g[-1]] - 4.0, 2.0):
            a = g[(t[g] >= start) & (t[g] <= start + 10.0)]
            duration = t[a[-1]] - t[a[0]]
            extent = np.nanmedian(np.linalg.norm(pelvis[a] - shoulder[a], axis=1))
            if not np.isfinite(extent) or extent < 8 or duration < 4:
                continue
            travel = np.linalg.norm(np.nanpercentile(pelvis[a], 90, axis=0) - np.nanpercentile(pelvis[a], 10, axis=0)) / extent
            feet = np.isfinite(xy[a, 15:17]).all(2).any(1).mean()
            if travel >= 1.3 and feet >= 0.55:
                candidates.append((travel * feet * np.sqrt(duration), a))
    selected = []
    for score, a in sorted(candidates, key=lambda x: -x[0]):
        if all(t[a[-1]] + 1 < t[b[0]] or t[a[0]] > t[b[-1]] + 1 for _, b in selected):
            selected.append((score, a))
        if len(selected) == 5:
            break
    return selected


def select(row):
    candidates = []
    for path in sorted(Path(row.pose).parents[2].glob('ch*/' + Path(row.pose).parent.name + '/pose_clean.h5')):
        cam = path.parent.parent.name
        t, xy, ids, good = tracks(path)
        timing = clock_map(row, cam)
        offset = timing[0] if timing else 0.0
        local = t + offset
        inside = (local >= row.video_start_s) & (local <= row.video_end_s)
        if not inside.any():
            continue
        edge = min(4.0, (row.video_end_s - row.video_start_s) / 3)
        first = inside & (local <= row.video_start_s + edge)
        last = inside & (local >= row.video_end_s - edge)
        frac = lambda mask: good[mask].mean() if mask.any() else 0.0
        if row.task == 'walk':
            winds = walking_windows(t, xy, ids, good & inside)
            score = sum(x[0] for x in winds) / 5
        else:
            score = frac(inside) + min(frac(first), frac(last)) + 0.3 * (frac(first) + frac(last))
        candidates.append((score + 0.03 * (timing is not None), path, cam))
    for _, path, cam in sorted(candidates, reverse=True):
        timing = clock_map(row, cam, True)
        if timing is None:
            continue
        off, uncertainty = timing
        t, xy, ids, good = tracks(path)
        local = t + off
        good &= (local >= row.video_start_s - 1.0) & (local <= row.video_end_s + 1.0)
        groups = ranges(t, good, ids)
        if row.task == 'walk':
            groups = [a for _, a in walking_windows(t, xy, ids, good)]
        if not groups:
            continue
        video = Path(row.video).parents[1] / cam / Path(row.video).name
        if not video.is_file():
            continue
        return [dict(subject=row.subject, task=row.task, condition=row.condition, cohort=row.cohort, camera=cam, reference_camera=row.camera, offset=off, uncertainty=uncertainty, pose=str(path), video=str(video), aligned=row.aligned, track=int(ids[g[0]]), start=t[g[0]], end=t[g[-1]], trial_start=row.video_start_s, trial_end=row.video_end_s) for g in groups]
    return []


def main():
    CACHE.mkdir(exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    table = inventory()
    table = table[table.task.isin(['tug', 'sit_to_stand']) | (table.task.eq('walk') & table.subject.isin(['Sub006', 'Sub021']))]

    def one(row):
        path = CACHE / f'{row.subject}_{row.task}_selection.json'
        if not path.exists() or (row.task == "walk" and not all(x.get("moving_window_qc") for x in json.loads(path.read_text()))):
            selected = select(row)
            if row.task == "walk":
                selected = [x | dict(moving_window_qc=True) for x in selected]
            path.write_text(json.dumps(selected, indent=2))
        return json.loads(path.read_text())

    with ThreadPoolExecutor(6) as pool:
        pieces = list(pool.map(one, table.itertuples(index=False)))
    pd.DataFrame([r for group in pieces for r in group]).to_csv(OUT / 'video_intervals.csv', index=False)


if __name__ == '__main__':
    main()
