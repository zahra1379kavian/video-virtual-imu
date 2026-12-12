"""Rank alternate chair views using only visible posture changes in each video."""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np
import pandas as pd

from chair import endpoints, transitions
from inputs import CACHE, OUT, clock_map, inventory, ranges, tracks


def view(row, path, offset):
    t, xy, ids, tracked = tracks(path)
    sides = []
    for hip, knee, ankle in [(11, 13, 15), (12, 14, 16)]:
        thigh = xy[:, hip] - xy[:, knee]
        shank = xy[:, ankle] - xy[:, knee]
        product = np.linalg.norm(thigh, axis=1) * np.linalg.norm(shank, axis=1)
        dot = np.sum(thigh * shank, axis=1) / np.where(product > 10, product, np.nan)
        sides.append(180 - np.degrees(np.arccos(np.clip(dot, -1, 1))))
    with np.errstate(invalid='ignore'):
        flex = np.nanmean(sides, axis=0)
    good = tracked & np.isfinite(flex) & (t + offset >= row.video_start_s - 0.8) & (t + offset <= row.video_end_s + 0.8)
    groups = ranges(t, good, ids)
    traces = []
    events = []
    for i, g in enumerate(groups):
        times = np.arange(t[g[0]], t[g[-1]], 1 / 30)
        sig = np.interp(times, t[g], flex[g])
        b = pd.DataFrame(dict(t=times + offset, angle=sig, block=i))
        traces.extend(sig)
        events.extend(transitions(b, 'angle'))
    if not traces:
        return -1, {}
    result = endpoints(events, row.task, row.video_start_s, row.video_end_s, np.array(traces))
    f = 'tug_total_duration' if row.task == 'tug' else 'five_rise_duration'
    score = float(np.isfinite(result[f][0]))
    e1 = [e['excursion'] for e in events if e['direction'] == 'rise' and e['start'] < row.video_start_s + 0.4 * (row.video_end_s - row.video_start_s)]
    e2 = [e['excursion'] for e in events if e['direction'] == 'seat' and e['end'] > row.video_end_s - 0.4 * (row.video_end_s - row.video_start_s)]
    if row.task == 'tug':
        score += min(90.0, max(e1 or [0]), max(e2 or [0])) / 100
    else:
        score += min(5, result['complete_rise_count'][0]) / 6
    return score, result


def plan(row):
    prior = json.loads((CACHE / f'{row.subject}_{row.task}_selection.json').read_text())
    first = prior[0]['camera'] if prior else ''
    candidates = []
    for path in sorted(Path(row.pose).parents[2].glob('ch*/' + Path(row.pose).parent.name + '/pose_clean.h5')):
        cam = path.parent.parent.name
        if cam == first:
            continue
        mapped = clock_map(row, cam)
        off = mapped[0] if mapped else 0.0
        score, _ = view(row, path, off)
        if score > 0:
            candidates.append((score, path, cam))
    for _, path, cam in sorted(candidates, reverse=True):
        mapped = clock_map(row, cam, True)
        if mapped is None:
            continue
        offset, uncertainty = mapped
        score, est = view(row, path, offset)
        if score <= 0:
            continue
        t, xy, ids, tracked = tracks(path)
        groups = ranges(t, tracked & (t + offset >= row.video_start_s - 1.0) & (t + offset <= row.video_end_s + 1.0), ids)
        video = Path(row.video).parents[1] / cam / Path(row.video).name
        rec = [dict(subject=row.subject, task=row.task, condition=row.condition, cohort=row.cohort, camera=cam, reference_camera=row.camera, offset=offset, uncertainty=uncertainty, pose=str(path), video=str(video), aligned=row.aligned, track=int(ids[g[0]]), start=t[g[0]], end=t[g[-1]], trial_start=row.video_start_s, trial_end=row.video_end_s) for g in groups]
        return rec, [(f, v[0], v[1], v[2]) for f, v in est.items()]
    return [], []


def main():
    # Process missing observed endpoints; never use the size or sign of a paired error.
    table = pd.read_csv(OUT / 'chair.csv')
    strict = pd.read_csv(OUT.parent / 'strict/participant_predictions.csv')
    strict = strict[strict.in_comparison][['subject', 'feature']].assign(original=True)
    failed = table[~np.isfinite(table.real) | ~np.isfinite(table.current)].merge(strict, on=['subject', 'feature'], how='left')
    failed = failed[failed.original.isna()]
    requests = set(zip(failed.subject, failed.task))

    def one(row):
        path = CACHE / f'{row.subject}_{row.task}_alternate_selection.json'
        if not path.exists():
            records, est = plan(row)
            path.write_text(json.dumps(records, indent=2))
            path.with_name(path.name.replace('selection', 'pose_endpoints')).write_text(json.dumps(est))

    with ThreadPoolExecutor(5) as pool:
        list(pool.map(one, [r for r in inventory().itertuples() if (r.subject, r.task) in requests]))


if __name__ == '__main__':
    main()
