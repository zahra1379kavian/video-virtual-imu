"""Recover gait speed, cadence and stride variability from the same observed walking intervals."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json

import numpy as np
import pandas as pd

from inputs import CACHE, OUT, inventory
from height_gait import load_trial
from signals import archive_clips, blocks, body_scale, crop_video, extra_clips, motion_arrays, virtual_trial
from sensor_reconstruction.compare_pilot import extract
from imu_feature_math import foot_strides, temporal_features

SOURCES = ['real', 'current', 'height']


def observations(trial):
    phase = extract(trial)
    temporal = temporal_features(trial, phase)
    result = []
    for name, settings in [('standard', {}), ('relaxed', dict(stationary_gyro_deg_s=45.0, stationary_acc_tolerance=2.5, stationary_min_s=0.04))]:
        strides, _ = foot_strides(trial, phase, settings)
        for r in strides:
            labels = phase['lanes']['task'][r['start_index'] : r['end_index'] + 1]
            # Allow brief unclassified portions near an event; exclude recognized turns.
            no_turn = not any('turn' in s for s in np.unique(labels))
            result.append(dict(kind=name, side=r['side'], speed=r['speed_m_s'], straight=r['straight'], no_turn=no_turn, duration=r['duration_s'], start_s=trial['video_t'][r['start_index']], end_s=trial['video_t'][r['end_index']], length_m=r['length_m']))
    for side in ['left', 'right']:
        contacts = sorted(e['index'] for e in phase['events'] if e['event'] == 'IC' and e['side'] == side)
        for a, b in zip(contacts, contacts[1:]):
            dt = trial['t'][b] - trial['t'][a]
            labels = np.unique(phase['lanes']['task'][a : b + 1])
            if 0.35 <= dt <= 4 and not any('turn' in x for x in labels):
                result.append(dict(kind='ic_interval', side=side, duration=dt))
    for r in temporal:
        if r['feature'] in ['step_time', 'stride_time']:
            result.append(dict(kind=r['feature'], side=r['side'], duration=r['value']))
    return result


def estimate(rows, feature, tier):
    if feature == 'gait_speed':
        kind = ['standard', 'standard', 'standard', 'relaxed'][tier]
        keep = 'straight' if tier < 2 else 'no_turn'
        sides = [[r['speed'] for r in rows if r['kind'] == kind and r['side'] == s and r[keep]] for s in ['left', 'right']]
        means = [np.mean(x) for x in sides if x]
        return np.mean(means) if len(means) >= (2 if tier == 0 else 1) else np.nan
    if feature == 'cadence':
        steps = [r['duration'] for r in rows if r['kind'] == 'step_time']
        return 60 / np.mean(steps) if steps else np.nan
    kind = 'stride_time' if tier < 3 else 'ic_interval' if tier == 3 else 'relaxed'
    sides = [[r['duration'] for r in rows if r['kind'] == kind and r['side'] == s and (tier < 4 or r['no_turn'])] for s in ['left', 'right']]
    minimum = 5 if tier == 0 else 3 if tier == 1 else 2
    values = [100 * np.std(x, ddof=1) / np.mean(x) for x in sides if len(x) >= minimum]
    return np.mean(values) if len(values) >= (2 if tier == 0 else 1) else np.nan


def run_subject(rec):
    row = pd.Series(rec)
    dest = CACHE / f'{row.subject}_walking_results.json'
    stride_file = CACHE / f'{row.subject}_walking_strides.csv.gz'
    if dest.exists() and stride_file.exists():
        saved = json.loads(dest.read_text())
        if saved and all(r.get('rule_version') == (3 if row.subject in ['Sub006', 'Sub021'] else 2) for r in saved):
            return saved
    records = archive_clips(row) or extra_clips(row)
    if not records:
        return []
    motions = [motion_arrays(p, off) for p, off, _, _ in records]
    scale, height_source = body_scale(row, motions)
    actual = load_trial(row.aligned)
    if pd.notna(row.get('clean_clock_offset')):
        actual['video_t'] = actual['t'] + row.clean_clock_offset
    gathered = {s: [] for s in SOURCES}
    spans = []
    strides = []
    for motion, (path, off, cam, uncertainty) in zip(motions, records):
        for t in blocks(actual, motion):
            cur = virtual_trial(actual, motion, t)
            adj = virtual_trial(actual, motion, t, scale)
            real = crop_video(actual, cur['video_t'][0], cur['video_t'][-1])
            for source, trial in zip(SOURCES, [real, cur, adj]):
                pooled = observations(trial)
                gathered[source].extend(pooled)
                strides.extend(v | dict(subject=row.subject, source=source, motion=str(path), camera=cam) for v in pooled if v['kind'] in ['standard', 'relaxed'])
            spans.append(dict(motion=str(path), start=real['video_t'][0], end=real['video_t'][-1], camera=cam, clock_bound=uncertainty))
    rows = []
    for f in ['gait_speed', 'cadence', 'stride_time_cv']:
        sources = SOURCES if f == 'gait_speed' else SOURCES[:2]
        options = ['standard_bilateral', 'standard_available_side', 'standard_nonturn', 'relaxed_stance_nonturn'] if f == 'gait_speed' else ['standard_5_each_side', '3_cycles_available_side', '2_cycles_available_side', '2_initial_contact_intervals_available_side', '2_relaxed_stance_intervals_available_side'] if f == 'stride_time_cv' else ['step_times']
        for tier, rule in enumerate(options):
            vals = [estimate(gathered[k], f, tier) for k in sources]
            if np.isfinite(vals).all():
                break
        rows.append(dict(subject=row.subject, cohort=row.cohort, task=row.task, condition=row.condition, feature=f, real=vals[0], current=vals[1], height=vals[-1], height_standing=vals[-1], rule=rule, rule_version=(3 if row.subject in ['Sub006', 'Sub021'] else 2), scale=scale, height_source=height_source, clips=len(spans), seconds=sum(s['end'] - s['start'] for s in spans)))
    pd.DataFrame(strides).to_csv(stride_file, index=False)
    dest.write_text(json.dumps(rows))
    (CACHE / f'{row.subject}_walking_intervals.json').write_text(json.dumps(spans))
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=5)
    parser.add_argument('--archived-only', action='store_true')
    args = parser.parse_args()
    records = inventory().query("task=='walk'")
    if args.archived_only:
        records = records[~records.subject.isin(['Sub006', 'Sub021'])]
    with ProcessPoolExecutor(args.workers) as pool:
        result = list(pool.map(run_subject, records.to_dict('records')))
    combined = pd.DataFrame([r for group in result for r in group])
    combined.to_csv(OUT / 'walking.csv', index=False)
    per_subject = [pd.read_csv(CACHE / f'{s}_walking_strides.csv.gz') for s in sorted(combined.subject.unique())]
    pd.concat(per_subject, ignore_index=True).to_csv(OUT.parent / 'height_gait_strides.csv', index=False)
