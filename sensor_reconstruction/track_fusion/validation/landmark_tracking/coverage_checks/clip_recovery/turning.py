"""Match detected turns by direction and overlap on the paired interval."""

import numpy as np
import pandas as pd

from inputs import OUT, inventory
from height_gait import load_trial
from signals import archive_clips, blocks, crop_video, motion_arrays, virtual_trial
from sensor_reconstruction.compare_pilot import Features, analyze_turns, extract


def turns(trial):
    f = Features(trial, extract(trial))
    analyze_turns(f)
    t = pd.DataFrame(f.rows)
    columns = ['start_s', 'end_s', 'side', 'feature', 'value']
    if t.empty:
        return pd.DataFrame(columns=columns)
    return t[t.feature.isin(['turn_duration', 'turn_peak_angular_speed'])][columns].dropna(subset=['value'])


def main():
    rows = []
    for row in inventory().query("task=='turn_360'").itertuples():
        real = load_trial(row.aligned)
        pairs = []
        for path, offset, cam, uncertainty in archive_clips(row):
            m = motion_arrays(path, offset)
            for t in blocks(real, m):
                v = virtual_trial(real, m, t)
                r = crop_video(real, v['video_t'][0], v['video_t'][-1])
                tables = [turns(x) for x in [r, v]]
                if any(x.empty for x in tables):
                    continue
                a, b = [x.pivot(index=['start_s', 'end_s', 'side'], columns='feature', values='value').reset_index() for x in tables]
                used = set()
                for u in a.itertuples():
                    candidates = []
                    for w in b.itertuples():
                        overlap = min(u.end_s, w.end_s) - max(u.start_s, w.start_s)
                        if w.Index not in used and u.side == w.side and overlap > 0:
                            candidates.append((overlap, w))
                    if candidates:
                        _, w = max(candidates, key=lambda pair: pair[0])
                        used.add(w.Index)
                        pairs.append((u, w))
        for feature in ['turn_duration', 'turn_peak_angular_speed']:
            vals = [np.mean([getattr(p[k], feature) for p in pairs]) if pairs else np.nan for k in [0, 1]]
            rows.append(dict(subject=row.subject, cohort=row.cohort, task=row.task, condition=row.condition, feature=feature, real=vals[0], current=vals[1], height=vals[1], height_standing=vals[1], pairs=len(pairs), rule='overlapping_same_direction_turns'))
    pd.DataFrame(rows).to_csv(OUT / 'turns.csv', index=False)


if __name__ == '__main__':
    main()
