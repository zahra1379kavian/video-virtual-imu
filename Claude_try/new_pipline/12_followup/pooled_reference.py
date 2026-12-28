"""Pooled read-out against the study extractor's nearest feature, on the same people. Exploratory.

For each pair below, the people who have the extractor's feature for every key (worn, GVHMR and refined body, same
clips) and the pooled feature for every side are kept, and both rank agreements with worn are computed on them.
Usage: pooled_reference.py  ->  pooled_reference.csv   (run pooled_readout.py first)
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import features
import score
import vimu

HERE = Path(__file__).resolve().parent
K = features.KEYS
PAIRS = [('walk', 'lumbar_amp_all', None, 'walk', 'gait_acceleration_rms'),
         ('walk', 'lumbar_amp_rep', None, 'walk', 'gait_acceleration_rms'),
         ('rise', 'sternum_speed', None, 'sit_to_stand', 'rising_peak_trunk_angular_speed'),
         ('rise', 'transition_time', None, 'sit_to_stand', 'rising_duration'),
         ('turn', 'steps_per_turn', 'turn_360', 'turn_360', 'turn_step_count'),
         ('turn', 'steps_per_turn', 'tug', 'tug', 'turn_step_count')]

if __name__ == '__main__':
    members = set(vimu.catalog('evaluation').subject)
    ext = score.pair(['gv', 'htdref'])
    ext = ext[ext.subject.isin(members)]
    rows = []
    for panel, feature, unit, task, name in PAIRS:
        p = pd.read_csv(HERE / f'private/pooled_{panel}_people.csv')
        p = p[p.feature.eq(feature) & (p.unit.eq(unit) if unit else True)]
        wide = p.pivot_table(index=['subject', 'unit'], columns='src', values='value').dropna()
        units = sorted(set(wide.index.get_level_values('unit')))
        have = set.intersection(*[set(wide.xs(u, level='unit').index) for u in units])
        e = ext[ext.task.eq(task) & ext.feature.eq(name)].dropna(subset=['worn', 'gv', 'htdref'])
        keys = [g.set_index('subject') for _, g in e.groupby(K)]
        if not keys:
            continue
        people = sorted(have & set.intersection(*[set(k.index) for k in keys]))
        if len(people) < 10:
            rows.append(dict(panel=panel, feature=feature, unit=unit or '', extractor=name, people=len(people)))
            continue
        item = dict(panel=panel, feature=feature, unit=unit or '', extractor=name, people=len(people), keys=len(keys))
        for v, col in (('gv', 'gv'), ('htd', 'htdref')):
            item[f'extractor_{v}'] = float(np.mean([spearmanr(k.loc[people, col], k.loc[people, 'worn'])[0] for k in keys]))
            item[f'pooled_{v}'] = float(np.mean([spearmanr(wide.xs(u, level='unit').loc[people, v],
                                                           wide.xs(u, level='unit').loc[people, 'worn'])[0] for u in units]))
        rows.append(item)
    out = pd.DataFrame(rows)
    out.to_csv(HERE / 'pooled_reference.csv', index=False)
    pd.set_option('display.width', 220)
    print(out.round(3).to_string(index=False))
