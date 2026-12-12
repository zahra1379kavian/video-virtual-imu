"""Diagnose TUG on matched intervals. Recorded-signal substitutions are scoring controls."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

from motion import TRUNK
from shared.background import view_data
from shared.evaluation import GRAVITY, band, held_half_share, load_pair, longest
from shared.inputs import RUN, catalog
from turns_and_chair_rises.tracking import OUT


def phases(row, name, times):
    data = pd.read_csv(Path(row['clip'])/'comparison'/(name + '_phases.csv')).query("lane=='task'")
    labels = np.full(len(times),'unclassified',dtype='<U32')
    for r in data.itertuples():
        labels[(times >= r.video_start_s) & (times < r.video_end_s)] = r.phase
    return labels


def diagnose(row, views):
    real, base = load_pair(row)
    t, fs = base['video_t'],base['fs']
    visible = {}
    for view in views:
        valid = np.isfinite(view['xy'][:,[5,6,11,12]]).all(2).sum(1) >= 3
        visible[view['row'].camera] = np.interp(t,view['t'],valid.astype(float),left=0,right=0) > .5
    any_view = np.logical_or.reduce(list(visible.values()))
    main = visible.get(row['camera'],np.zeros(len(t),bool))
    actual, predicted = [phases(row,n,t) for n in ['real','simulated']]
    outcomes = []
    for sid in TRUNK:
        a,b = [x['sensors'][sid] for x in [real,base]]
        valid = real['valid'] & base['valid'] & a['valid'] & b['valid']
        for s in [a,b]:
            for name in ['Accelerometer','Gyroscope','Orientation']:
                valid &= np.isfinite(s['values'][name]).all(1)
            valid &= np.linalg.norm(s['values']['Orientation'],axis=1) > .1
        span = longest(valid)
        if span.stop - span.start < 2.5 * fs:
            continue
        observed, simulated = [s['values']['Accelerometer'][span] for s in [a,b]]
        rotations = [Rotation.from_quat(s['values']['Orientation'][span][:,[1,2,3,0]]) for s in [a,b]]
        ga,gb = [r.inv().apply(GRAVITY) for r in rotations]
        da,db = observed-ga,simulated-gb
        world_yaw = [r.apply(s['values']['Gyroscope'][span])[:,2] for r,s in zip(rotations,[a,b])]
        known = band(observed,fs,.1,1.)
        values = dict(baseline=simulated, simulated_gravity=gb, real_gravity=ga, replace_gravity=ga+db, replace_translation=gb+da)
        shares = {k:held_half_share(band(v,fs,.1,1.),known) for k,v in values.items()}
        yaw = [band(y,fs,.1,2.5) for y in world_yaw]
        r = np.corrcoef(*yaw)[0,1]
        complete = {'chair_rise','outward_walk','180_turn','return_walk','chair_turn_and_sit'}.issubset(set(actual))
        outcomes.append(dict(clip_id=row['clip_id'],subject=row['subject'],cohort=row['cohort'],sensor=sid,seconds=len(known)/fs,full_record_s=row['reference_recorded_duration_s'],main_visible=main[span].mean(),any_visible=any_view[span].mean(),phase_agreement=(actual[span]==predicted[span]).mean(),real_phases='|'.join(pd.unique(actual)),virtual_phases='|'.join(pd.unique(predicted)),all_real_phases=complete,yaw_rate_r=r,gravity_share=held_half_share(band(gb,fs,.1,1.),band(ga,fs,.1,1.)),translation_share=held_half_share(band(db,fs,.1,1.),band(da,fs,.1,1.)),**shares))
    return outcomes


def run(cohort):
    rows = catalog().query("task=='tug' and cohort==@cohort")
    ready = pd.read_csv(RUN/'manifest.csv').query("task=='tug' and status=='ready'")
    output = []
    for row in rows.to_dict('records'):
        cameras = ready[ready.clip_id.eq(row['clip_id'])].to_dict('records')
        views = view_data(row,[SimpleNamespace(**v) for v in cameras],RUN)
        output.extend(diagnose(row,views))
    df = pd.DataFrame(output)
    df.to_csv(OUT / ('tug_diagnosis_' + cohort + '.csv'),index=False)
    print(df[df.sensor.eq('6360')].median(numeric_only=True).round(3))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cohort',choices=['development','evaluation'])
    run(parser.parse_args().cohort)
