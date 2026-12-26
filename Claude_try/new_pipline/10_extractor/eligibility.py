"""Replicate eligibility rules on the clipped trial, separately for worn, nominal, and Stage A."""
import numpy as np
from imu_feature_math import usable_segments,temporal_features
from sensor_reconstruction import compare_pilot as ext
import reconstruct_virtual_imus as m
def prepared(trial):
    if trial['attrs'].get('stage')=='simulated':
        trial=trial|dict(sensors={s:v|dict(attrs=v['attrs']|m.virtual_mount(s)) for s,v in trial['sensors'].items()})
    return trial
def checks(trial,task):
    trial=prepared(trial)
    ph=ext.extract(trial)
    lane=ph['lanes']['task']
    if task=='walk':
        windows=list(usable_segments(trial,['6360'],['Accelerometer','Orientation'],lane=='straight_walking',3))
        n=0
        timing=False
        events=temporal_features(trial,ph)
        for a,b in windows:
            cycles=[x for x in ph['cycles'] if x['eligible'] and a<=x['ic']<x['next_ic']<b]
            count=max(sum(x['side']==s for x in cycles) for s in ('left','right'))
            n=max(n,count)
            local={x['feature'] for x in events if x['start_s']>=trial['t'][a] and x['end_s']<=trial['t'][b-1]}
            timing|=count>=5 and {'step_time','stride_time'}<=local
        return {'usable':bool(windows),'five_on_one_side':n>=5,'five_and_timing':timing}
    if task=='tug':
        def events(label):return [x for x in ph['transitions'] if x['phase']==label and x['complete']]
        rise,lower=events('rising'),events('lowering')
        ordered=bool(rise and lower and rise[0]['start']<lower[-1]['end'])
        a,b=(rise[0]['start'],lower[-1]['end']) if ordered else (0,0)
        labels=lane[a:b]
        both=ordered and all(np.any(labels==k) for k in ['outward_walk','180_turn','return_walk'])
        continuous=both and np.all(np.diff(trial['t'][a:b])<=1.5/trial['fs']) and 'unclassified' not in labels
        # Match the published extractor's check verbatim for diagnostics. Test
        # chronological order separately without changing the reported features.
        strict=False
        if continuous and rise[0]['end']<=lower[-1]['start']:
            indices=[np.flatnonzero(labels==label) for label in ['outward_walk','180_turn','return_walk']]
            strict=bool(indices[0].max()<indices[1].min() and indices[1].max()<indices[2].min())
        return {'strict_sequence':strict,'rise':bool(rise),'lower':bool(lower),'ordered':ordered,'ordered_plus_walks_turn':both,'continuous_full':continuous}
    return {}
