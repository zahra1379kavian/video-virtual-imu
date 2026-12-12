"""Produce the Section 6, paired feature, and participant tables from the locked Stage 7 readback."""

import json

import numpy as np
import pandas as pd

from shared.evaluation import FEATURE_KEYS, agreement
from shared.inputs import RUN
from camera_geometry.geometry import OUT

NAMES = {'6360':'lumbar','7490':'sternum','7507':'forehead','6306':'left thigh','6307':'right thigh','7450':'left shank','7464':'right shank','7469':'left foot','7452':'right foot','7457':'left upper arm','7461':'right upper arm','7468':'left forearm','7467':'right forearm','7449':'left hand','7445':'right hand'}


def family(f):
    if any(x in f for x in ['frequency','spectral','power','harmonic','freezing','entropy']):
        return 'frequency and signal regularity'
    if any(x in f for x in ['_sd','_cv','variability','asymmetry','symmetry','right_left','coordination','separation','delay']):
        return 'variability, symmetry and coordination'
    if any(x in f for x in ['duration','time','cadence','count','steps','onset','percent']):
        return 'timing and events'
    if any(x in f for x in ['pitch','inclination','tilt','angle','flexion','excursion','heading','angular']):
        return 'orientation and angular motion'
    if f.startswith('sway'):
        return 'sway amplitude, trajectory and dynamics'
    return 'movement magnitude and spatial gait'


def paper_signals():
    cols = ['condition','cohort','task','subject','clip_id','sensor','signal','band','method']
    signals = pd.read_csv(OUT/'scoreboard/signal_clips.csv',dtype={'sensor':str})
    other = pd.read_csv(OUT/'scoreboard/another_person_waveform_control.csv',dtype={'sensor':str})
    other = other[cols+['waveform_share']].rename(columns={'waveform_share':'other_person_share'})
    scores = signals.merge(other,on=cols,how='left',validate='one_to_one')
    scores['site'] = scores.sensor.map(NAMES)
    scores['region'] = scores.site.str.replace(r'^(left|right) ','',regex=True)
    scores.method = scores.method.replace({'candidate':'final'})
    metrics = ['size_ratio','waveform_share','other_person_share','aligned_correlation']
    for label,anatomy in [('section6_sensor',['sensor','site']),('section6_region',['region'])]:
        keys = ['cohort','task','condition',*anatomy,'signal','band']
        people = scores.groupby([*keys,'subject','method'])[metrics].median().reset_index()
        grouped = people.groupby([*keys,'method'])
        summary = grouped[metrics].median().join(grouped.subject.nunique().rename('participants')).reset_index()
        summary = summary.pivot(index=keys,columns='method')
        summary.columns = ['_'.join(x) for x in summary.columns]
        summary.to_csv(OUT/(label+'.csv'))
        if label=='section6_sensor':
            people.to_csv(OUT/'person_signals.csv',index=False)
    ablation = pd.read_csv(OUT/'geometry_ablations.csv',dtype={'sensor':str})
    by = ['cohort','task','condition','sensor','band','method']
    stats = ablation.groupby(by+['subject']).waveform_share.median().groupby(level=by).agg(['median','count'])
    stats.to_csv(OUT/'geometry_ablation_summary.csv')


def paper_features():
    data = pd.read_csv(OUT/'all_features.csv',dtype={k:str for k in FEATURE_KEYS},keep_default_na=False)
    keys = ['cohort','task','condition',*FEATURE_KEYS]
    index = [*keys,'subject','clip_id']
    clips = data.pivot(index=index,columns='method',values='value').reindex(columns=['real','baseline','final'])
    people = clips.groupby(level=index[:-1]).mean()
    people.to_csv(OUT/'person_features.csv')
    rows = []
    for scope,table in [('original',clips),('pooled',clips.reset_index().assign(cohort='all').set_index(index))]:
        for key,block in table.groupby(level=keys,sort=True):
            complete = block.dropna().groupby(level='subject').mean()
            available = block.groupby(level='subject').mean().count()
            row = dict(zip(keys,key)) | dict(family=family(key[3]),participants=len(complete),common_clips=int(block.dropna().shape[0]),real_available=int(available.real),baseline_available=int(available.baseline),final_available=int(available.final))
            if len(complete)>=3:
                a = complete.real.to_numpy()
                other = (a.sum()-a)/(len(a)-1)
                row['other_person_mae']=np.mean(abs(a-other))
                for m in ['baseline','final']:
                    v = agreement(a,complete[m].to_numpy())
                    row.update({m+'_'+k:v[k] for k in ['icc','rho','mae']})
            rows.append(row)
    paired = pd.DataFrame(rows)
    paired.to_csv(OUT/'paired_feature_agreement.csv',index=False)
    use = paired[paired.participants.ge(3)].copy()
    use['lower_error'] = use.final_mae < use.baseline_mae-1e-8
    use['higher_error'] = use.final_mae > use.baseline_mae+1e-8
    use['equal_error'] = ~(use.lower_error|use.higher_error)
    use['beats_peer'] = use.final_mae < use.other_person_mae
    summary = use.groupby(['cohort','task','condition','family']).agg(feature_definitions=('feature','size'),lower_error=('lower_error','sum'),higher_error=('higher_error','sum'),equal_error=('equal_error','sum'),beats_other_person=('beats_peer','sum'),median_baseline_icc=('baseline_icc','median'),median_final_icc=('final_icc','median'),median_baseline_rho=('baseline_rho','median'),median_final_rho=('final_rho','median'))
    summary.to_csv(OUT/'features_by_type.csv')
    # These complete-coverage durations may be absent from all paired methods.
    full = pd.read_csv(RUN/'real_full_features.csv')
    coverage = []
    for task,feature in [('tug','tug_total_duration'),('sit_to_stand','five_rise_duration')]:
        for cohort in ['development','evaluation']:
            paired_rows = data.query("task==@task and feature==@feature and cohort==@cohort")
            sizes = paired_rows.groupby('method').subject.nunique().reindex(['real','baseline','final'],fill_value=0).to_dict()
            reference = full.query("task==@task and feature==@feature and cohort==@cohort")
            coverage.append(dict(task=task,cohort=cohort,feature=feature,full_record_people=reference.subject.nunique(),**sizes))
    pd.DataFrame(coverage).to_csv(OUT/'duration_coverage.csv',index=False)


def main():
    rigs = json.loads((OUT/'camera_rigs.json').read_text())
    positions = []
    for subject,rig in rigs.items():
        for camera,v in rig['cameras'].items():
            available = v['component_size']>1
            xyz = v['center_m'] if available else [np.nan]*3
            positions.append(dict(subject=subject,camera=camera,component_origin=v['anchor'],connected_cameras=v['component_size'],position_estimated=available,x_m=xyz[0],y_m=xyz[1],z_m=xyz[2]))
    pd.DataFrame(positions).to_csv(OUT/'camera_positions.csv',index=False)
    paper_signals()
    paper_features()
    coord = pd.read_csv(OUT/'scoreboard/coordination.csv')
    for key in ['angular_speed_correlation','chest_to_lumbar_rate']:
        coord[key+'_absolute_error'] = abs(coord[key]-coord['real_'+key])
    columns = ['angular_speed_correlation_absolute_error','chest_to_lumbar_rate_absolute_error']
    keys = ['cohort','task','condition','sensor','other','method']
    coord.groupby(keys+['subject'])[columns].median().groupby(level=keys)[columns].mean().to_csv(OUT/'coordination_error.csv')
    print('Paper tables written',flush=True)


if __name__=='__main__':
    main()
