"""Compare every earlier gate against the admitted simple swaps and freeze the final route."""

from study_paths import TRACKING_CACHE

from hashlib import sha256
import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd

from shared.evaluation import FEATURE_KEYS, agreement
from shared.inputs import HERE, catalog
from tracker_benchmark.standing import SITES
from camera_geometry.experiment import OUT, S2, SURNAME, path_for

METHODS = ['simple','joined']


def values(folder, table, name):
    data = pd.read_csv(folder/(table+'.csv'),dtype={'sensor':str,'other':str,'sensors':str})
    return data[data.method.eq('candidate')].assign(method=name)


def load_data():
    sources = [(OUT/(m+'_scores'),m) for m in METHODS]
    data = {table:pd.concat([values(p,table,m) for p,m in sources],ignore_index=True) for table in ['signal_clips','features','coordination']}
    real = pd.read_csv(OUT/'simple_scores/features.csv',dtype={'sensors':str})
    data['features'] = pd.concat([data['features'],real[real.method.eq('real')]])
    return data


def gates(data, cohort):
    signals,features,coord = [data[k] for k in ['signal_clips','features','coordination']]
    if cohort=='all_standing':
        signals,features,coord = [x[x.task.eq('sway')] for x in [signals,features,coord]]
    else:
        signals,features,coord = [x[x.cohort.eq(cohort)] for x in [signals,features,coord]]
    results = []
    def record(stage,task,condition,site,name,v,sign,n,wave=False):
        a,b = v
        margin = (b-a)*sign
        results.append(dict(cohort=cohort,stage=stage,task=task,condition=condition,sensor=site,endpoint=name,n=n,simple=a,joined=b,margin=margin,noninferior=bool(margin>=-1e-7),estimable=bool(np.isfinite(margin)),waveform=wave))
    def waveform(task,condition,site,freq,stage):
        sub = signals.query("task==@task and condition==@condition and sensor==@site and signal=='Accelerometer' and band==@freq")
        people = sub.groupby(['subject','method']).waveform_share.median().unstack().dropna()
        record(stage,task,condition,site,freq+'_waveform_share',people[METHODS].median(),1,len(people),True)
    def feature(task,condition,name):
        sub = features.query("task==@task and condition==@condition and feature==@name")
        return sub.pivot_table(index=['subject','clip_id'],columns='method',values='value').reindex(columns=['real',*METHODS])
    coverage = pd.read_csv(S2/'reconstruction_coverage.csv',dtype={'sensor':str}).query('reconstructed')
    for eye in ['eyes_open','eyes_closed']:
        for feature_name in ['sway_acceleration_rms_horizontal']+(['sway_power_AP'] if eye=='eyes_closed' else []):
            people = feature('sway',eye,feature_name).dropna().groupby(level='subject').mean()
            scores = [agreement(people.real,people[m])['icc'] for m in METHODS]
            record(1,'sway',eye,'6360',feature_name+'_icc',scores,1,len(people))
        waveform('sway',eye,'6360','sway_wave',1)
        for sid in SITES:
            sub = signals.query("condition==@eye and sensor==@sid and signal=='Accelerometer' and band=='slow'").merge(coverage[['clip_id','sensor']],on=['clip_id','sensor'])
            group = sub.pivot(index='subject',columns='method',values='virtual_rms')
            group['real'] = sub.groupby('subject').real_rms.first()
            group = group.dropna()
            for measure,sign in [('icc',1),('mae',-1)]:
                val = [agreement(group.real,group[m])[measure] for m in METHODS]
                record(2,'sway',eye,sid,'slow_rms_'+measure,val,sign,len(group))
            waveform('sway',eye,sid,'slow',2)
        sub = coord.query("condition==@eye and sensor=='7490' and other=='6360'").dropna(subset=['real_chest_to_lumbar_rate','chest_to_lumbar_rate'])
        error = (sub.chest_to_lumbar_rate-sub.real_chest_to_lumbar_rate).abs().groupby(sub.method).mean()
        record(2,'sway',eye,'7490','chest_to_lumbar_rate_mae',error[METHODS],-1,sub.subject.nunique())
    if cohort=='all_standing':
        return results
    for sid in ['6360','7490','7507']:
        sub = signals.query("task=='walk' and sensor==@sid and signal=='Accelerometer' and band=='size'")
        people = sub.groupby(['subject','method']).size_ratio.median().unstack().dropna()
        err = abs(np.log(people[METHODS].median()))
        record(3,'walk','6min',sid,'abs_log_size_ratio',err,-1,len(people))
    waveform('walk','6min','6360','mid',3)
    for task,cond,name,stage in [('walk','6min','cadence',3),('sit_to_stand','5x','five_rise_duration',4),('turn_360','1x','turn_duration',5),('turn_360','1x','turn_peak_angular_speed',5)]:
        sub = feature(task,cond,name)
        keep = sub[METHODS].dropna()
        drift = (keep['simple']-keep['joined']).abs().groupby(level='subject').median().median()
        record(stage,task,cond,'',name+'_median_abs_drift',[0.,drift],-1,len(keep))
        record(stage,task,cond,'',name+'_values_retained',[sub.simple.count(),len(keep)],1,len(sub))
    # Stage 6 carries the exact frozen walking leg channels and contact detector.
    events = pd.read_csv(TRACKING_CACHE / 'stage_3/results/walking_event_summary.csv').query("method=='baseline' and cohort==@cohort").iloc[0]
    for metric,sign in [('median_ms',-1),('recall',1)]:
        record(3,'walk','6min','feet','contact_'+metric,[events[metric]]*2,sign,int(events.real))
    sub = feature('sit_to_stand','5x','complete_rise_count')
    record(4,'sit_to_stand','5x','','protocol_five',sub[METHODS].eq(5).sum(),1,len(sub))
    record(4,'sit_to_stand','5x','','paired_count_agreement',sub[METHODS].eq(sub.real,axis=0).sum(),1,len(sub))
    for task,cond,freq,stage in [('sit_to_stand','5x','mid',4),('turn_360','1x','slow',5),('turn_360','1x','mid',5),('tug','3m_walkway','slow',5)]:
        waveform(task,cond,'6360',freq,stage)
    return results


def main():
    data = load_data()
    table = pd.DataFrame([row for cohort in ['development','evaluation','all_standing'] for row in gates(data,cohort)])
    # Per-site standing waveform rows are supplementary improvement outcomes.
    # The Stage 2 noninferiority endpoints are RMS ICC, RMS MAE and trunk coordination.
    table['required'] = ~(table.stage.eq(2)&table.waveform)
    table.to_csv(OUT/'stage6_gates.csv',index=False)
    outcomes = {}
    for cohort,group in table.groupby('cohort'):
        tested = group[group.required & group.estimable]
        worse = tested[~tested.noninferior]
        positive = group[group.waveform & group.margin.gt(1e-6)]
        outcomes[cohort] = dict(noninferior=len(worse)==0,required_tested=len(tested),deteriorations=len(worse),positive_waveforms=len(positive),passed=len(worse)==0 and len(positive)>0)
    accepted = all(outcomes[c]['passed'] for c in ['development','evaluation']) and outcomes['all_standing']['noninferior']
    route = 'joined' if accepted else 'simple'
    protocol = json.loads((OUT/'stage6_lock.json').read_text())
    for name,digest in protocol['hashes'].items():
        assert sha256(Path(name).read_bytes()).hexdigest()==digest,name
    dest = OUT/'stage7_lock.json'
    decision = dict(accepted_route=route,comparisons=outcomes,stage6_lock_sha256=sha256((OUT/'stage6_lock.json').read_bytes()).hexdigest(),gate_sha256=sha256((OUT/'stage6_gates.csv').read_bytes()).hexdigest(),sources={'sway':'archived lumbar, Stage 2 sites passing by condition, static feet, frozen remaining sites','sit_to_stand':'previous side-track waveform, static feet','walk':'frozen Stage 3 fallback','turn_360':'frozen Stage 5 fallback','tug':'frozen Stage 5 fallback'})
    dest.write_text(json.dumps(decision,indent=2)+'\n')
    print(json.dumps(decision,indent=2),flush=True)


def publish():
    decision = json.loads((OUT/'stage7_lock.json').read_text())
    exports = []
    for row in catalog().to_dict('records'):
        src = path_for(row,decision['accepted_route']+'_imu')
        dest = path_for(row,'virtual_imu')
        dest.parent.mkdir(parents=True,exist_ok=True)
        temp = dest.with_suffix('.tmp.h5')
        shutil.copyfile(src,temp)
        temp.replace(dest)
        exports.append(dict(clip_id=row['clip_id'],subject=row['subject'],cohort=row['cohort'],task=row['task'],condition=row['condition'],route=decision['accepted_route'],final_path=str(dest),sha256=sha256(dest.read_bytes()).hexdigest()))
    pd.DataFrame(exports).to_csv(OUT/'stage7_exports.csv',index=False)


if __name__=='__main__':
    main()
    publish()
