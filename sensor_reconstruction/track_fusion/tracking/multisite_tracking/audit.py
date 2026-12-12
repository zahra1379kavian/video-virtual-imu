"""Check comparison coverage, model controls, the protected Stage 7 release, and pilot evidence."""

from study_paths import TRACKING_CACHE

from hashlib import sha256
import json

import numpy as np
import pandas as pd

from shared.evaluation import CLIP_KEYS, FEATURE_KEYS, normalize_feature_ids, summarize_signals
from shared.inputs import HERE, RUN, catalog
from multisite_tracking.evaluate import ALL, KEYS, METHODS, atlas, stats, table
from multisite_tracking.experiment import OUT, SITES, STAGE7, TRACKERS, standing_data
from multisite_tracking.pilot import MODELS, PILOT


def contrasts():
    rows = []
    def compare(path,design,first,second,ids,fields,criteria=''):
        t = pd.read_csv(HERE/path,low_memory=False)
        if criteria:
            t = t.query(criteria)
        match = t[t.method.eq(first)].merge(t[t.method.eq(second)],on=ids,suffixes=('_a','_b'),validate='one_to_one')
        if match.empty:
            raise ValueError((path,first,second))
        for _,r in match.iterrows():
            for metric in fields:
                a,b=r[metric+'_a'],r[metric+'_b']
                rows.append({k:r[k] for k in ids}|dict(comparison=design,reference=first,alternative=second,metric=metric,value_reference=a,value_alternative=b,delta=b-a,source=path))
    p='stage_1/results/signal_summary.csv'
    for reference,alt,design in [('one_camera','candidate','single vs multiple cameras'),('equal_weights','candidate','equal vs learned agreement weights'),('nominal_height','candidate','nominal vs recorded height')]:
        compare(p,design,reference,alt,['task','condition','cohort','sensor','signal','band'],['size_ratio','waveform_share'])
    compare('stage_2/results/shared_tilt_summary.csv','common rod vs separate body parts','shared_tilt','independent_tilt',['condition','sensor'],['icc','mae'])
    cols=['task','condition','cohort','sensor','signal','band']
    for reference,alt,design in [('baseline','control','movement smoothing'),('control','lk_tracks','lateral and vertical tracks'),('lk_tracks','lk_forward','forward attenuation'),('view_ch5','lk_tracks','walking single vs multiple cameras'),('view_equal','lk_tracks','walking equal vs geometry weights'),('candidate','impact_ablation','without vs with impact templates')]:
        compare('stage_3/results/walking_signal_summary.csv',design,reference,alt,cols,['size_ratio','waveform_share'])
    compare('stage_4_5/results/final_gates.csv','chair task card','lk','lk_card',['task','cohort'],['five','count_mae','mid'],"task=='sit_to_stand'")
    compare('stage_4_5/results/final_gates.csv','TUG order','cotracker','cotracker_ordered',['task','cohort'],['slow','mid'],"task=='tug'")
    compare('stage_6_7/results/geometry_ablation_summary.csv','clip-local vs session geometry','local','rig',['task','condition','cohort','sensor','band'],['median'])
    pd.DataFrame(rows).to_csv(OUT/'ablation_contrasts.csv',index=False)


def pilot():
    signals=pd.read_csv(PILOT/'signals.csv',dtype={'sensor':str})
    summarize_signals(signals).to_csv(PILOT/'signal_summary.csv',index=False)
    features=pd.read_csv(PILOT/'features.csv',dtype={k:str for k in FEATURE_KEYS}).fillna({k:'' for k in FEATURE_KEYS})
    wide=features.pivot(index=KEYS+['subject','clip_id'],columns='method',values='value').reindex(columns=['real','baseline',*MODELS]).dropna()
    rows=[]
    for key,g in wide.groupby(level=KEYS):
        x=g.groupby(level='subject').mean()
        for m in ['baseline',*MODELS]:
            rows.append(dict(zip(KEYS,key))|dict(method=m)|stats(x.real.to_numpy(),x[m].to_numpy()))
    pd.DataFrame(rows).to_csv(PILOT/'feature_agreement.csv',index=False)
    assert signals.subject.nunique()==5 and set(signals.subject)==set(catalog().query("cohort=='development'").subject)
    assert all((PILOT/(name+'_receipt.json')).exists() for name in ['anthrotap','tapnextpp'])


def verify():
    clips=catalog()
    checks=table('export_checks')
    for m in METHODS[1:]:
        rows=checks[checks.method.eq(m)]
        assert len(rows)==len(clips) and set(rows.clip_id)==set(clips.clip_id)
    lock=json.loads((OUT/'settings.json').read_text())
    from pathlib import Path
    for path,digest in lock['sha256'].items():
        assert sha256(Path(path).read_bytes()).hexdigest()==digest,path
    dev=set(clips.query("cohort=='development'").subject)
    assert dev.isdisjoint(clips.query("cohort=='evaluation'").subject)
    for held,fold in lock['folds'].items():
        assert set(fold['training_subjects'])==dev-{held}
    exports=pd.read_csv(STAGE7/'stage7_exports.csv')
    for r in exports.itertuples():
        assert sha256(Path(r.final_path).read_bytes()).hexdigest()==r.sha256
    stage7=pd.read_csv(STAGE7/'scoreboard/features.csv',dtype={k:str for k in FEATURE_KEYS}).fillna({k:'' for k in FEATURE_KEYS})
    current=table('features').fillna({k:'' for k in FEATURE_KEYS})
    saved=normalize_feature_ids(stage7).replace({'method':{'candidate':'stage7'}})
    current=normalize_feature_ids(current)
    index=CLIP_KEYS+FEATURE_KEYS+['method']
    a=saved.set_index(index).value.sort_index()
    b=current[current.method.isin(['real','baseline','stage7'])].set_index(index).value.sort_index()
    pd.testing.assert_index_equal(a.index,b.index)
    np.testing.assert_allclose(a,b,rtol=1e-11,atol=1e-12)
    frames=pd.read_csv(RUN/'manifest.csv').query("status=='ready'")
    for v in frames.itertuples():
        if v.task=='sway':
            folder=OUT/'standing_tracks'
        elif v.task=='walk':
            folder=TRACKING_CACHE / 'stage_3/results/neural_tracks'
        else:
            folder=TRACKING_CACHE / 'stage_4_5/results/neural_tracks'
        with np.load(folder/(v.view_id+'.npz')) as optical, np.load(RUN/'tracks'/(v.view_id+'.npz')) as original:
            times=original['times']
            idx=optical['indices'] if v.task=='sway' else slice(None)
            np.testing.assert_array_equal(times[idx],optical['times'])
            for m in (TRACKERS if v.task=='sway' else ['cotracker','alltracker']):
                assert optical[m].shape==(len(times[idx]),15,2),(v.view_id,m)
            assert original['deltas'].shape[0]==len(times)
    standing=[]
    for row in clips.query("task=='sway'").to_dict('records'):
        observations,_=standing_data(row)
        for sid in SITES:
            fraction=observations[sid][1].mean() if sid in observations else 0.
            standing.append({k:row[k] for k in CLIP_KEYS}|dict(sensor=sid,native_fraction=fraction,track_used=sid in observations))
    standing=pd.DataFrame(standing)
    standing.to_csv(OUT/'standing_native_coverage.csv',index=False)
    cov=pd.read_csv(OUT/'standing_coverage.csv',dtype={'sensor':str})
    assert cov.clip_id.nunique()==76 and cov.sensor.nunique()==13
    assert len(cov)==13*len(frames[frames.task.eq('sway')])
    a=pd.read_csv(OUT/'feature_agreement.csv',dtype={k:str for k in KEYS},keep_default_na=False).query("cohort=='all' and support=='common' and atlas_eligible")
    assert a.groupby(KEYS).n.nunique().eq(1).all()
    a['icc']=pd.to_numeric(a.icc,errors='coerce')
    pivot=a.pivot(index=KEYS,columns='method',values='icc').reindex(columns=METHODS).dropna()
    figure_total=a[KEYS].drop_duplicates().shape[0]
    names=pd.read_csv(OUT/'coordination_summary.csv',dtype={'sensor':str,'other':str})
    pairs=names[names.angular_speed_correlation.notna()][['sensor','other']].drop_duplicates()
    assert len(pairs)==105
    eligible=frames.groupby('task').size().to_dict()
    audit=dict(people=clips.subject.nunique(),clips=len(clips),development=len(dev),evaluation=clips.query("cohort=='evaluation'").subject.nunique(),tracker_hdf5s=len(clips)*len(TRACKERS),sensors=int(checks.sensors.min()),camera_views=eligible,standing_observed_clip_sites=int(standing.track_used.sum()),standing_attempted_clip_sites=len(standing),matched_stage7_values=int((saved.method=='stage7').sum()),max_protected_value_difference=float(abs(b.to_numpy()-saved.set_index(index).value.sort_index().to_numpy()).max()),coordination_pairs=len(pairs),atlas_catalogue=figure_total,atlas_plotted=len(pivot),common_participants_verified=True)
    (OUT/'verification.json').write_text(json.dumps(audit,indent=2)+'\n')
    print(audit,flush=True)


if __name__=='__main__':
    contrasts()
    pilot()
    verify()
