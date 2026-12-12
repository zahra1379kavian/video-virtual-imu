"""Section 9 signal, participant, feature, variability, coordination and classifier endpoints."""

from hashlib import sha256
import json
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

from downstream import activity, falls
from shared.evaluation import CLIP_KEYS, FEATURE_KEYS, normalize_feature_ids
from shared.inputs import HERE, RUN, catalog
from shared.person_metrics import feature_matrix, matching, within_person
from multisite_tracking.experiment import OUT, STAGE7, TRACKERS
from multisite_tracking.score import METHODS

sys.path.insert(0,str(HERE.parents[1]/'Evaluation/supplement_results'))
import common_supp as atlas
from s4_atlas import feature_type

KEYS = ['task','condition',*FEATURE_KEYS]
ALL = ['real',*METHODS]


def table(name):
    types={'sensor':str,'other':str,'sensors':int if name=='export_checks' else str,'sway_feature_id':str}
    frames=[]
    for task in ['moving','sway']:
        frame=pd.read_csv(OUT/task/(name+'.csv'),dtype=types,low_memory=False)
        if name=='features' and 'side' not in frame:
            frame['side']=''
        frames.append(frame)
    return pd.concat(frames,ignore_index=True)


def eligible(name):
    return atlas.is_feature(name) and 'observed_continuous_standing_duration' not in name


def stats(a,b,seed=None):
    n = len(a)
    out = dict(n=n,icc=np.nan,rho=np.nan,mae=np.mean(np.abs(a-b)) if n else np.nan,other_person_mae=np.nan,lower=np.nan,upper=np.nan)
    if n<3:
        return out
    out['other_person_mae']=np.mean(abs(a-(a.sum()-a)/(n-1)))
    if min(np.ptp(a),np.ptp(b))<=0:
        return out
    out['icc']=atlas.icc_a1(a,b)
    out['rho']=np.corrcoef(rankdata(a),rankdata(b))[0,1]
    if seed is not None and np.isfinite(out['icc']):
        out['lower'],out['upper']=atlas.icc_ci(a,b,seed=seed)
    return out


def feature_results():
    raw = normalize_feature_ids(table('features').fillna({k:'' for k in FEATURE_KEYS}))
    index = KEYS+['cohort','subject','clip_id']
    wide = raw.pivot(index=index,columns='method',values='value').reindex(columns=ALL)
    complete = wide.dropna()
    common = complete.reset_index().melt(id_vars=index,var_name='method',value_name='value')
    common.groupby(KEYS+['subject','cohort','method']).value.mean().to_csv(OUT/'person_features.csv')
    rows = []
    for selection in ['development','evaluation','all']:
        x = wide if selection=='all' else wide.xs(selection,level='cohort')
        for k,g in x.groupby(level=KEYS,sort=True):
            meta = dict(zip(KEYS,k))
            family = feature_type(meta['task'],meta['feature'],meta['measure'],meta['unit'])
            meta.update(cohort=selection,feature_type=family,atlas_eligible=eligible(meta['feature']))
            together = g.dropna().groupby(level='subject').mean()
            # All arms use the same bootstrap participant indices for a given feature.
            seed = int.from_bytes(sha256(str(k).encode()).digest()[:4],'little') if selection=='all' and meta['atlas_eligible'] else None
            for m in METHODS:
                for support in ['common','available']:
                    matched = together if support=='common' else g[['real',m]].dropna().groupby(level='subject').mean()
                    a,b = matched[['real',m]].to_numpy().T
                    scores = stats(a,b,seed if support=='common' else None)
                    rows.append(meta|dict(method=m,support=support)|scores)
    result = pd.DataFrame(rows)
    result.to_csv(OUT/'feature_agreement.csv',index=False)
    summary = result.query("support=='common' and atlas_eligible and n>=3").copy()
    summary['good_icc'] = summary.icc.ge(.75)
    summary['better_than_peer'] = summary.mae.lt(summary.other_person_mae)
    keys = ['cohort','task','condition','feature_type','method']
    summary.groupby(keys).agg(definitions=('feature','size'),estimable_iccs=('icc','count'),icc_at_least_075=('good_icc','sum'),median_icc=('icc','median'),median_rho=('rho','median'),below_other_person_mae=('better_than_peer','sum')).to_csv(OUT/'features_by_type.csv')
    return raw,common


def signals():
    raw = table('signals')
    peer = table('other_person_signals')
    keys = CLIP_KEYS+['sensor','signal','band','method']
    both = raw.merge(peer[keys+['waveform_share']].rename(columns={'waveform_share':'other_person_share'}),on=keys,how='left',validate='one_to_one')
    keys = ['cohort','task','condition','sensor','signal','band','method']
    metrics = ['size_ratio','waveform_share','other_person_share','aligned_correlation']
    person = both.groupby(keys+['subject'])[metrics].median().reset_index()
    person.to_csv(OUT/'person_signals.csv',index=False)
    full = person.copy()
    full.cohort='all'
    group = pd.concat([person,full]).groupby(keys)
    group[metrics].median().join(group.subject.nunique().rename('participants')).to_csv(OUT/'signal_summary.csv')


def person_numbers(common):
    mx = feature_matrix(common,by_clip=True)
    people = matching(mx,METHODS)
    people.to_csv(OUT/'person_matching.csv',index=False)
    people.groupby(['task','condition','method']).agg(accuracy=('correct','mean'),chance=('chance','mean'),clips=('clip_id','size'),people=('subject','nunique')).to_csv(OUT/'person_matching_summary.csv')
    paired = feature_matrix(common)
    within_person(paired,METHODS).to_csv(OUT/'within_person_eye_change.csv',index=False)
    return paired


def variability(common):
    truth = pd.read_csv(RUN/'real_full_features.csv',dtype={'sensors':str,'sway_feature_id':str},low_memory=False).fillna({k:'' for k in FEATURE_KEYS})
    # Stage 0 already mapped each full trial to every corresponding short clip.
    full = normalize_feature_ids(truth)
    assert not full.duplicated(KEYS+['subject','clip_id']).any()
    vals = pd.concat([common,full],ignore_index=True)
    use = (vals.task.eq('walk') & vals.feature.isin(['stride_time_sd','stride_time_cv'])) | (vals.task.eq('sway') & vals.feature.str.contains(r'rms|variability|_sd$',case=False))
    selected = vals[use]
    idcols = KEYS+['cohort','subject','clip_id']
    wide = selected.pivot_table(index=idcols,columns='method',values='value').reindex(columns=[*ALL,'full_record']).dropna()
    rows = []
    for selection in ['development','evaluation','all']:
        subset = wide if selection=='all' else wide.xs(selection,level='cohort')
        for key,g in subset.groupby(level=KEYS):
            x = g.groupby(level='subject').mean()
            for m in [*METHODS,'full_record']:
                rows.append(dict(zip(KEYS,key))|dict(cohort=selection,method=m)|stats(x.real.to_numpy(),x[m].to_numpy()))
    pd.DataFrame(rows).to_csv(OUT/'variability_ceiling.csv',index=False)


def coordination():
    x = table('coordination')
    keys = CLIP_KEYS+['sensor','other']
    cols = ['angular_speed_correlation','chest_to_lumbar_rate','arm_leg_lag_s','arm_leg_peak_correlation']
    x = x.groupby(keys+['method'],as_index=False)[cols].first()
    truth = x[x.method.eq('real')].set_index(keys)[cols].add_prefix('real_')
    x=x.join(truth,on=keys)
    for k in cols:
        x[k+'_abs_error'] = abs(x[k]-x['real_'+k])
    x.to_csv(OUT/'coordination_clips.csv',index=False)
    common=x.groupby(keys,sort=False)[cols].transform('count').eq(len(ALL))
    for k in cols:
        x[k]=x[k].where(common[k])
        x[k+'_abs_error']=x[k+'_abs_error'].where(common[k])
    keys=['cohort','task','condition','sensor','other','method']
    metrics=cols+[k+'_abs_error' for k in cols]
    people=x.groupby(keys+['subject'])[metrics].median().reset_index()
    full=people.copy()
    full.cohort='all'
    g=pd.concat([people,full]).groupby(keys)
    counts=g[cols].count().add_suffix('_participants')
    g[metrics].median().join(counts).to_csv(OUT/'coordination_summary.csv')


def classifiers(matrix):
    windows = table('activity_inputs')
    predicted = activity(windows)
    predicted.to_csv(OUT/'activity_predictions.csv',index=False)
    recalls = predicted.groupby(['method','task','subject']).correct.mean().groupby(['method','task']).mean()
    recalls.to_csv(OUT/'activity_recall.csv',header=['person_balanced_recall'])
    recalls.groupby('method').mean().to_csv(OUT/'activity_accuracy.csv',header=['person_balanced_accuracy'])
    predictions = []
    for m in METHODS[1:]:
        part = matrix.loc[matrix.index.get_level_values('method').isin(['real','baseline',m])].rename(index={m:'final'},level='method')
        f = falls(part)
        keep = f.method.eq('final') if predictions else np.ones(len(f),bool)
        predictions.append(f[keep].assign(method=f.loc[keep,'method'].replace({'final':m})))
    f = pd.concat(predictions,ignore_index=True)
    f.to_csv(OUT/'fall_predictions.csv',index=False)
    rows = []
    rng = np.random.default_rng(92026)
    for eye,g in f.groupby('condition'):
        t = g.pivot(index=['subject','faller'],columns='method',values='probability').dropna()
        positives,negatives = [t[t.index.get_level_values('faller')==label] for label in [True,False]]
        pos,neg = rng.integers(len(positives),size=(4000,len(positives))),rng.integers(len(negatives),size=(4000,len(negatives)))
        for m in ALL:
            delta = positives[m].to_numpy()[:,None]-negatives[m].to_numpy()
            hits = (delta>0)+.5*(delta==0)
            values = hits[pos[:,:,None],neg[:,None,:]].mean((1,2))
            lo,hi = np.percentile(values,[2.5,97.5])
            rows.append(dict(condition=eye,method=m,participants=len(t),fallers=len(positives),auc=hits.mean(),lower=lo,upper=hi))
    pd.DataFrame(rows).to_csv(OUT/'fall_auc.csv',index=False)


def ablations():
    files = {'stage1_camera_height_tracker':'stage_1/results/signal_summary.csv','stage2_independent_vs_shared':'stage_2/results/shared_tilt_summary.csv','stage2_short_window_trackers':'stage_2/results/tracker_pilot_summary.csv','stage3_walking_swaps':'stage_3/results/walking_signal_summary.csv','stage3_contacts':'stage_3/results/walking_event_summary.csv','stage3_impacts':'stage_3/results/paired_features.csv','stage4_5_task_swaps':'stage_4_5/results/final_gates.csv','stage6_join_geometry':'stage_6_7/results/geometry_ablation_summary.csv','stage6_noise':'stage_6_7/results/development_noise_scores.csv'}
    rows = []
    for experiment,path in files.items():
        t = pd.read_csv(HERE/path,low_memory=False)
        field = next((k for k in ['method','tracker'] if k in t),None)
        for label,g in (t.groupby(field) if field else [('independent_and_shared',t)]):
            rows.append(dict(experiment=experiment,setting=label,result_rows=len(g),source=path))
    pd.DataFrame(rows).to_csv(OUT/'ablation_index.csv',index=False)


def main():
    signals()
    print('signals',flush=True)
    _,common = feature_results()
    print('features',flush=True)
    matrix = person_numbers(common)
    variability(common)
    coordination()
    classifiers(matrix)
    ablations()
    checks = table('export_checks')
    assert checks.groupby('method').clip_id.nunique().eq(len(catalog())).all()
    assert checks.sensors.eq(15).all()
    checks.to_csv(OUT/'export_verification.csv',index=False)
    print('Section 9 endpoints complete',flush=True)


if __name__=='__main__':
    main()
