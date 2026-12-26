"""T10. Missingness before the paper inclusion screen and task-phase agreement.
Worn algorithm phases are a reference, not manual annotations."""
import numpy as np,pandas as pd
from scipy.optimize import linear_sum_assignment
from pathlib import Path
import vimu,sync
from common import ROOT,save,plt,colors
from clinical import input_table,FULL,CAND,ENTRIES,category,K
import reconstruct_virtual_imus as m,followup
from muscle_features import five_rise_power
H=Path(__file__).resolve().parent
P=H/'private'
PHASES=['chair_rise','outward_walk','180_turn','return_walk','chair_turn_and_sit']
def phases(cid,method,phase):
    x=pd.read_pickle(P/method/f'{cid}.phases')
    if x.empty:return np.empty((0,2))
    a=x.loc[x.phase==phase,['video_start_s','video_end_s']].to_numpy(float)
    assert np.isfinite(a).all() and (a[:,0]<=a[:,1]).all()
    if method=='worn':
        fs=float(vimu.load(cid)['fs'])
        a-=sync.lag_samples(cid,fs)/fs
    return a
def phase_scores(t):
    rows=[]
    for r in t.itertuples():
        for label in PHASES:
            ref=phases(r.clip_id,'worn',label)
            for name in FULL:
                est=phases(r.clip_id,name,label)
                left=np.maximum(ref[:,0,None],est[:,0])
                right=np.minimum(ref[:,1,None],est[:,1])
                overlap=np.maximum(0,right-left)
                union=np.maximum(ref[:,1,None],est[:,1])-np.minimum(ref[:,0,None],est[:,0])
                score=overlap/np.maximum(union,1e-9)
                a,b=linear_sum_assignment(-score)
                good=score[a,b]>=.5
                a,b=a[good],b[good]
                mae=abs(ref[a]-est[b])
                rows.append([r.subject,r.clip_id,label,name,len(ref),len(est),len(a),
                    score[a,b].sum()/max(len(ref),len(est),1) if len(ref)+len(est) else np.nan,
                    *list(mae.mean(0) if len(a) else [np.nan]*2)])
    d=pd.DataFrame(rows,columns='subject clip_id phase method reference predicted matches iou start_mae end_mae'.split())
    d.to_csv(P/'boundaries.csv',index=False)
    people=d.groupby(['phase','method','subject']).agg(reference=('reference','sum'),predicted=('predicted','sum'),
        matches=('matches','sum'),iou=('iou','median'),start_mae=('start_mae','median'),end_mae=('end_mae','median'))
    people['precision']=people.matches/people.predicted
    people['recall']=people.matches/people.reference
    g=people.groupby(['phase','method'])
    out=g[['precision','recall','iou','start_mae','end_mae']].median()
    for k in ['reference','predicted','matches']:out[k]=g[k].apply(lambda x:(x>0).sum())
    out.to_csv(H/'phases.csv')
    return out
def power():
    rows=[]
    for r in followup.catalog().query("task=='sit_to_stand'").to_dict('records'):
        real,_,_=followup.unpack(r) # assigns the same trial_id used for extraction
        source=Path(r['real_aligned_imu'])
        subject_root=next(p for p in source.parents if p.name==r['subject'])
        config=m.participant_settings(r['subject'],subject_root.parent/'Demographic_files',r.get('trial_id',source.parent.name))
        # Check metadata requirements without treating dummy duration as a measurement.
        x,note=five_rise_power(1.,config)
        rows.append([r['subject'],note.split('.')[0] if x is None else ('mass unavailable' if x['power'] is None else 'metadata eligible')])
    g=pd.DataFrame(rows,columns=['subject','reason'])
    g.groupby('reason').subject.nunique().to_csv(H/'power_metadata.csv')
if __name__=='__main__':
    cat=vimu.catalog()
    table=[]
    paired=[]
    for name in ['worn',*FULL]:
        x=input_table(name).dropna(subset=['value'])
        x['group']=[category(*r) for r in x[K[:3]].itertuples(index=False,name=None)]
        if name=='worn':ref=x.copy()
        common=x.merge(ref,on=['clip_id','subject','group',*K],suffixes=('_v','_r'))
        for label,f in ENTRIES:
            z=common[common.group.eq(label)&common.feature.eq(f)]
            paired.append(z.subject.nunique())
            q=x[x.group.eq(label)&x.feature.eq(f)]
            table.append([label,f,name,q.subject.nunique(),q.clip_id.nunique()])
    raw=pd.DataFrame(table,columns='group feature method people clips'.split())
    raw['paired']=paired
    raw['available']=raw.paired>=30
    raw.to_csv(H/'availability.csv',index=False)
    d=pd.concat([pd.read_pickle(p) for p in (P/CAND).glob('*.checks')])
    d.groupby(['task','method','criterion','subject']).eligible.max().groupby(level=[0,1,2]).agg(['sum','size']).to_csv(H/'eligibility.csv')
    power()
    a=phase_scores(cat[cat.task=='tug']).xs(CAND,level=1).reindex(PHASES)
    print(a.to_string())
    g=raw[raw.method.isin(['worn','body',CAND])].pivot(index=['group','feature'],columns='method',values='people')
    print(g[g.min(1)<30].to_string())
    fig,ax=plt.subplots(1,2,figsize=(11,3.8),layout='constrained')
    labels=['Chair rise','Outward walk','Turn','Return walk','Turn and sit']
    y=np.arange(5)
    for i,k in enumerate(['reference','predicted','matches']):
        ax[0].barh(y+(i-1)*.25,a[k],height=.23,color=colors[i],label=['Worn','Stage A','IoU ≥ 0.5'][i])
    for i,k in enumerate(['start_mae','end_mae']):
        ax[1].barh(y+(i-.5)*.35,a[k],height=.33,color=colors[i],label=['Start','End'][i])
    for j,z in enumerate(ax):z.set_yticks(y,labels if not j else []);z.legend(fontsize=10)
    ax[0].set_xlabel('Participants with phase detected')
    ax[1].set_xlabel('Median absolute boundary error (s)')
    save(fig,H/'phases.png')
