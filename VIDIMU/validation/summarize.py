"""Pair all methods before aggregation. Bootstrap participants, keeping their tasks and sites together."""
import numpy as np
import pandas as pd
import clinical
from evaluate import METHODS,MODEL,SOURCES,REGIONS,GROUPS,PRIVATE,ids

def interval(v):
    mask=np.isfinite(v)
    a,b=(np.percentile(v[mask],[2.5,97.5]) if mask.mean()>.95 else (np.nan,np.nan))
    return dict(low=a,high=b,valid_draws=int(mask.sum()))

def estimates(z,fields):
    # First row is the original cohort. Every subsequent row is one paired resample.
    for j,metric in enumerate(fields):
        for method,v in zip([*METHODS,'delta'],[z[:,0,j],z[:,1,j],z[:,1,j]-z[:,0,j]]):
            yield dict(metric=metric,method=method,estimate=v[0],**interval(v[1:]))

def feature_stats(d):
    keys=['group','task','feature','site']
    table=d.pivot(index=keys+['subject'],columns='source',values='value')[SOURCES]
    table=table.replace([np.inf,-np.inf],np.nan)
    people=sorted(d.subject.unique())
    n=len(people)
    index=np.random.default_rng(94).integers(n,size=(2000,n))
    audit,accepted,entry_rows=[],{},[]
    for key,part in table.groupby(level=keys):
        matched=part.reset_index().set_index('subject')[SOURCES].reindex(people)
        ok=matched.notna().all(1).to_numpy()
        rec=dict(zip(keys,key))|dict(n=int(ok.sum()),**{k+'_n':int(matched[k].count()) for k in SOURCES})
        rec['included']=False
        audit.append(rec)
        if ok.sum()<10:continue
        # clinical.metrics expects the clinical score in the last column. No such data in VIDIMU.
        X=np.column_stack([matched,np.full(n,np.nan)])
        point=clinical.metrics(X[None,ok,:])[:,:,:2]
        if not np.isfinite(point).all():continue
        rec['included']=True
        for j,m in enumerate(METHODS):
            rec[m+'_rho'],rec[m+'_icc']=point[0,j]
            rec[m+'_mae']=float(np.abs(matched[m]-matched.worn).mean())
        draw=np.full((len(index)+1,2,2),np.nan)
        draw[0]=point[0]
        mask=ok[index]
        for length in np.unique(mask.sum(1)):
            if length<2:continue
            rows=np.nonzero(mask.sum(1)==length)[0]
            take=index[rows][mask[rows]].reshape(len(rows),length)
            draw[1+rows]=clinical.metrics(X[take])[:,:,:2]
        accepted.setdefault(key[:3],[]).append(draw)
    # Equally weighted sides within an entry and equally weighted activity-feature entries.
    entries={key:np.mean(val,axis=0) for key,val in accepted.items()}
    audit=pd.DataFrame(audit)
    for k,z in entries.items():
        sites=audit[(audit.group==k[0])&(audit.task==k[1])&(audit.feature==k[2])&audit.included]
        for row in estimates(z,['rho','icc']):
            entry_rows.append(dict(zip(keys,k))|dict(keys=len(sites),n_min=sites.n.min(),n_max=sites.n.max())|row)
    summaries=[]
    families={'All entries':GROUPS,'Lower body':GROUPS[:2],
              **{g:[g] for g in [*GROUPS,'Mid-swing']}}
    for group,groups in families.items():
        subset=[val for k,val in entries.items() if k[0] in groups]
        if not subset:continue
        for row in estimates(np.mean(subset,axis=0),['rho','icc']):
            summaries.append(dict(group=group,entries=len(subset))|row)
    return audit,pd.DataFrame(entry_rows),pd.DataFrame(summaries)

def wave_stats(w,o,meta):
    fields=['r','rmse','ratio','speed_r']
    angles=['turn_mae','tilt_mae','turn_r','tilt_r']
    stable=meta.loc[meta.duration_gap_s.abs()<=.5,'clip']
    result=[]
    def estimate(df,values,scope,label,band,period='all'):
        pair=df.pivot(index=['subject','task','clip','site'],columns='method',values=values)
        pair=pair.replace([np.inf,-np.inf],np.nan).dropna()
        if pair.empty:return
        person=pair.groupby(level=['subject','task']).median().groupby(level='subject').mean()
        x=np.stack([person.xs(m,level='method',axis=1)[values].to_numpy() for m in METHODS],axis=1)
        idx=np.random.default_rng(5).integers(len(x),size=(5000,len(x)))
        z=np.concatenate([x.mean(axis=0,keepdims=True),x[idx].mean(axis=1)])
        for row in estimates(z,values):
            result.append(row|dict(scope=scope,label=label,band=band,period=period,n=len(x),
                                    trials=pair.index.get_level_values('clip').nunique(),pairs=len(pair)))
    for band,df in w[w.period=='all'].groupby('band'):
        for region,g in df.groupby('region'):
            estimate(g,fields,'region',region,band)
        estimate(df,fields,'overall','All',band)
        estimate(df[df.region.isin(REGIONS[:3])],fields+['r_anatomical'],'lower','A01–A04',band)
        estimate(df[df.region.isin(REGIONS[3:])],fields,'upper','A05–A13',band)
        for task,g in df.groupby('task'):
            estimate(g,fields,'task',task,band)
            estimate(g[g.region.isin(['Lumbar','Upper trunk'])],fields,'trunk',task,band)
    for period,g in w[w.band=='full'].groupby('period'):
        for keep in [False,True]:
            if keep:g=g[g['clip'].isin(stable)]
            estimate(g,fields,'sensitivity','Gap ≤ 0.5 s' if keep else 'All','full',period)
    # Omit the entire trial if any of the five worn orientations jumps >30° in one sample.
    spikes=o.loc[o.max_step>30,'clip']
    clean=w[(w.period=='all')&(w.band=='full')&(~w['clip'].isin(spikes))]
    estimate(clean,fields,'sensitivity','No jump > 30°','full')
    for region,g in o.groupby('region'):
        estimate(g,angles,'region',region,'orientation')
    estimate(o,angles,'overall','All','orientation')
    return pd.DataFrame(result)

def main():
    def read(name):
        return pd.read_pickle(PRIVATE/(name+'.pkl'))
    w,o,d,t=map(read,['waveforms','orientation','measurements','trials'])
    assert sorted(t['clip'])==ids() and t.subject.nunique()==16
    assert len(o)==208*5*2 and len(w[w.period=='all'])==len(o)*4
    assert not o.duplicated(['clip','method','site']).any()
    assert o.groupby(['clip','method']).size().eq(5).all()
    assert t.frames.sum()==179076 and t.paired_s.min()>=2.5
    assert read('virtual_only').groupby('method_id')['clip'].nunique().eq(64).all()
    audit,feat,summary=feature_stats(d)
    stats=wave_stats(w,o,t)
    for key,value in dict(eligibility=audit,by_feature=feat,feature_summary=summary,signal_summary=stats).items():
        value.to_pickle(PRIVATE/(key+'.pkl'))
    print(summary.query('metric=="rho"').round(4).to_string(index=False))
    print(stats.query('scope=="sensitivity" and metric=="r"').round(4).to_string(index=False))

if __name__=='__main__':main()
