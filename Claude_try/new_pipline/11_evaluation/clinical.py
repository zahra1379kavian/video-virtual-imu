"""T1b feature guard, T4, T5 and T11. Exact clip and feature intersections before medians."""
from pathlib import Path
import os,sys
import numpy as np,pandas as pd
from scipy.stats import rankdata
import vimu,features,feature_status as fs
from feature_status_same_clips import TASK
from common import ROOT,save,plt,colors
H=Path(__file__).resolve().parent
EX=ROOT/'10_extractor/private'
K=features.KEYS
assert K[:3]==['task','condition','feature']
ENTRIES=[(label,f) for label,kv in fs.MAIN.items() for f,_ in kv]
LOOKUP={(TASK[label][0],label[5:] if label.startswith('sway') else '',f):label for label,f in ENTRIES}
FULL=['body','cal','rout','round2','atten','uniform','stage','recorder_atten','recorder_uniform','recorder_stage']
CAND='recorder_stage'
def category(task,cond,feat):
    return LOOKUP.get((task,cond if task=='sway' else '',feat))
def clinical():
    d=pd.read_csv(fs.CLINICAL,low_memory=False)
    x=d[d.feature=='Clinical Frailty Scale score'].copy()
    x['value']=pd.to_numeric(x.value,errors='coerce')
    return x.groupby('subject').value.median().rename('cfs')
def input_table(method):
    if method in features.STORED: x=features.load_method(method)
    else: x=pd.read_csv(EX/f'{method}.csv.gz',keep_default_na=False,dtype={k:str for k in K})
    x=x[x.feature.isin({f for _,f in ENTRIES})].copy()
    x['value']=pd.to_numeric(x.value,errors='coerce').replace([np.inf,-np.inf],np.nan)
    return x[['clip_id','subject',*K,'value']].assign(method=method)
def pair(methods):
    fam=pd.read_csv(features.FAMILIES,keep_default_na=False,dtype={k:str for k in K})
    keys=fam.loc[fam.figure3_status.eq('included'),K].drop_duplicates()
    merged=pd.concat([input_table(n) for n in ['worn',*methods]],ignore_index=True).merge(keys,on=K,validate='many_to_one')
    assert not merged.duplicated(['clip_id','subject',*K,'method']).any()
    t=merged.pivot_table(index=['clip_id','subject',*K],columns='method',values='value',aggfunc='mean').dropna(subset=['worn',*methods])
    p=t.groupby(level=['subject',*K]).median()
    p['clips']=t.groupby(level=['subject',*K]).size()
    return p.reset_index().merge(clinical(),on='subject',how='left',validate='many_to_one')
def whole(person):
    w=pd.read_csv(Path(os.environ['VIRTUAL_IMU_PAPER_OUTPUT'])/'full_recording_worn_features.csv.gz',keep_default_na=False,dtype={k:str for k in K},low_memory=False)
    w['worn']=pd.to_numeric(w.worn_full,errors='coerce').replace([np.inf,-np.inf],np.nan)
    assert w.subject.nunique()==35
    return person.rename(columns={'worn':'worn_clip'}).merge(w[['subject',*K,'worn']],on=['subject',*K],validate='one_to_one').dropna(subset=['worn'])
def normalize(a):
    a=a-a.mean(axis=1,keepdims=True)
    return a/np.linalg.norm(a,axis=1,keepdims=True)
def metrics(x):
    # B x n x (worn, methods..., cfs)
    n=x.shape[1]
    x=x.astype(float)
    with np.errstate(divide='ignore',invalid='ignore'):
        z=normalize(rankdata(x,axis=1))
        rho=(z[:,:,0:1]*z[:,:,1:-1]).sum(1)
        cfs=(z[:,:,0:-1]*z[:,:,-1:]).sum(1)
        a=x[:,:,0:1]
        b=x[:,:,1:-1]
        mu=x.mean(1)
        # ICC(A,1) with k=2 via ANOVA
        msr=2*np.var((a+b)/2,axis=1,ddof=1)
        msc=n*(mu[:,0:1]-mu[:,1:-1])**2/2
        mse=.5*np.var(a-b,axis=1,ddof=1)
        icc=(msr-mse)/(msr+mse+2*(msc-mse)/n)
        ratio=np.abs(b).mean(1)/np.abs(a).mean(1)
        bias=(b-a).mean(1)
        return np.stack([rho,icc,ratio,bias,cfs[:,1:],np.broadcast_to(cfs[:,0:1],rho.shape)],axis=2)
def permutation(x):
    z=normalize(rankdata(x[None],axis=1))[0]
    if not np.isfinite(z).all(): return 1.
    rng=np.random.default_rng(82)
    ix=np.argsort(rng.random((19999,len(x))),axis=1)
    p=(np.count_nonzero(abs(z[ix,0]@z[:,1])>=abs(z[:,0]@z[:,1])-1e-12)+1)/20000
    return p
def holm(p):
    j=np.argsort(p)
    out=np.ones(len(p))
    out[j]=np.minimum(1,np.maximum.accumulate(np.asarray(p)[j]*np.arange(len(p),0,-1)))
    return out
def run(person,cohort,method,dest,primary=False,dev=False):
    members=sorted(vimu.catalog(cohort).subject.unique())
    assert len(members)=={'development':5,'evaluation':35,None:40}[cohort]
    assert set(vimu.catalog('evaluation').subject).isdisjoint(vimu.catalog('development').subject)
    fam=pd.read_csv(features.FAMILIES,keep_default_na=False,dtype={k:str for k in K})
    expect=fam.loc[fam.figure3_status.eq('included'),K].drop_duplicates().copy()
    expect['group']=[category(*r[:3]) for r in expect.itertuples(index=False,name=None)]
    expect=expect.dropna(subset=['group'])
    person=person[person.subject.isin(members)]
    assert person.cfs.notna().all()
    B=0 if dev else 2000
    rng=np.random.default_rng(94)
    ix=rng.integers(len(members),size=(B,len(members)))
    records=[]; arrays={}
    for key,t in person.groupby(K):
        task,cond,f=key[:3]
        label=category(task,cond,f)
        if not label or len(t)<(4 if dev else 10): continue
        assert t.subject.nunique()==len(t)
        a=t.set_index('subject').reindex(members)[['worn',*method,'cfs']].to_numpy(float)
        valid=np.isfinite(a).all(1)
        assert valid.sum()==len(t)
        x=a[valid]
        actual=metrics(x[None])[0]
        for j in range(len(method)):
            if np.isfinite(actual[j,0]):
                np.testing.assert_allclose(actual[j,1],features.icc(x[:,0],x[:,j+1]),atol=1.e-8)
        if not np.isfinite(actual[:,:2]).all(): continue
        boots=np.full((B+1,len(method),6),np.nan)
        boots[0]=actual
        # Resample the entire participant cohort jointly, retaining the original
        # missing-data mask for each key. Group draws by their valid sample size.
        good=valid[ix]
        count=good.sum(1)
        for n in np.unique(count):
            if n<3: continue
            ids=np.where(count==n)[0]
            sel=ix[ids][good[ids]].reshape(len(ids),n)
            boots[ids+1]=metrics(a[sel])
        p=permutation(x[:,[0,method.index(CAND)+1]]) if primary else np.nan
        arrays.setdefault((label,f),[]).append(boots)
        for j,m in enumerate(method):
            records.append(dict(zip(K,key))|dict(group=label,n=len(t),median_clips=t.clips.median(),method=m,
                rho=actual[j,0],icc=actual[j,1],ratio=actual[j,2],bias=actual[j,3],cfs=actual[j,4],worn_cfs=actual[j,5],p=p if m==CAND else np.nan))
    k=pd.DataFrame(records)
    assert len(k)
    missing=expect.merge(k[K].drop_duplicates(),on=K,how='left',indicator=True)
    missing[missing._merge.eq('left_only')].to_csv(dest.with_name(dest.stem+'_missing_keys.csv'),index=False)
    if primary:
        mask=k.method.eq(CAND)
        k.loc[mask,'holm']=holm(np.r_[k.loc[mask,'p'].to_numpy(),np.ones(len(expect)-mask.sum())])[:mask.sum()]
    k.to_csv(dest.with_name(dest.stem+'_keys.csv'),index=False)
    rows=[]; avg={}
    for label,f in ENTRIES:
        g=k[(k.group==label)&(k.feature==f)]
        need=len(expect[(expect.group==label)&(expect.feature==f)])
        if g.empty:
            rows.extend(dict(group=label,feature=f,method=m,n=0,keys=0,expected=need,strong=False) for m in method)
            continue
        # Equal key means. Exclude bootstrap draws in which any key is undefined.
        mean=avg[label,f]=np.mean(arrays[label,f],axis=0)
        for j,m in enumerate(method):
            t=mean[:,j]
            item=dict(group=label,feature=f,method=m,n=g.n.min(),n_max=g.n.max(),keys=len(g)//len(method),expected=need,strong=False)
            for z,name in enumerate(['rho','icc','ratio','bias','cfs','worn_cfs']):
                item[name]=t[0,z]
                if B:
                    v=t[1:,z]
                    if np.isfinite(v).mean()>.95: item[name+'_lo'],item[name+'_hi']=np.nanquantile(v,[.025,.975])
            if primary and m==CAND:
                item['p_max']=g.holm.max()
                item['strong']=item['keys']==need and item['n']>=20 and min(item['rho'],item['icc'])>=.75 and item.get('rho_lo',-1)>.5 and item.get('icc_lo',-1)>.5 and item['p_max']<=.05 and (g[g.method==CAND].rho>0).all()
            rows.append(item)
    out=pd.DataFrame(rows)
    if not primary:out['strong']=pd.NA
    out.to_csv(dest,index=False)
    print(dest.stem,out.groupby('method').rho.agg(['count',lambda x:(x>=.75).sum(),'mean']).round(3))
    return out,avg
def gates(table,avg):
    t=table.pivot(index=['group','feature'],columns='method',values='rho')
    t=t[table[table.method==CAND].set_index(['group','feature']).expected.reindex(t.index)>0]
    keytab=table[table.method==CAND].set_index(['group','feature'])
    ok=(keytab['keys']==keytab.expected)&(keytab.expected>0)
    complete=bool(ok[keytab.expected>0].all())
    stand_ok=bool(ok[keytab.index.get_level_values(0).str.startswith('sway')].all())
    chair_ok=bool(ok.loc['sit_to_stand','sit_to_stand_peak_vertical_velocity'])
    stand=[a for (g,_),a in avg.items() if g.startswith('sway')]
    j=FULL.index(CAND)
    mean=np.mean(stand,axis=0)
    assert ('sit_to_stand','sit_to_stand_peak_vertical_velocity') in ENTRIES
    chair=avg.get(('sit_to_stand','sit_to_stand_peak_vertical_velocity'),np.full_like(mean,np.nan))
    contrasts=[]
    for tag,a,k in [('standing',mean,0),('chair_velocity',chair,1)]:
        for i,name in enumerate(FULL):
            diff=a[:,j,k]-a[:,i,k]
            ci=np.nanquantile(diff[1:],[.025,.975]) if np.isfinite(diff).mean()>.95 else [np.nan]*2
            contrasts.append([tag,name,a[0,j,k],a[0,i,k],diff[0],*ci])
    con=pd.DataFrame(contrasts,columns='entry baseline candidate reference delta lo hi'.split())
    con.to_csv(H/'contrasts.csv',index=False)
    hi=t[t.body>=.75]
    turns=t.loc[[a=='turn_360' or a=='tug' and (b.startswith('turn_') or '180_turn' in b or 'chair_turn' in b) for a,b in t.index]]
    turns.assign(delta_mount=turns.cal-turns.body,delta_position=turns[CAND]-turns.cal).to_csv(H/'turning.csv')
    gyro=pd.read_csv(H/'gyro_guard.csv')
    assert len(gyro)==5 and gyro.clips.sum()==1040
    protection=(hi[CAND]-hi.body)
    angle=(turns[CAND]-turns.cal).abs()
    required={('turn_360',f) for f in ['turn_duration','turn_peak_angular_speed','turn_mean_angular_speed','turn_step_count']}
    required.update({('tug',f) for f in ['tug_180_turn_duration','turn_peak_angular_speed','turn_mean_angular_speed','turn_step_count']})
    # Turn-and-sit is excluded from the study's inclusion list. Report availability in T10.
    assert table[table.feature=='tug_chair_turn_and_sit_duration'].expected.eq(0).all()
    checks={'standing':stand_ok and len(stand)==20 and mean[0,j,0]>=mean[0,FULL.index('rout'),0]-.05 and con.iloc[0].lo>0,
            'chair_velocity':chair_ok and chair[0,j,1]>.43 and con.loc[(con.entry=='chair_velocity')&(con.baseline=='body'),'lo'].item()>0,
            'observed_preservation':(protection>=-.05).all(),'preservation':complete and (protection>=-.05).all(),'complete_keys':bool(complete),'gyro':bool((gyro.max_gyr==0).all() and (gyro.max_quat==0).all()),'turning':set(turns.index)==required and ok.loc[turns.index].all() and angle.notna().all() and (angle<=.02).all()}
    print(con[con.baseline.isin(['rout','cal','body'])].to_string(index=False),checks)
    print('Drops',protection[protection<-.05].to_dict(),'turning max',angle.max())
    pd.DataFrame([checks]).to_csv(H/'gates.csv',index=False)
    fig,ax=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for i,task in enumerate(['walking','tug','sit_to_stand','turn_360','sway']):
        sub=t[t.index.get_level_values('group').str.startswith(task)]
        for a,base in zip(ax,['body','rout']):
            a.scatter(sub[base],sub[CAND],color=colors[i],s=20,label=['Walk','TUG','Chair rise','Turn','Standing'][i],alpha=.8)
            a.set(xlabel='Body model ρ' if base=='body' else 'Report pipeline ρ',ylabel='Recorder Stage A ρ')
    for a in ax:
        a.plot([-.4,1],[-.4,1],ls=':',color='gray')
        a.set(xlim=(-.4,1.03),ylim=(-.4,1.03))
    ax[0].legend(ncol=2,fontsize=10)
    save(fig,H/'comparison.png')
def guard():
    methods=['gv','matched','htdref']
    t,_=run(pair(methods),'development',methods,ROOT/'01b_body/guard.csv',dev=True)
    w=t.pivot(index=['group','feature'],columns='method',values='rho')
    high=w[w.gv>=.75]
    x=pd.read_csv(ROOT/'01b_body/contrast.csv')
    matched=pd.read_csv(ROOT/'01b_body/private/jitter.csv')
    assert set(zip(x.signal,x.baseline))=={(sig,base) for sig in ['acc','gyr'] for base in ['gv','matched']} and len(x)==4
    checks=dict(waveform=bool(x.groupby('signal').lo.min().max()>0),matched=bool(matched.matched_ok.all() and len(matched)==40),
                preserved=bool(len(high)>0 and ((high.htdref-high.gv)>=-.05).all()),complete=bool((t.expected==t['keys']).all()))
    print('Matched',matched.matched_ok.value_counts(),'dropped',((high.htdref-high.gv)<-.05).sum(),'of',len(high),checks)
    pd.DataFrame([checks|dict(passed=checks['matched'] and checks['waveform'] and checks['preserved'])]).to_csv(ROOT/'01b_body/decision.csv',index=False)
if __name__=='__main__':
    if sys.argv[1]=='htd': guard()
    else:
        data=pair(FULL)
        t,avg=run(data,'evaluation',FULL,H/'same.csv',primary=True)
        gates(t,avg)
        run(data,None,FULL,H/'all40.csv')
        run(whole(data),'evaluation',FULL,H/'whole.csv')
