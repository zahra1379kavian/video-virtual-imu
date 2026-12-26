"""T7. Compare all methods on the same multi-camera support. No per-method time shifts."""
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import pandas as pd,numpy as np
from scipy.spatial.transform import Rotation
from scipy.stats import rankdata
import vimu,sync
from common import ROOT,save,plt,colors
from clinical import input_table,K,CAND
H=Path(__file__).resolve().parent
S=ROOT/'05_simulation'
P=H/'private'
METHODS=['body','cal','rout','round2','atten','single','multi']
SCREENS=['loose','strict']
def headings():
    df=pd.read_pickle(vimu.PRIVATE/'checks/e_depth_heading.pkl')['stats']
    assert not df.duplicated(['clip_id','site']).any()
    cat=vimu.catalog().query("task=='walk'")
    ids=['clip_id','subject','camera']
    z=df.merge(cat[ids+['paired_start_s','paired_end_s']],on=ids,validate='many_to_one').sort_values('paired_start_s')
    assert len(z)==len(df)
    assert (z.groupby(['subject','camera','site']).paired_end_s.shift(1)-z.paired_start_s).max()<=0
    result={}
    for _,g in df.groupby(['subject','site','camera']):
        if len(g)<3:continue
        for r in g.itertuples():
            z=g.z_view.sum()-r.z_view
            if abs(z)>1.e-12:result[r.clip_id,r.site]=np.angle(z)
    return result
def rotate(a,q):
    return Rotation.from_quat(q[:,[1,2,3,0]]).apply(a)
def init_heading(data):
    global HEAD
    HEAD=data
def one(job):
    cid,mode,task,subject=job
    c=vimu.load(cid)
    fs=float(c['fs'])
    lag=sync.lag_samples(cid,fs)
    methods={name:(c[name+'_acc'],c[name+'_quat']) for name in ['body','rout']}
    paths={'round2':vimu.PRIVATE/'pred/a40v2_oe','cal':S/'recorder/private/cal','atten':S/'recorder/private/atten',
           'single':S/'recorder/private/stage','multi':S/'multi/private'/mode}
    for name,path in paths.items():
        with np.load(path/f'{cid}.npz') as f:methods[name]=(f['acc'],f['quat'])
    with np.load(P/mode/f'{cid}.npz') as f: mask=f['covered']
    with np.load(ROOT/'03_measurements/recorder/private'/f'{cid}.npz') as f:normal=f['normal']
    rows=[]
    trace=[]
    for i in ([0,1,2] if task=='walk' else [11,12]):
        y,q,v=[np.roll(c['real_'+k][i],-lag,axis=0) for k in ['acc','quat','valid']]
        keep=mask[i]&v&c['body_valid'][i]&np.isfinite(y).all(1)
        for acc,quat in methods.values(): keep&=np.isfinite(acc[i]).all(1)
        if lag>0:keep[-lag:]=False
        if lag<0:keep[:-lag]=False
        if task=='walk':
            step=dict(mode=mode,subject=subject,clip_id=cid,site=i,task=task,covered=mask[i].any(),
                      heading=False,paired=False,long_enough=False,displaced=False)
            trace.append(step)
            key=cid,vimu.NAMES[i]
            if key not in HEAD:continue
            step['heading']=step['covered']
            keep&=np.isfinite(q).all(1)&(np.linalg.norm(q,axis=1)>.5)
            for acc,quat in methods.values(): keep&=np.isfinite(quat[i]).all(1)&(np.linalg.norm(quat[i],axis=1)>.5)
        if task!='walk':keep&=c['body_valid'][23-i]&np.isfinite(c['body_pos'][23-i]).all(1)
        sl=vimu.longest(keep)
        if task=='walk':
            step.update(paired=keep.any(),long_enough=sl.stop-sl.start>=2.5*fs)
        if task=='turn_360':
            diff=c['body_pos'][i,sl]-c['body_pos'][23-i,sl]
            far=(diff*normal[sl]).sum(1)>0
            trace.append(dict(mode=mode,task=task,subject=subject,clip_id=cid,site=i,covered=mask[i].any(),
                paired=keep.any(),duration=(sl.stop-sl.start)/fs,far_s=far.sum()/fs,
                long_enough=sl.stop-sl.start>=2.5*fs,
                far_ok=(sl.stop-sl.start>=2.5*fs and far.sum()>=fs)))
        if sl.stop-sl.start<2.5*fs:continue
        if task=='walk':
            h=HEAD[key]
            pos=c['body_pos'][i,sl,:2]
            line=pos[-1]-pos[0]
            if np.linalg.norm(line)<.5:continue
            step['displaced']=True
            line=line/np.linalg.norm(line)
            co,si=np.cos(h),np.sin(h)
            worn=rotate(y[sl],q[sl])[:,:2]@(np.array([[co,-si],[si,co]])@line)
            X={n:rotate(a[i,sl],r[i,sl])[:,:2]@line for n,(a,r) in methods.items()}
            use=np.ones(len(worn),bool)
            target='Walking direction'
        else:
            # The cross product of right/down image axes is positive away from the lens.
            diff=c['body_pos'][i,sl]-c['body_pos'][23-i,sl]
            use=(diff*normal[sl]).sum(1)>0
            if use.sum()<fs: continue
            worn=y[sl]
            X={n:a[i,sl] for n,(a,r) in methods.items()}
            target='Far wrist'
        for band in ['mid','high']:
            Y=vimu.band(worn,fs,*vimu.BANDS[band])
            data=[]
            for name,x in X.items():
                A=vimu.band(x,fs,*vimu.BANDS[band])
                if task!='walk':A=vimu.cross_half(A,Y)
                z=vimu.scores(A[use],Y[use])
                data.append(dict(mode=mode,endpoint=target,band=band,method=name,clip_id=cid,subject=subject,site=i,seconds=use.sum()/fs,**z))
            if all(np.isfinite(s['r']) for s in data): rows.extend(data)
    return rows,trace
def waveform(df):
    angles=headings()
    jobs=[(r.clip_id,r.mode,r.task,r.subject) for r in df.itertuples() if r.task in ['walk','turn_360']]
    with ProcessPoolExecutor(10,initializer=init_heading,initargs=(angles,)) as pool: records=list(pool.map(one,jobs,chunksize=2))
    a=pd.DataFrame([x for rows,_ in records for x in rows])
    trace=pd.DataFrame([x for _,audit in records for x in audit])
    for task,dest,conditions in [('walk','walking',['covered','heading','paired','long_enough','displaced']),
                                 ('turn_360','wrist',['covered','paired','long_enough','far_ok'])]:
        stages=[]
        for mode,g in trace[trace.task==task].groupby('mode'):
            z=g
            for name in ['input',*conditions]:
                if name!='input':
                    assert g[name].notna().all()
                    z=z[z[name].astype(bool)]
                stages.append([mode,name,len(z),z.clip_id.nunique(),z.subject.nunique()])
        pd.DataFrame(stages,columns=['screen','criterion','site_clips','clips','people']).to_csv(H/(dest+'_support.csv'),index=False)
    a.to_pickle(P/'scores.pkl')
    out=[]
    if a.empty:return out
    a[a.method=='multi'].groupby(['mode','endpoint','band']).agg(site_seconds=('seconds','sum'),n=('subject','nunique'),clips=('clip_id','nunique')).to_csv(H/'coverage.csv')
    for key,g in a.groupby(['mode','endpoint','band']):
        p=g.groupby(['subject','method'])[['r','ratio','rmse']].median()
        t=p.r.unstack()
        assert t.notna().all().all()
        lo,hi=vimu.bootstrap_ci((t.multi-t.single).to_numpy(),5000)
        for m in METHODS:
            h=p.xs(m,level='method')
            out.append([*key,m,len(h),g.clip_id.nunique(),h.r.mean(),h.ratio.mean(),h.rmse.mean(),(t.multi-t.single).mean(),lo,hi])
    return out
def standing(df):
    out=[]
    stats=[]
    names=['worn','body','cal','rout','round2','recorder_atten',CAND]
    def data(m):
        x=input_table(m)
        return x[x.feature.eq('sway_acceleration_rms_AP')]
    base=[data(n) for n in names]
    for mode in SCREENS:
        part=df[df['mode'].eq(mode)&df.task.eq('sway')]
        ids=[]
        for cid in part.clip_id:
            with np.load(P/mode/f'{cid}.npz') as d:
                if d['covered'][0].sum()>=2.5*float(vimu.load(cid)['fs']):ids.append(cid)
        if not ids:continue
        m='multi_'+mode
        t=pd.concat([*base,data(m)])
        z=t[t.clip_id.isin(ids)].pivot_table(index=['subject','clip_id',*K],columns='method',values='value',aggfunc='mean').reindex(columns=names+[m]).dropna()
        x=z.groupby(level=['subject','condition']).median().unstack('condition').dropna()
        matched=z.index.get_level_values('clip_id')[z.index.get_level_values('subject').isin(x.index)].unique()
        sub=part[part.clip_id.isin(matched)]
        assert len(sub)==len(matched)
        stats.append([mode,len(part),len(ids),len(sub),len(x),sub.lumbar.median(),sub.lumbar.mean()])
        if len(x)<3 or x.shape[1]!=16:continue
        assert list(x.columns.get_level_values(0)[::2])==names+[m]
        vals=x.to_numpy().reshape(len(x),8,2)
        ix=np.vstack([np.arange(len(x)),np.random.default_rng(23).integers(len(x),size=(5000,len(x)))])
        ranks=rankdata(vals[ix],axis=1)
        norm=ranks-ranks.mean(1,keepdims=True)
        norm/=np.linalg.norm(norm,axis=1,keepdims=True)
        scores=(norm[:,:,1:]*norm[:,:,:1]).sum(1).mean(-1)
        gain=scores[:,-1]-scores[:,-2]
        lo,hi=np.nanquantile(gain[1:],[.025,.975])
        for j,name in enumerate(METHODS):
            x,y=vals[:,1+j],vals[:,0]
            out.append([mode,'AP sway RMS','feature',name,len(x),z.index.get_level_values('clip_id')[z.index.get_level_values('subject').isin(
                z.groupby(level=['subject','condition']).median().unstack('condition').dropna().index)].nunique(),scores[0,j],
                np.mean(np.mean(abs(x),0)/np.mean(abs(y),0)),np.sqrt(np.mean((x-y)**2)),gain[0],lo,hi])
    pd.DataFrame(stats,columns=['screen','inputs','supported','paired_clips','participants','median_coverage','mean_coverage']).to_csv(H/'standing_support.csv',index=False)
    return out
if __name__=='__main__':
    df=pd.read_csv(P/'views.csv')
    df=df[df['mode'].isin(SCREENS)]
    assert CAND=='recorder_stage'
    evaluation=vimu.catalog('evaluation')
    assert set(df.subject)==set(evaluation.subject) and df.subject.nunique()==35
    assert len(df.merge(evaluation[['clip_id','subject','task']],validate='many_to_one'))==len(df)
    out=pd.DataFrame(waveform(df)+standing(df),columns='screen endpoint band method n clips agreement amplitude rmse gain lo hi'.split())
    out.loc[out.method!='multi',['gain','lo','hi']]=np.nan
    # Keep counts but withhold estimates below the protocol minimum.
    out.loc[out.n<10,['agreement','amplitude','rmse','gain','lo','hi']]=np.nan
    out.to_csv(H/'results.csv',index=False)
    z=out[(out.method=='multi')&(out.band!='high')]
    print(z.to_string(index=False))
    print('T7 pass',len(z[z.screen=='loose'])==3 and (z[z.screen=='loose'].n>=10).all() and (z[z.screen=='loose'].lo>0).all() and (z[(z.screen=='loose')&(z.endpoint=='Walking direction')].agreement>.5).all())
    fig,ax=plt.subplots(figsize=(7,3.6),layout='constrained')
    for i,name in enumerate(SCREENS):
        x=z[(z.screen==name)&(z.n>=10)]
        y=[['Walking direction','Far wrist','AP sway RMS'].index(e)+.15*i for e in x.endpoint]
        ax.hlines(y,x.lo,x.hi,color=colors[i])
        ax.scatter(x.gain,y,color=colors[i],label=['Relaxed','Original'][i])
    ax.axvline(0,ls=':',color='gray')
    ax.set_yticks([.075,1.075,2.075],['Walking direction','Far wrist','AP sway RMS'])
    ax.set_xlabel('Change in agreement from additional views')
    if not ((z.endpoint=='Far wrist')&(z.n>=10)).any():
        ax.text(.4,1.075,'Insufficient paired observations',transform=ax.get_yaxis_transform(),ha='center',va='center',color='0.35')
    ax.legend(fontsize=11,ncol=2,loc='lower center',bbox_to_anchor=(.5,1.01),frameon=False)
    save(fig,H/'gain.png')
