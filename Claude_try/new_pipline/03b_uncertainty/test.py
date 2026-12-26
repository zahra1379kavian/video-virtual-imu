"""T3 stage-A test. Five held tasks, no development participants scored.
Reference times are identical. Each method has its own cross-half rotation. All methods
use the same finite samples. Primary metric is the study's cross-half aligned
normalized correlation. Also store fixed axes and amplitude. No lag tuning."""
import numpy as np,pandas as pd,torch,sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sync,vimu
from common import save,plt,colors,ROOT
from build import run,P,NAMES
from observe import BRANCH
H=Path(__file__).resolve().parent/BRANCH
def metrics(x,y):
    # M x T x 3
    xx=np.empty_like(x)
    mid=len(y)//2
    for a,b in [(slice(None,mid),slice(mid,None)),(slice(mid,None),slice(None,mid))]:
        U,_,V=np.linalg.svd(x[:,a].transpose(0,2,1)@y[a])
        U[:,:,-1]*=np.sign(np.linalg.det(U@V))[:,None]
        xx[:,b]=x[:,b]@(U@V)
    rms=np.sqrt((x*x).mean((1,2)))
    ref=np.sqrt((y*y).mean())
    return np.column_stack([(xx*y).mean((1,2))/(ref*rms),rms/ref,np.sqrt(((xx-y)**2).mean((1,2))),(x*y).mean((1,2))/(ref*rms)])
def score(c,cid,methods,signal='acc'):
    fs=float(c['fs'])
    lag=sync.lag_samples(cid,fs)
    X=np.stack([a for a in methods.values()])
    Y=np.roll(c['real_'+signal],-lag,axis=1)
    ok=np.roll(c['real_valid'],-lag,axis=1)&c['body_valid']&np.isfinite(Y).all(-1)&np.isfinite(X).all((0,3))
    if lag>0: ok[:,-lag:]=False
    if lag<0: ok[:,:-lag]=False
    answer=[]
    for i,group in enumerate(vimu.GROUP):
        sl=vimu.longest(ok[i])
        if sl.stop-sl.start<2.5*fs: continue
        a=np.concatenate([Y[None,i,sl],X[:,i,sl]],axis=0)
        for band,bounds in vimu.BANDS.items():
            f=vimu.band(a.swapaxes(0,1),fs,*bounds).swapaxes(0,1)
            if np.mean(f[0]**2)<1e-16: continue
            with np.errstate(invalid='ignore',divide='ignore'): scores=metrics(f[1:],f[0])
            scores[(f[1:]**2).mean((1,2))<1e-16,0::3]=np.nan
            for name,row in zip(methods,scores):
                answer.append([i,group,band,name,*row])
    return answer
def sources(cid,c,signal):
    with np.load(vimu.PRIVATE/'pred/a40v2_oe'/f'{cid}.npz') as d: old=d[signal]
    return {'body':c['body_'+signal],'rout':c['rout_'+signal],'round2':old}
def one(r):
    cid=r['clip_id']
    c=vimu.load(cid)
    assert r['cohort']=='evaluation'
    pred=run(c,cid,r['task'])
    methods=sources(cid,c,'acc')|{name:d['acc'] for name,d in pred.items()}
    return pd.DataFrame(score(c,cid,methods),columns='site region band method r ratio rmse fixed'.split()).assign(subject=r['subject'],task=r['task'],clip_id=cid)
def decision(df,folder):
    # Apply the T3 comparison on exactly paired site/clips. Additional historic
    # comparisons can be constant on these rows. They do not set the gate.
    cols=['clip_id','site','band']
    core=df[df.method.isin(['body','stage','uniform','cal','atten'])]
    valid=core.groupby(cols).r.count()
    df=df.merge(valid[valid==5].reset_index()[cols],on=cols)
    g=df.groupby(['task','region','band','subject','method'])[['r','ratio','rmse','fixed']].median()
    agg=g.groupby(['task','region','band','method']).mean()
    agg['n']=g.r.groupby(['task','region','band','method']).count()
    agg.to_csv(folder/'wave.csv')
    wide=g.r.unstack()
    assert wide[['body','stage','uniform','cal','atten']].notna().all().all()
    rows=[]
    for key,d in wide.groupby(level=[0,1,2]):
        v=d.mean()
        diff=d.stage-d.body
        lo,hi=vimu.bootstrap_ci(diff.to_numpy(),5000)
        gap=v.stage-max(v.body,v.uniform)
        rows.append([*key,len(d),gap,diff.mean(),lo,hi, (d.stage-d.atten).mean(),gap>=-.02 and (key[1] not in ['arm','trunk'] or key[2] not in ['mid','high'] or lo>0)])
    table=pd.DataFrame(rows,columns='task region band people gap gain lo hi vs_atten passed'.split())
    protocol=wide.groupby(level=[0,1,2]).mean()
    table['gap_with_cal']=(protocol.stage-protocol[['body','uniform','cal']].max(axis=1)).to_numpy()
    table['within_margin']=table.gap>=-.02
    assert len(table)==80
    table.to_csv(folder/'gate.csv',index=False)
    print(table.groupby(['region','band']).agg(passed=('passed','sum'),worst=('gap','min'),gain=('gain','mean')))
    print('T3 pass',table.passed.all())
    plot=table.pivot(index=['region','band'],columns='task',values='gain').reindex(columns=vimu.TASKS)
    fig,ax=plt.subplots(figsize=(8,6),layout='constrained')
    m=ax.imshow(plot,cmap='RdBu',vmin=-.25,vmax=.25,aspect='auto')
    ax.set_xticks(range(5),['Walk','TUG','Turn','Chair rise','Standing'])
    ax.set_yticks(range(len(plot)),[a+' · '+b for a,b in plot.index])
    for i,j in np.ndindex(plot.shape): ax.text(j,i,f'{plot.iloc[i,j]:+.2f}',ha='center',va='center',fontsize=11,color='white' if abs(plot.iloc[i,j])>.15 else 'black')
    fig.colorbar(m,ax=ax,label='Change in correlation vs GVHMR')
    save(fig,folder/'held_task.png')
if __name__=='__main__':
    torch.set_num_threads(1)
    cat=vimu.catalog('evaluation')
    assert cat.subject.nunique()==35 and set(cat.subject).isdisjoint(vimu.catalog('development').subject)
    with ProcessPoolExecutor(12) as pool: df=pd.concat(pool.map(one,cat.to_dict('records'),chunksize=2))
    (H/'private').mkdir(exist_ok=True)
    df.to_pickle(H/'private/test.pkl')
    decision(df,H)
