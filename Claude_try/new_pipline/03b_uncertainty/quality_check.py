"""Post hoc held-task measurement diagnostic on identical registered recorder observations.
Do spatial residual and ambiguity add information beyond speed, count and support?"""
import numpy as np,pandas as pd
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from scipy.optimize import lsq_linear
from scipy.stats import rankdata
import vimu
from fit import H,errors,GROUPS
from observe import BRANCH
from common import plt,colors,save
assert BRANCH=='recorder'
def segment(job):
    cid,subject,hold,role=job
    with np.load(H/f'{hold}.npz') as f: mount=f['mount']
    rows=np.array(list(errors(cid,mount)))
    if not len(rows): return None
    # band, region, plane errors, depth errors, cross term, energy, support, 4 quality terms
    assert rows.shape[1]==13
    x=rows[rows[:,8]>.8]
    return pd.DataFrame(x[:,[0,1,2,3,8,9,10,11,12]],columns='band region body track support rms speed ambiguity count'.split()).assign(hold=hold,role=role,subject=subject,cid=cid)
def reduced(df):
    # Refit the same least squares objective without spatial residual and ambiguity.
    X=np.column_stack([np.eye(4)[df.region.astype(int)],df[['speed','count']]])
    w=1/np.sqrt(df.groupby('subject').subject.transform('size').to_numpy())
    b=lsq_linear(X*w[:,None],np.log(df.track.to_numpy()+1.e-9)*w,bounds=(np.r_[np.full(4,-np.inf),0.,0.],np.inf))
    assert b.success
    return b.x
def auc(g,k):
    y=g.better.to_numpy(bool)
    n=y.sum()
    if n==0 or n==len(y):return np.nan
    r=rankdata(g[k])
    return (r[y].sum()-n*(n+1)/2)/(n*(len(y)-n))
if __name__=='__main__':
    (H/'private').mkdir(exist_ok=True)
    jobs=[(r.clip_id,r.subject,k,r.cohort) for r in vimu.catalog().itertuples() for k in vimu.TASKS
          if (r.cohort=='development')==(r.task!=k)]
    with ProcessPoolExecutor(7) as pool: df=pd.concat(pool.map(segment,jobs,chunksize=3),ignore_index=True)
    records=[]
    for (hold,band),g in df.groupby(['hold','band']):
        with np.load(H/f'{hold}.npz') as f: beta=f['beta'][int(band)]
        train=g[g.role=='development']
        test=g[g.role=='evaluation'].copy()
        assert set(train.subject).isdisjoint(test.subject)
        b=reduced(train)
        i=test.region.to_numpy(int)
        body=beta[i]+np.log(test.support)
        test['reduced']=body-b[i]-test[['speed','count']].to_numpy()@b[4:]
        test['direct']=body-beta[i+4]-test[['rms','speed','ambiguity','count']].to_numpy()@beta[8:12]
        test['better']=test.track<test.body
        test['truth']=np.log((test.body+1.e-9)/(test.track+1.e-9))
        records.append(test)
    data=pd.concat(records,ignore_index=True)
    data.to_pickle(H/'private/relative_errors.pkl')
    rows=[]
    for (sub,task,band,region),g in data.groupby(['subject','hold','band','region']):
        rows.append([sub,task,int(band),GROUPS[int(region)],len(g),g.better.mean(),auc(g,'direct'),auc(g,'reduced'),
            (g.direct-g.truth).abs().median(),(g.reduced-g.truth).abs().median()])
    tab=pd.DataFrame(rows,columns='subject task band region windows wins direct reduced direct_mae reduced_mae'.split())
    tab.to_csv(H/'private/quality.csv',index=False)
    paired=tab.dropna(subset=['direct','reduced']).copy()
    person=paired.groupby(['subject','band'])[['direct','reduced','wins','direct_mae','reduced_mae']].mean()
    summary=person.groupby('band')[['direct','reduced']].mean()
    summary=summary.join(tab.groupby(['subject','band'])[['wins','direct_mae','reduced_mae']].mean().groupby('band').mean())
    # Include log(support) exactly as in the Stage A log-odds.
    data['bucket']=pd.cut(data.direct,[-np.inf,-4,-2,-1,0,1,2,4,np.inf],labels=False)
    data.groupby(['band','bucket']).agg(n=('subject','nunique'),windows=('better','size')).to_csv(H/'quality_counts.csv')
    data.groupby(['subject','hold']).agg(clips=('cid','nunique'),windows=('better','size')).to_csv(H/'private/quality_availability.csv')
    for i,g in person.groupby('band'):
        lo,hi=vimu.bootstrap_ci((g.direct-g.reduced).to_numpy(),5000)
        summary.loc[i,['n','gain','lo','hi']]=[len(g),(g.direct-g.reduced).mean(),lo,hi]
    summary.to_csv(H/'quality_check.csv')
    print(summary.to_string(),len(paired),len(tab))
    fig,ax=plt.subplots(1,2,figsize=(10,3.5),layout='constrained')
    for i,label in enumerate(['0.1–1','1–3','3–6']):
        t=data[data.band==i].copy()
        t['bin']=pd.cut(t.direct,[-np.inf,-4,-2,-1,0,1,2,4,np.inf],labels=False)
        y=t.groupby(['subject','bin']).better.mean().groupby('bin').mean()
        ax[0].plot(y.index,y,'o-',color=colors[i],label=label+' Hz')
    ax[0].set_xticks(range(8),['<−4','−4','−2','−1','0','1','2','4+'])
    ax[0].set(xlabel='Predicted log error ratio (bin lower edge)',ylabel='Fraction favouring tracks',ylim=(0,1))
    ax[0].legend(fontsize=10)
    for i,k in enumerate(['reduced','direct']):
        ax[1].bar(np.arange(3)+.34*(i-.5),summary[k],width=.32,color=colors[i],label=['Speed and count','All diagnostics'][i])
    ax[1].set_xticks(range(3),['0.1–1','1–3','3–6'])
    ax[1].axhline(.5,ls=':',color='gray')
    ax[1].set(xlabel='Frequency (Hz)',ylabel='Within-region ROC AUC',ylim=(0,1))
    ax[1].legend(fontsize=10)
    save(fig,H/'quality_check.png')
