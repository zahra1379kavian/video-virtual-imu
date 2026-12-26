"""Frozen model, exact post-mount guard, reference scores with and without per-method rotation."""
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np,pandas as pd,torch
import vimu,sync
from common import ROOT,save,plt,colors
from test import score,sources
H=Path(__file__).resolve().parent
DIR=ROOT/'05_simulation'
def read(r):
    cid=r['clip_id']
    c=vimu.load(cid)
    predictions={}
    for prefix in ('','recorder'):
        for name in ['stage','uniform','atten','cal']:
            with np.load(DIR/prefix/'private'/name/f'{cid}.npz') as f:
                predictions[prefix+'_'+name if prefix else name]={k:f[k] for k in ['acc','gyr','quat']}
    cal=predictions['cal']
    np.testing.assert_array_equal(cal['acc'],predictions['recorder_cal']['acc'])
    with np.load(ROOT/'03b_uncertainty/recorder/all.npz') as d:
        np.testing.assert_array_equal(cal['gyr'],(c['body_gyr']@d['mount']).astype('f'))
    for name,x in predictions.items():
        for k in ('gyr','quat'):
            assert np.isfinite(x[k]).all() and np.array_equal(x[k],cal[k]),(name,k)
    guard=[r['task'],cid,max(np.max(abs(x['gyr']-cal['gyr'])) for x in predictions.values()),
           max(np.max(abs(x['quat']-cal['quat'])) for x in predictions.values()),np.sqrt(np.mean((c['body_gyr']-cal['gyr'])**2))]
    assert guard[2]==guard[3]==0
    t=[]
    if r['cohort']=='evaluation':
        for sig in ('acc','gyr'):
            methods=sources(cid,c,sig)|{n:a[sig] for n,a in predictions.items() if n!='recorder_cal'}
            df=pd.DataFrame(score(c,cid,methods,sig),columns='site region band method r ratio rmse fixed'.split())
            # Same set of site-window pairs for the model and all primary controls.
            core=df
            good=core.groupby(['site','band']).r.count()
            df=df.merge(good[good==core.method.nunique()].reset_index()[['site','band']],on=['site','band'])
            t.append(df.assign(subject=r['subject'],task=r['task'],clip_id=cid,signal=sig))
    return guard,t
if __name__=='__main__':
    torch.set_num_threads(1)
    with ProcessPoolExecutor(6) as pool: d=list(pool.map(read,vimu.catalog().to_dict('records'),chunksize=3))
    g=pd.DataFrame([x for x,_ in d],columns='task cid max_gyr max_quat mount_rms'.split())
    g.groupby('task').agg(clips=('cid','size'),max_gyr=('max_gyr','max'),max_quat=('max_quat','max'),mount_rms=('mount_rms','median')).to_csv(H/'gyro_guard.csv')
    df=pd.concat([m for _,a in d for m in a],ignore_index=True)
    (H/'private').mkdir(exist_ok=True)
    df.to_pickle(H/'private/frozen.pkl')
    k=['signal','task','region','band','method']
    g=df.groupby(k+['subject'])[['r','fixed','ratio','rmse']].median()
    tab=g.groupby(k).mean()
    tab['n']=g.r.groupby(k).count()
    tab.to_csv(H/'signals.csv')
    p=g.groupby(['signal','region','band','method','subject']).mean()
    summary=p.groupby(['signal','region','band','method']).mean()
    summary.to_csv(H/'signal_summary.csv')
    plot(summary)
def plot(summary):
    fig,ax=plt.subplots(2,2,figsize=(11,6.7),layout='constrained')
    for i,sig in enumerate(['acc','gyr']):
        for j,measure in enumerate(['r','ratio']):
            a=ax[i,j]
            t=summary.xs(sig).reset_index()
            for h,m in enumerate(['body','recorder_atten','recorder_uniform','recorder_stage','rout','round2']):
                if i and h in [1,2]:continue
                if i and h==3:m="cal"
                view=t[t.method==m].pivot(index='region',columns='band',values=measure).loc[['trunk','arm','leg','foot'],['slow','mid','high']]
                for z,y in enumerate(view.to_numpy()):
                    label=['Body','Attenuation','Uniform','Recorder A','Report','Round two'][h]
                    if i and h==3:label='Mounted body / Stage A'
                    a.plot(np.arange(3)+3*z,y,'.-',color=colors[h],lw=1.4,label=label if not z else None,
                           zorder=8 if i and h==3 else 2,alpha=.82 if i and h==3 else 1,ms=5)
            a.set_xticks([1,4,7,10],['Trunk','Arms','Legs','Feet'])
            a.set_ylabel(('Acceleration' if not i else 'Gyroscope')+(' correlation' if not j else ' RMS ratio'))
            for x in (2.5,5.5,8.5): a.axvline(x,c='gray',ls=':',lw=.8)
            if j: a.axhline(1,c='gray',ls='--',lw=.8)
    ax[0,0].legend(ncol=3,fontsize=10,loc='lower center',bbox_to_anchor=(.5,1.01))
    ax[1,0].legend(ncol=2,fontsize=10,loc='lower center',bbox_to_anchor=(.5,1.01))
    fig.suptitle('Within each region, left to right    0.1–1 Hz     1–3 Hz     3–6 Hz\nGyroscope curves overlap after cross-half alignment. Stage A preserves the mounted gyroscope.')
    save(fig,H/'signals.png')
