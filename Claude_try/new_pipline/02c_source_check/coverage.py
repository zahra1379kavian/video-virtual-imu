"""Sensitivity to additional recorder sources. Keep locked estimates, replace only recovered clips.
Use original fitted parameters. All evaluations outside the fitting set.
No changes to any stage gate. Keep the original method names for comparison in this directory only."""
from pathlib import Path
import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np,pandas as pd
from common import ROOT,save,colors,plt
import vimu,observe,fit,build,torch
from refine_a import flags,refine
from test import score
H=Path(__file__).resolve().parent
P=H/'private'
def one(job):
    cid,subject,task=job
    c=vimu.load(cid)
    fit.P=P
    o=fit.read(cid)
    assert o['support'].any()
    with np.load(fit.H/'all.npz') as f: M,beta=f['mount'],f['beta']
    after=build.run(c,cid,'all')
    with np.load(ROOT/'05_simulation/recorder/private/stage'/f'{cid}.npz') as f:
        assert np.array_equal(f['gyr'],after['stage']['gyr']) and np.array_equal(f['quat'],after['stage']['quat'])
        np.testing.assert_array_equal(f['acc'],after['cal']['acc'])
    delta,w,a=refine(c,o,beta)
    np.savez_compressed(P/'axis'/f'{cid}.npz',flags=flags(c,M,o,w,a),correction_m=delta['stage'].astype('f'),
        gyro_flag=0,track_fraction=w.astype('f'),depth_attenuation=a.astype('f'))
    for name in ['stage','uniform','atten']:
        np.savez(P/name/f'{cid}.npz',**after[name])
    return [[cid,subject,task,*x] for x in score(c,cid,{n:d['acc'] for n,d in after.items()})]
if __name__=='__main__':
    assert observe.BRANCH=='recorder'
    for name in ['stage','uniform','atten','axis']:(P/name).mkdir(exist_ok=True)
    torch.set_num_threads(1)
    rows=pd.read_csv(P/'outcomes.csv')
    d=rows[rows.main&rows.result.isin(['tracked','cached'])].merge(vimu.catalog('evaluation')[['clip_id','subject']],on='clip_id')
    z=[(r.clip_id,r.subject,r.task) for r in d.itertuples()]
    with ProcessPoolExecutor(4) as pool:df=pd.DataFrame([x for g in pool.map(one,z) for x in g],columns='clip_id subject task site region band method r ratio rmse fixed'.split())
    df.to_pickle(P/'wave.pkl')
    metrics=['r','ratio','rmse','fixed']
    base=pd.read_pickle(ROOT/'11_evaluation/private/frozen.pkl')
    base=base[base.signal.eq('acc')&base.method.isin(['cal','recorder_stage','recorder_uniform','recorder_atten'])].copy()
    base.method=base.method.str.replace('recorder_','',regex=False)
    # Same exact scored sites and windows as the locked comparison.
    cols=['clip_id','subject','task','site','region','band','method']
    df=base[cols+metrics].merge(df,on=cols,how='left',validate='one_to_one',suffixes=('_orig',''))
    for k in metrics:
        changed=df.clip_id.isin(d.clip_id)
        assert df.loc[changed,k].notna().all()
        df.loc[~changed,k]=df.loc[~changed,k+'_orig']
    assert np.isfinite(df[metrics]).all().all()
    extra=df[changed].groupby(['subject','region','band','method'])[['r_orig','ratio_orig',*metrics]].median()
    extra.groupby(['region','band','method']).mean().to_csv(H/'recovered_only.csv')
    g=df.groupby(['subject','task','region','band','method'])[['r_orig','ratio_orig',*metrics]].median()
    g.groupby(['task','region','band','method']).mean().to_csv(H/'sensitivity.csv')
    t=g.groupby(['subject','region','band','method']).mean()
    summary=t.groupby(['region','band','method']).mean()
    summary.to_csv(H/'sensitivity_summary.csv')
    x=summary.xs('stage',level='method').xs('mid',level='band')
    fig,axes=plt.subplots(1,2,figsize=(9,3.5),layout='constrained')
    for ax,k,title in zip(axes,['r','ratio'],['1–3 Hz correlation','RMS ratio']):
        for i,v in enumerate([k+'_orig',k]):
            ax.bar(np.arange(len(x))+.37*(i-.5),x[v],width=.35,color=colors[i],label=['Original inventory','Expanded inventory'][i])
        ax.set_xticks(np.arange(len(x)),x.index)
        ax.set_ylabel(title)
        ax.set_ylim(min(0,x[[k+'_orig',k]].min().min()*1.1),x[[k+'_orig',k]].max().max()*1.35)
    axes[0].legend(fontsize=10)
    save(fig,H/'coverage.png')
    print('recovered evaluated',len(d),d.subject.nunique(),x.round(4))
