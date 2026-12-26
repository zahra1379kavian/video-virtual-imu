"""Identical WIMUSim and IMU windows for the three T1b conditions.
Match RMS joint jerk at native rate by lowering GVHMR's smoothing cutoff, without using worn data."""
from pathlib import Path
import sys
import pandas as pd
import numpy as np
import torch
from scipy.optimize import brentq
import vimu,resim,sync,tat
from sensor_reconstruction import virtual_imu as sim
from common import plt,save,colors
H=Path(__file__).resolve().parent
P=H/'private'
def jerk(c,fc):
    j=resim.kinematics(c,cutoff=fc,native=True)['joints']
    return np.sqrt(np.mean(np.sum((np.diff(j,3,axis=1)*30**3)**2,axis=2)))
def readings(c,fc,target):
    m={k[4:]:x for k,x in c.items() if k.startswith('mot_')}
    rate=1/np.median(np.diff(target))
    _,s,_,_=sim.simulate(m,rate,fc,target)
    first=np.searchsorted(target,c['video_t'][0]-1e-6)
    sl=slice(first,first+len(c['t']))
    np.testing.assert_allclose(target[sl],c['video_t'],atol=.0002,rtol=0)
    return {short:np.stack([s[i][long][sl] for i in vimu.SITES]) for short,long in
            zip(['acc','gyr','quat','pos'],['acceleration','gyroscope','orientation','position'])}
def one(row):
    cid=row.clip_id
    c=vimu.load(cid)
    root=P/'htd'/cid
    assert (root/'receipt').exists()
    h=torch.load(root/'opt_results.pt',map_location='cpu')
    p=h['smpl_params_global_optimized']
    N=len(c['mot_times'])
    np.testing.assert_array_equal(h['frame_indices'],np.arange(N))
    np.testing.assert_allclose(p['betas'].numpy().reshape(-1,10).mean(0),c['mot_betas'].reshape(-1,10).mean(0),atol=1e-4)
    r=c|dict(mot_translation=p['transl'].numpy().reshape(N,3).astype(float),mot_rotations=torch.cat(
        [p['global_orient'].reshape(N,3),p['body_pose'].reshape(N,63)],1).numpy().reshape(N,22,3).astype(float))
    base,goal=jerk(c,6),jerk(r,6)
    fc=brentq(lambda f:jerk(c,f)-goal,.15,6,xtol=1e-4) if jerk(c,.15)<goal<base else (6. if goal>=base else .15)
    with np.load(Path(row.simulated_imu).parent/'kinematics.npz') as f: target=f['times']
    meta=dict(clip_id=cid,task=row.task,subject=row.subject,body=base,htd=goal,smooth=jerk(c,fc),cutoff=fc)
    meta.update(matched_ok=abs(meta['smooth']/goal-1)<.01,relative_error=meta['smooth']/goal-1)
    fs=float(c['fs'])
    lag=sync.lag_samples(cid,fs)
    c['real_valid'] &= np.roll(c['body_valid'],lag,axis=1)
    from scipy.spatial.transform import Rotation
    worn=c['real_acc'].transpose(1,0,2).astype(float)
    R=Rotation.from_quat(c['body_quat'][...,[1,2,3,0]].reshape(-1,4)).as_matrix().reshape(15,-1,3,3).transpose(1,0,2,3)


    data=[]
    for method,obj,cut in [('gv',c,6.),('htdref',r,6.),('matched',c,fc)]:
        a=readings(obj,cut,target)
        if method=='gv':
            for k in ['acc','gyr','pos']:
                meta['maxdiff_'+k]=np.max(abs(c['body_'+k]-a[k]))
                assert np.corrcoef(c['body_'+k].ravel(),a[k].ravel())[0,1]>.9999
            assert meta['maxdiff_pos']<1e-4 and meta['maxdiff_acc']<.01 and meta['maxdiff_gyr']<.01,meta
            assert np.min(np.abs(np.sum(a['quat']*c['body_quat'],axis=-1)))>1-1e-5
        folder=P/method
        folder.mkdir(exist_ok=True)
        np.savez(folder/f'{cid}.npz',**a)
        for signal in ['acc','gyr']:
            for score in vimu.waveform_rows(c,a[signal],signal,bands=vimu.BANDS|{'primary':(1.,6.)},lag=sync.lag_samples(cid,fs)):
                data.append(score|dict(method=method,subject=row.subject,task=row.task,clip_id=cid))
        axes=tat.main_camera(c|dict(body_pos=a['pos']),cid)
        if axes is not None:
            n=np.cross(axes[:,0],axes[:,1])
            n=n/np.linalg.norm(n,axis=1,keepdims=True)
            acc=np.gradient(np.gradient(a['pos'],axis=1),axis=1)*fs**2
            depth=np.einsum('sti,ti->ts',acc,n)
            # World yaw of the worn sensor is not registered. Use the candidate's
            # local frame as proxy, with bandpassed specific force on both sides.
            basis=Rotation.from_quat(a['quat'][...,[1,2,3,0]].reshape(-1,4)).as_matrix().reshape(15,-1,3,3).transpose(1,0,2,3)
            ratios=[]
            for i in range(15):
                ok=c['real_valid'][i]&np.isfinite(worn[:,i]).all(1)
                if lag>0: ok[:lag]=False
                if lag<0: ok[lag:]=False
                sl=vimu.longest(ok)
                if sl.stop-sl.start<2.5*fs: continue
                ix=np.arange(len(t:=c['t']))[sl]-lag
                ax=np.einsum('ti,tij->tj',n[ix],basis[ix,i])
                x,y=[np.sum(ax*vimu.band(d,fs,1,6),1) for d in [a['acc'][i,ix],worn[sl,i]]]
                ratios.append(np.linalg.norm(x)/np.linalg.norm(y))
            meta['depth_'+method]=np.median(ratios)
            meta['jerk_gyr_'+method]=np.sqrt(np.mean(np.gradient(np.gradient(a['gyr'],axis=1),axis=1)**2))*fs**2

    return data,meta
def summarize(df,meta):
    meta.to_csv(P/'jitter.csv',index=False)
    df.to_pickle(P/'wave.pkl')
    print(meta.describe().T)
    g=df.groupby(['subject','signal','band','method'])[['r','r_fixed','ratio','rmse']].median()
    out=g.groupby(['signal','band','method']).mean()
    out.to_csv(H/'signals.csv')
    print(out)
    rows=[]
    for sig in ['acc','gyr']:
        values=g.xs((sig,'primary'),level=('signal','band')).r.unstack()
        for base in ['gv','matched']:
            delta=values.htdref-values[base]
            # Two signal families, Bonferroni; must beat BOTH controls
            rng=np.random.default_rng(4)
            lo,hi=np.quantile(rng.choice(delta.to_numpy(),(10000,len(delta))).mean(1),[.0125,.9875])
            rows.append(dict(signal=sig,baseline=base,gain=delta.mean(),lo=lo,hi=hi,n=len(delta)))
    print(pd.DataFrame(rows))
    pd.DataFrame(rows).to_csv(H/'contrast.csv',index=False)
    summary=meta.groupby('subject')[['body','htd','smooth','depth_gv','depth_htdref','depth_matched']].median().mean()
    summary.to_csv(H/'jerk_depth.csv')
    fig,ax=plt.subplots(1,2,figsize=(9,3.5),layout='constrained')
    ax[0].scatter(meta.body,meta.htd,s=17,c=colors[0],label='HTD')
    ax[0].scatter(meta.body,meta.smooth,s=10,c=colors[1],label='Smoothed')
    ax[0].set(xlabel='GVHMR jerk (m/s³)',ylabel='Output jerk (m/s³)',xscale='log',yscale='log')
    ax[0].legend()
    for i,(m,label) in enumerate([('gv','GVHMR'),('matched','Smoothed'),('htdref','HTD')]):
        v=out.xs(m,level='method')
        ax[1].bar(np.arange(2)+.26*(i-1),[v.loc[(s,'primary'),'r'] for s in ['acc','gyr']],width=.25,color=colors[i],label=label)
    ax[1].set_xticks([0,1],['Acceleration','Gyroscope'])
    ax[1].set(ylabel='1–6 Hz correlation',ylim=(0,1))
    ax[1].legend(fontsize=10)
    save(fig,H/'bench.png')
if __name__=='__main__':
    jobs=list(vimu.catalog('development').itertuples())
    tables,notes=[],[]
    for r in jobs:
        if 'pilot' in sys.argv and not (P/'htd'/r.clip_id/'receipt').exists(): continue
        a,m=one(r)
        tables.extend(a)
        notes.append(m)
        print(len(notes),m,flush=True)
    if 'pilot' not in sys.argv: assert len(notes)==len(jobs)==40 and len({j.subject for j in jobs})==5
    if len(notes)==40: summarize(pd.DataFrame(tables),pd.DataFrame(notes))
