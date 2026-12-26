"""T3 uses the pre-existing per-site LK tracks as specified. No task argument.
Estimates are relative translations, with a per-frame support and quality vector.
No assumption that a patch has the same absolute projected position as its sensor."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import os
import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
from scipy.signal import butter,sosfiltfilt
import vimu,keypoints as kp,tracks
from common import save,plt,colors
H=Path(__file__).resolve().parent
BRANCH=os.environ.get('PIPE_BRANCH','')
assert BRANCH in ('','recorder')
SOURCE=H.parent/'02b_recorder/private/tracks'
H=H/BRANCH
P=H/'private'
def smooth(x,fs,width=.15):
    return gaussian_filter1d(x,fs*width,axis=0)
def filt(x,fs,hz,kind='lowpass'):
    return sosfiltfilt(butter(2,hz,btype=kind,fs=fs,output='sos'),x,axis=0)
def bands(x,fs):
    slow=filt(x,fs,.1,'highpass')
    mid=filt(x,fs,1,'highpass')
    high=filt(x,fs,3,'highpass')
    return np.stack((slow-mid,mid-high,high))
def innovation(t,pos,axes,depth,ts,xy,uu,seen,centres=None):
    # Product rule d(x Z/f) = Z/f dx + x d(Z/f). Common smoothed depth only.
    if centres is None: centres=kp.site_points(xy)
    pixel=centres-np.array([1344.,760.])
    delta=np.diff(ts,prepend=ts[0])
    tm=ts-delta/2
    z=np.interp(ts,t,depth)
    metric=.5*(z[1:]+z[:-1])[:,None,None]*uu[1:] + .5*(pixel[1:]+pixel[:-1])*np.diff(z)[:,None,None]
    basis=CubicSpline(t,axes)(np.clip(tm[1:],t[0],t[-1]))
    x=CubicSpline(t,pos)(np.clip(ts,t[0],t[-1]))
    expected=np.einsum('tki,tsi->tsk',basis,np.diff(x,axis=0))
    valid=seen[1:]&(ts[:-1]>=t[0])[:,None]&(ts[1:]<=t[-1])[:,None]&np.isfinite(metric).all(2)
    seen[0]=False
    seen[1:]=valid
    return np.concatenate((np.zeros_like(uu[:1]),np.where(valid[...,None],metric-expected,0)))
def observation(cid,c,view):
    f=SOURCE/f'{cid}__{view}.npz' if BRANCH else tracks.lk_path(cid+'__'+view)
    if f is None or not Path(f).is_file(): return None
    with np.load(f) as d:
        ts=d['times'].astype(float)
        xy=d['xy'].astype(float)
        data=d['fits' if BRANCH else 'deltas'].astype(float)
        counts=np.nan_to_num(data[:,:15,4]) if BRANCH else d['counts'][:,:15].astype(float)
    if len(ts)<30: return None
    dt=1/30 if BRANCH else np.median(np.diff(ts))
    if not BRANCH: assert np.allclose(np.diff(ts),dt) and abs(1/dt-30)<.5
    assert np.all(np.diff(ts)>0)
    fs=float(c['fs'])
    t=c['video_t']
    pos=c['body_pos'].transpose(1,0,2).astype(float)
    image=kp.resample(ts,kp.site_points(xy),t,.12)
    cam=kp.camera_axes(pos,image,fs,1.5,.25)
    if cam is None: return None
    scale,axes=cam
    # Smooth inverse scale (distance) as in experiment 23
    good=np.isfinite(image).all(2).sum(1)>=6
    if good.mean()<.3 or not (scale>0).all(): return None
    z=np.linspace(-1,1,len(t))
    depth=np.polyval(np.polyfit(z[good],1/scale[good],min(3,max(1,int(np.ptp(t)/3)))),z)
    if depth.min()<=0: return None
    # Require a background estimate. Contract from tracking/shared/tracking.py is
    # previous-to-current translation in source pixels, rotation, fractional scale.
    bg=np.ma.median(np.ma.masked_invalid(data[:,15:,:2]),axis=1).filled(np.nan)
    u=data[:,:15,:2]-bg[:,None]
    seen=np.isfinite(u).all(2)&(counts>=4)
    # Sites were independently reseeded every five frames. The saved tracker has no
    # appearance logits or individual residuals. Use local step-fit residual, change
    # in scale and point count as observable quality proxies on ALL 15 sites.
    uu=np.where(seen[...,None],u,0)
    trend=smooth(uu,1/dt,.05)/np.maximum(smooth(seen.astype(float),1/dt,.05)[...,None],1e-6)
    residual=np.linalg.norm(uu-trend,axis=-1)
    speed=np.linalg.norm(uu,axis=-1)
    loss=np.nan_to_num(abs(data[:,:15,3]),nan=1)
    if BRANCH:
        duration=np.diff(ts,prepend=ts[0])
        seen&=((duration>=.015)&(duration<=.051))[:,None]
        speed*=dt/np.maximum(duration[:,None],.015)
        assert np.isfinite(data[:,:15,6:8][seen]).all()
        residual=np.nan_to_num(data[:,:15,6],nan=0.)
        # Fraction lost and reverse-consistency relative to the tracking screen.
        ambiguity=1-counts/np.maximum(1,np.nan_to_num(data[:,:15,5]))+np.nan_to_num(data[:,:15,7])/.7
        loss=ambiguity/30
        assert np.all(ambiguity>=0)
    step=innovation(t,pos,axes,depth,ts,xy,uu,seen)
    path=np.cumsum(step,axis=0)
    grid=ts
    if BRANCH:
        grid=np.linspace(ts[0],ts[-1],int(round(np.ptp(ts)*30))+1)
        if len(grid)<30: return None
        dt=grid[1]-grid[0]
        # Linear interpolation avoids cubic overshoot across missed frames.
        from scipy.interpolate import interp1d
        path=interp1d(ts,path,axis=0)(grid)
    path=sosfiltfilt(butter(4,6,fs=1/dt,output='sos'),path,axis=0)
    delta=CubicSpline(grid,path)(np.clip(t,ts[0],ts[-1]))
    # Exclude held ends. A gap is downweighted on BOTH sides to avoid differentiation spikes.
    idx=np.searchsorted(ts,t).clip(0,len(ts)-1)
    obs=seen[idx]&seen[np.maximum(idx-1,0)]&good[:,None]&(t>=ts[0])[:,None]&(t<=ts[-1])[:,None]
    support=smooth(obs.astype(float),fs,.12)**3
    if BRANCH: support*=smooth(obs.astype(float),fs,.04)
    q=np.stack([np.log1p(residual),np.log1p(speed),np.log1p(30*loss),np.sqrt(36/np.maximum(1,counts))],-1)
    q=smooth(q[idx]*obs[...,None],fs,.2)/np.maximum(smooth(obs.astype(float),fs,.2)[...,None],1e-6)
    # Split displacement first, then lift each band. Avoid rotating an arbitrary integration constant.
    plane=np.einsum('tki,btsk->btsi',axes,bands(delta,fs))
    normal=np.cross(axes[:,0],axes[:,1])
    assert np.max(abs(np.linalg.norm(normal,axis=-1)-1))<1e-5
    # Raw changes are bandlimited again after weighting in Stage A.
    return dict(plane=plane,normal=normal,quality=q,support=support,depth=depth)
def one(job):
    cid,cam=job
    c=vimu.load(cid)
    result=observation(cid,c,cam)
    if result is None:
        (P/f'{cid}.npz').unlink(missing_ok=True)
        return [cid,0,0,np.nan,np.nan]
    assert all(np.isfinite(x).all() for x in result.values())
    np.savez(P/f'{cid}.npz',**{k:a.astype('f') for k,a in result.items()})
    return [cid,1,(result['support']>.5).mean(),np.median(result['depth'])*1000,
            np.percentile(np.linalg.norm(result['plane'][2],axis=-1),90)*1000]
if __name__=='__main__':
    P.mkdir(parents=True,exist_ok=True)
    cat=vimu.catalog()
    with ProcessPoolExecutor(16) as pool:
        notes=pd.DataFrame(pool.map(one,zip(cat.clip_id,cat.camera),chunksize=3),columns=['clip_id','usable','support','mm_px','p90_mm'])
    notes=notes.merge(cat[['clip_id','task','subject']],validate='one_to_one')
    notes.to_csv(P/'views.csv',index=False)
    out=notes.groupby('task').agg(n=('usable','size'),usable=('usable','sum'),support=('support','median'),mm_px=('mm_px','median'),p90_mm=('p90_mm','median'))
    out.to_csv(H/'observations.csv')
    print(out,notes.describe())
    fig,ax=plt.subplots(1,2,figsize=(9,3.8),layout='constrained')
    for a,label,k in zip(ax,['Scale (mm/px)','Supported site samples (%)'],['mm_px','support']):
        a.boxplot([notes[notes.task.eq(x)][k].dropna()*(100 if k=='support' else 1) for x in out.index],vert=False,labels=['Chair rise','Standing','TUG','Turn','Walk'])
        a.set_xlabel(label)
    save(fig,H/'support.png')
