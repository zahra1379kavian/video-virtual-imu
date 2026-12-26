"""Independent-band Stage A. Positions stay in the GVHMR world, in metres."""
import numpy as np
from scipy.special import expit
from observe import bands,filt,smooth,BRANCH
from fit import region,read,H as MODELS,world
def weights(obs,beta):
    q=obs['quality']
    # Per-plane-component precision fraction b_err / (b_err + track_err/support).
    track=np.einsum('tsi,bi->bts',q,beta[:,8:12])+beta[:,4+region][:,None]
    support=obs['support']
    log_support=np.log(np.maximum(support,1e-15))
    w=expit(beta[:,region][:,None]-track+log_support[None])
    return w*(support>0)[None],beta[:,12+region][:,None]
def taper(w,fs):
    if not BRANCH: return w
    # Limit derivatives of the reliability weights relative to each band.
    widths=[1.,.35,.18]
    from scipy.ndimage import gaussian_filter1d
    # Cosine ramps stay inside each supported interval, continuous first derivative.
    def inside(x,s):
        ix=np.arange(len(x))[:,None]
        mask=x>0
        before=np.maximum.accumulate(np.where(mask,-1000000,ix),axis=0)
        after=np.minimum.accumulate(np.where(mask,1000000,ix)[::-1],axis=0)[::-1]
        dist=np.minimum(ix-before,after-ix)
        ramp=.5-.5*np.cos(np.pi*np.minimum(1,dist/(fs*s)))
        y=gaussian_filter1d(x,s*fs,axis=0,mode='nearest')*ramp
        assert np.all(y[~mask]==0)
        return y
    return np.stack([inside(x,s) for x,s in zip(w,widths)])
def mixing_error(o,w,fs):
    from fit import dd
    x=o['plane']
    weighted=(x*w[...,None]).sum(0)
    approx=(np.stack([dd(y,fs) for y in x])*w[...,None]).sum(0)
    exact=dd(weighted,fs)
    return np.sqrt(np.mean(filt(exact-approx,fs,6)**2)),np.sqrt(np.mean(filt(exact,fs,6)**2))
def refine(c,o,beta):
    fs=float(c['fs'])
    pos=c['body_pos'].astype(float).swapaxes(0,1)
    n=o['normal']
    bp=bands(pos,fs)
    depth=np.einsum('btsi,ti->bts',bp,n)[...,None]*n[None,:,None]
    assert np.max(abs(np.einsum('btsi,ti->bts',o['plane'],n)))<1e-5
    w,a=weights(o,beta)
    w=taper(w,fs)
    assert np.all((a>=0)&(a<=1))
    atten=-(depth*a[...,None]).sum(0)
    # Always tracks in plane when fully supported, same missing-data taper.
    uniform=taper(np.broadcast_to(o['support'],w.shape),fs)
    out={}
    for name,share in [('atten',0.),('uniform',uniform),('stage',w)]:
        change=atten+(o['plane']*np.asarray(share)[...,None]).sum(0)
        out[name]=filt(change,fs,6).swapaxes(0,1)
        assert np.isfinite(out[name]).all()
    return out,w,a
def flags(c,M,o,w,a):
    # Diagonal sensitivities in each calibrated accelerometer axis to local
    # orthogonal position measurements. Shape (band, site, time, axis).
    R=world(c)@M[None]
    line=np.einsum('ti,tsij->tsj',o['normal'],R)**2
    observed=np.clip(1-line,0,1)[None]*w[...,None]
    suppressed=np.clip(line,0,1)[None]*a[...,None]
    shares=np.stack([1-observed-suppressed,observed,suppressed],-1)
    assert shares.min()>-1e-5
    return shares.argmax(-1).transpose(0,2,1,3).astype('u1')
