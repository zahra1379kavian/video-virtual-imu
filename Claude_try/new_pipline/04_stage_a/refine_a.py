"""Independent-band Stage A. Positions stay in the GVHMR world, in metres."""
import numpy as np
from scipy.special import expit
from observe import bands,filt,smooth
from fit import region,read,H as MODELS,world
def weights(obs,beta):
    q=obs['quality']
    # Per-plane-component precision fraction b_err / (b_err + track_err/support).
    track=np.einsum('tsi,bi->bts',q,beta[:,8:12])+beta[:,4+region][:,None]
    support=obs['support']
    log_support=np.log(np.maximum(support,1e-15))
    w=expit(beta[:,region][:,None]-track+log_support[None])
    return w*(support>0)[None],beta[:,12+region][:,None]
def refine(c,o,beta):
    fs=float(c['fs'])
    pos=c['body_pos'].astype(float).swapaxes(0,1)
    n=o['normal']
    bp=bands(pos,fs)
    depth=np.einsum('btsi,ti->bts',bp,n)[...,None]*n[None,:,None]
    assert np.max(abs(np.einsum('btsi,ti->bts',o['plane'],n)))<1e-5
    w,a=weights(o,beta)
    atten=-(depth*a[...,None]).sum(0)
    # Equal track precision across observed samples, same missing-data taper.
    uniform=o['support'][None]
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
