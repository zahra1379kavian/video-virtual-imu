"""Development-only error models. Task is used only by the fold generator.
Fit a single shared rotation per site using round-two proper Procrustes on
normalized accel and gyro cross moments, pooled across movements."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear
from scipy.spatial.transform import Rotation
import vimu,sync
from observe import bands,P,smooth,filt
from common import plt,save,colors
from observe import BRANCH
H=Path(__file__).resolve().parent/BRANCH
GROUPS=['trunk','arm','leg','foot']
region=np.array([GROUPS.index(x) for x in vimu.GROUP])
def read(cid):
    if not (P/f'{cid}.npz').is_file():
        T=len(vimu.load(cid)['t'])
        return dict(normal=np.zeros((T,3)),support=np.zeros((T,15)),quality=np.zeros((T,15,4)),plane=np.zeros((3,T,15,3)))
    with np.load(P/f'{cid}.npz') as data: return {k:data[k].astype(float) for k in data.files}
def world(c):
    return Rotation.from_quat(c['body_quat'][...,[1,2,3,0]].reshape(-1,4)).as_matrix().reshape(15,-1,3,3).transpose(1,0,2,3)
def aligned(c,cid):
    lag=sync.lag_samples(cid,float(c['fs']))
    def ref(key): return np.roll(c['real_'+key],-lag,axis=1).swapaxes(0,1).astype(float)
    y=np.stack([ref('acc'),ref('gyr')],2)
    ok=(ref('valid')>0)&c['body_valid'].T&np.isfinite(y).all((2,3))
    if lag>0: ok[-lag:]=False
    if lag<0: ok[:-lag]=False
    return y,ok
def moment(cid):
    c=vimu.load(cid)
    y,ok=aligned(c,cid)
    a=np.stack([c['body_acc'],c['body_gyr']],axis=2).swapaxes(0,1)
    M=np.zeros((15,3,3))
    for i in range(15):
        sl=vimu.longest(ok[:,i])
        if sl.stop-sl.start<2.5*c['fs']: continue
        x,y1=[vimu.band(d[sl,i],float(c['fs']),.1,6) for d in [a,y]]
        for u,v in zip(x.transpose(1,0,2),y1.transpose(1,0,2)):
            M[i]+=u.T@v/max(np.linalg.norm(u)*np.linalg.norm(v),1e-12)
    return M
def rotation(M):
    u,sv,vt=np.linalg.svd(M)
    u[:,:,-1]*=np.linalg.det(u@vt)[:,None]
    assert np.all(sv[:,0]>0)
    return u@vt
def dd(x,fs): return np.gradient(np.gradient(x,axis=0),axis=0)*fs**2
def errors(cid,mount):
    c=vimu.load(cid)
    obs=read(cid)
    if not obs['support'].any(): return
    fs=float(c['fs'])
    y,ok=aligned(c,cid)
    y=np.einsum('tsi,sji->tsj',y[:,:,0],mount)
    R=world(c)
    n=obs['normal']
    change=obs['plane']
    pos=c['body_pos'].transpose(1,0,2).astype(float)
    bp=bands(pos,fs)
    # Only training reference uses worn data. Quantify error in world
    # coordinates using the same body orientation for all estimates.
    for i in range(15):
        sl=vimu.longest(ok[:,i])
        if sl.stop-sl.start<2.5*fs: continue
        a=c['body_acc'][i,sl]-y[sl,i]
        err=np.einsum('tij,tj->ti',R[sl,i],a)
        err=bands(filt(err,fs,6),fs)
        support=obs['support'][sl,i]
        q=obs['quality'][sl,i]
        axis=n[sl]
        for k in range(3):
            along=(bp[k,:,i]*n).sum(-1,keepdims=True)*n
            dep=dd(filt(along,fs,6),fs)[sl]
            ch=dd(filt(change[k,:,i],fs,6),fs)[sl]
            d=(err[k]*axis).sum(-1)
            projected=err[k]-axis*d[:,None]
            z=d-(dep*axis).sum(-1)
            tr=err[k]+ch
            tr-=axis*(tr*axis).sum(-1,keepdims=True)
            values=np.column_stack([np.sum(projected**2,axis=1)/2,np.sum(tr**2,axis=1)/2,d*d,z*z,d*(d-z),(d-z)**2,support,q])
            step=round(fs/2)
            for j in range(step//2,len(values)-step-step//2+1,step):
                yield [k,region[i],*values[j:j+step].mean(0)]
def fit(rows,cache):
    # Equal people in mount and error fits, per-clip normalized moments.
    by=rows.groupby('subject')
    mount=rotation(np.mean([np.mean([cache[x] for x in g.clip_id],0) for _,g in by],0))
    records=[]
    for j,(_,g) in enumerate(by):
        for cid in g.clip_id: records.extend([[j,*x] for x in errors(cid,mount)])
    df=pd.DataFrame(records,columns='person band region body track depth zero cross energy support rough speed scale count'.split())
    coeff=[]
    for k in range(3):
        b=df[df.band==k].copy()
        for col in ['body','depth','zero']:
            b[col]=np.log(b[col]+1e-9)
        # Predict absolute MSE with balanced least squares in log units.
        # Each participant contributes the same total weight within the fit.
        sub=b[b.support>.8]
        base=sub.groupby(['person','region'])[['body','depth','zero']].mean().groupby('region').mean().reindex(range(4))
        stats=b.groupby(['person','region'])[['cross','energy']].mean().groupby('region').mean().reindex(range(4))
        depth_share=(stats.cross/stats.energy).clip(0,1) if k else np.zeros(4)
        X=np.column_stack([np.eye(4)[sub.region],sub[['rough','speed','scale','count']]])
        w=1/np.sqrt(sub.groupby('person').person.transform('size').to_numpy())
        assert (X[:,:4].sum(0)>0).all()
        bounds=(np.r_[[ -np.inf]*4,np.zeros(4)],np.inf)
        result=lsq_linear(X*w[:,None],np.log(sub.track.to_numpy()+1e-9)*w,bounds=bounds)
        assert result.success
        coeff.append(np.r_[base.body,result.x,depth_share])
    return mount,np.array(coeff)
if __name__=='__main__':
    H.mkdir(exist_ok=True)
    dev=vimu.catalog('development')
    assert dev.subject.nunique()==5
    cache={cid:moment(cid) for cid in dev.clip_id}
    params=[]
    for hold in [*vimu.TASKS,'all']:
        rows=dev[dev.task.ne(hold)]
        assert hold not in set(rows.task) and rows.subject.nunique()==5
        M,B=fit(rows,cache)
        np.testing.assert_allclose(np.linalg.det(M),1,atol=1e-6)
        assert np.isfinite(B).all()
        np.savez(H/f'{hold}.npz',mount=M,beta=B)
        for i,x in enumerate(B): params.append([hold,i,*x])
        print(hold,len(rows),np.round(B[:,8:12],3))
    pd.DataFrame(params,columns=['held_out','band',*[f'body_{s}' for s in GROUPS],*[f'track_{s}' for s in GROUPS],
                                'rough','speed','scale','count',*[f'atten_{s}' for s in GROUPS]]).to_csv(H/'coefficients.csv',index=False)
    if BRANCH:
        pd.read_csv(H/'coefficients.csv').rename(columns={'rough':'fit_rms','scale':'ambiguity'}).to_csv(H/'coefficients.csv',index=False)
    fig,ax=plt.subplots(1,2,figsize=(9.4,3.6),layout='constrained')
    for i,s in enumerate(GROUPS):
        ax[0].plot(range(3),np.exp(B[:,i]/2),'o-',color=colors[i],label=s)
        ax[1].plot(range(3),B[:,12+i],'o-',color=colors[i])
    for a in ax: a.set_xticks(range(3),['0.1–1','1–3','3–6']); a.set_xlabel('Band (Hz)')
    ax[0].set(ylabel='Body error scale (m/s²)',yscale='log')
    ax[1].set(ylabel='Depth attenuation',ylim=(-.02,1))
    ax[0].legend(ncol=2,fontsize=10)
    save(fig,H/'uncertainty.png')
