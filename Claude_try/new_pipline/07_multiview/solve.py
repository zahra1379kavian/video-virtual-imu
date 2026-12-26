"""Velocity-only multiview Stage A. Call with PIPE_BRANCH=recorder."""
import sys
from pathlib import Path
import numpy as np,pandas as pd,torch
from concurrent.futures import ProcessPoolExecutor
import vimu
from clocks import accepted
from observe import observation,BRANCH,bands,filt
from refine_a import read,world,weights,taper,MODELS
from build import delta_imu
from common import ROOT,save,plt,colors
assert BRANCH=='recorder'
H=Path(__file__).resolve().parent
S=ROOT/'05_simulation'
D=S/'multi/private'
P=H/'private'
if 'pilot' in sys.argv:
    P=P/'pilot'
    D=D/'pilot'
def system(views,beta,pos,R,fs):
    n=views[0]['normal']
    b=bands(pos,fs)
    project=lambda n: n[:,:,None]*n[:,None,:]
    depth=project(n)
    w,a=weights(views[0],beta)
    I=np.eye(3)
    A=np.broadcast_to(I,(*w.shape,3,3)).copy()
    rhs=-a[...,None]*np.einsum('tij,btsj->btsi',depth,b)
    supported=[]
    info=np.zeros((len(pos),15,3,3))
    for view in views:
        assert np.max(np.abs(np.einsum('btsi,ti->bts',view['plane'],view['normal'])))<1.e-5
        plane=I-project(view['normal'])
        raw=weights(view,beta)[0]
        weight=taper(raw,fs)
        precision=weight/np.maximum(1.-weight,1.e-9)
        A+=precision[...,None,None]*plane[None,:,None]
        rhs+=precision[...,None]*view['plane']
        usable=view['support']>.5
        supported.append(usable)
        info+=usable[...,None,None]*plane[:,None]
    d=np.linalg.solve(A,rhs[...,None])[...,0]
    assert np.isfinite(d).all()
    val,U=np.linalg.eigh(A)
    assert val.min()>.999
    Q=(U/np.sqrt(val)[...,None,:])@U.swapaxes(-2,-1)
    # Sensor-wise decomposition of the whitened precision into three positive terms.
    QR=Q@R[None]
    prior=np.sum(QR**2,axis=-2)
    atten=a[...,None]*np.einsum('ti,btsij->btsj',n,QR)**2
    shares=np.stack([prior-atten,1.-prior,atten],axis=-1)
    assert shares.min()>-1e-5
    covered=supported[0]&(np.sum(supported,axis=0)>=2)&(np.linalg.eigvalsh(info)[:,:,0]>=.08)
    flags=np.argmax(shares,-1).transpose(0,2,1,3).astype('u1')
    return filt(d.sum(0),fs,6).swapaxes(0,1),flags,covered.T
def one(job):
    cid,extras=job
    c=vimu.load(cid)
    base=read(cid)
    if not base['support'].any():return [dict(clip_id=cid,mode='no_primary',eligible=len(extras),extra=0)]
    views=[]
    for cam,strict in extras:
        x=observation(cid,c,cam)
        if x is not None and x['support'].any():
            if not all(np.isfinite(z).all() for z in x.values()): raise ValueError('nonfinite additional view')
            views.append((cam,strict,x))
    if not views:return [dict(clip_id=cid,mode='no_additional_fit',eligible=len(extras),extra=0)]
    with np.load(MODELS/'all.npz') as f: beta,M=f['beta'],f['mount']
    pos=c['body_pos'].astype(float).swapaxes(0,1)
    fs=float(c['fs'])
    R=world(c)@M[None]
    single,flags,_=system([base],beta,pos,R,fs)
    with np.load(ROOT/'04_stage_a/recorder/private'/f'{cid}.npz') as d:
        np.testing.assert_allclose(single,d['correction_m'],rtol=1.e-5,atol=1.e-6)
        assert (flags!=d['flags']).mean()<1.e-5
    with np.load(S/'recorder/private/stage'/f'{cid}.npz') as f:
        gyr,quat=f['gyr'],f['quat']
        single_acc=((c['body_acc'].astype(float)+delta_imu(c,single))@M).astype('f')
        np.testing.assert_allclose(f['acc'],single_acc,rtol=1.e-5,atol=1.e-5)
    result=[]
    previous=None
    for mode in ('loose','strict'):
        active=[x for cam,strict,x in views if strict or mode=='loose']
        if not active:continue
        if previous is None or len(active)!=len(views):
            change,flags,covered=system([base,*active],beta,pos,R,fs)
            a=((c['body_acc'].astype(float)+delta_imu(c,change))@M).astype('f')
            assert np.isfinite(a).all()
            previous=True
        np.savez(D/mode/f'{cid}.npz',acc=a,gyr=gyr,quat=quat)
        np.savez_compressed(P/mode/f'{cid}.npz',covered=covered,flags=flags,gyro_flag=0,
            correction_m=change.astype('f'),cameras=[cam for cam,strict,_ in views if strict or mode=='loose'])
        result.append(dict(clip_id=cid,mode=mode,eligible=sum(strict or mode=='loose' for _,strict in extras),extra=len(active),lumbar=covered[0].mean(),trunk=covered[:3].mean(),arm=covered[9:].mean(),
            change_mm=1000*np.sqrt(np.mean((change-single)**2))))
    return result
def jobs():
    inv=pd.read_csv(ROOT/'02b_recorder/private/inventory.csv')
    cat=vimu.catalog('evaluation')
    retained=accepted(False)
    approved=set(zip(retained.subject,retained.task,retained.body_camera,retained.camera))
    primary=accepted(True)
    loose=set(zip(primary.subject,primary.task,primary.body_camera,primary.camera))
    assert approved.issubset(loose) and len(approved)==394 and len(loose)==416
    groups={cid:rows for cid,rows in inv[~inv.main].groupby('clip_id')}
    for row in cat.itertuples():
        if row.clip_id not in groups:continue
        assert all(r.clock=='study' or (row.subject,row.task,row.camera,r.camera) in loose for r in groups[row.clip_id].itertuples())
        yield row.clip_id,[(r.camera,r.clock=='study' or (row.subject,row.task,row.camera,r.camera) in approved) for r in groups[row.clip_id].itertuples()]
if __name__=='__main__':
    torch.set_num_threads(1)
    for mode in ['strict','loose']:
        for p in (D,P): (p/mode).mkdir(parents=True,exist_ok=True)
    todo=list(jobs())
    if 'pilot' in sys.argv:
        present=set(x.stem for x in (ROOT/'02b_recorder/private/tracks').glob('*.npz'))
        todo=[(cid,extra) for cid,extra in todo if any(f'{cid}__{cam}' in present for cam,_ in extra)][:10]
    else:
        inv=pd.read_csv(ROOT/'02b_recorder/private/inventory.csv')
        log=pd.read_csv(ROOT/'02b_recorder/private/other.csv')
        assert len(log)==(~inv.main).sum() and log.outcome.notna().all()
        assert not log.duplicated(['clip_id','camera']).any()
        assert set(log.outcome)<=set(['tracked','cached','no proven source','no registered mesh','no flow','truncated','no torso','short pose'])
    rows=[]
    with ProcessPoolExecutor(12) as pool:
        for i,x in enumerate(pool.map(one,todo)):
            rows.extend(x)
            if i%100==0:print(i,len(rows),flush=True)
    df=pd.DataFrame(rows).merge(vimu.catalog()[['clip_id','task','subject']],on='clip_id')
    df.to_csv(P/('pilot.csv' if 'pilot' in sys.argv else 'views.csv'),index=False)
    print(df.groupby(['mode','task'])[['trunk','arm','change_mm']].median())
