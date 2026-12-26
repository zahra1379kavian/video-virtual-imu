"""Exact incremental WIMUSim with identical fixed orientations, placement and gravity.
Using the linear difference cancels gravity and preserves the archived nominal response.
WIMUSim returns gyro independently of position. Retain the archived gyro verbatim before mount."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor
import torch
from wimusim.utils import simulate_imu
from scipy.spatial.transform import Rotation
import vimu
from refine_a import mixing_error,refine,flags,read,MODELS
from fit import dd
from common import ROOT,save,plt,colors
from observe import BRANCH
H=Path(__file__).resolve().parent/BRANCH
P=H/'private'
NAMES=['cal','atten','uniform','stage']
def delta_imu(c,d):
    p=torch.tensor(d.copy(),dtype=torch.float64)
    q=torch.tensor(c['body_quat'],dtype=torch.float64)
    q=q/torch.linalg.vector_norm(q,dim=-1,keepdim=True)
    z=torch.zeros(3,dtype=p.dtype)
    a,_=simulate_imu(p,q,z,z,torch.zeros_like(p),torch.zeros_like(p),z,ts=1/float(c['fs']))
    return a.numpy()
def run(c,cid,model,keep=False):
    with np.load(MODELS/f'{model}.npz') as f: M,beta=f['mount'],f['beta']
    o=read(cid)
    changes,w,a=refine(c,o,beta)
    gyr=(c['body_gyr']@M).astype('f')
    q=Rotation.from_quat(c['body_quat'][...,[1,2,3,0]].reshape(-1,4))
    mount=Rotation.from_matrix(np.repeat(M,len(c['t']),axis=0))
    quat=(q*mount).as_quat().reshape(15,-1,4)[...,[3,0,1,2]].astype('f')
    acc=c['body_acc'].astype(float)
    results={}
    for name in NAMES:
        diff=delta_imu(c,changes[name]) if name!='cal' else 0
        if name=='stage':
            # Independent world second derivative + inverse rotation
            expected=q.inv().apply(dd(changes[name].swapaxes(0,1),float(c['fs'])).swapaxes(0,1).reshape(-1,3))
            np.testing.assert_allclose(expected,diff.reshape(-1,3),rtol=1e-7,atol=1e-7)
        x=((acc+diff)@M).astype('f')
        assert np.isfinite(x).all() and np.isfinite(gyr).all()
        results[name]=dict(acc=x,gyr=gyr,quat=quat)
    if keep:
        # Code 0 body, 1 track, 2 attenuated. Gyroscope always 0.
        np.savez_compressed(ROOT/'04_stage_a'/BRANCH/'private'/f'{cid}.npz',correction_m=changes['stage'].astype('f'),
            mixing=mixing_error(o,w,float(c['fs'])),
            track_fraction=w.astype('f'),depth_attenuation=a.astype('f'),flags=flags(c,M,o,w,a),gyro_flag=0)
    return results
def one(row):
    cid=row['clip_id']
    c=vimu.load(cid)
    results=run(c,cid,'all',True)
    for name,d in results.items():
        np.savez(P/name/f'{cid}.npz',**d)
    out={'clip_id':cid,'task':row['task'],'subject':row['subject']}
    with np.load(ROOT/'04_stage_a'/BRANCH/'private'/f'{cid}.npz') as f:
        out['mixing'],out['plane_change']=f['mixing']
        for i in range(3): out['flag'+str(i)]=np.mean(f['flags']==i)
    for name,d in results.items():
        out[name]=float(np.sqrt(np.mean((d['acc']-results['cal']['acc'])**2)))
        np.testing.assert_array_equal(d['gyr'],results['cal']['gyr'])
        np.testing.assert_array_equal(d['quat'],results['cal']['quat'])
    return out
if __name__=='__main__':
    torch.set_num_threads(1)
    for d in [ROOT/'04_stage_a'/BRANCH/'private',*[P/name for name in NAMES]]: d.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(8) as pool: notes=pd.DataFrame(pool.map(one,vimu.catalog().to_dict('records')))
    notes.to_csv(P/'sim.csv',index=False)
    out=notes.groupby(['task','subject'])[NAMES].median().groupby('task').mean()
    notes.groupby(['task','subject'])[['mixing','plane_change','flag0','flag1','flag2']].median().groupby('task').mean().to_csv(H/'diagnostics.csv')
    print(out)
    out.to_csv(H/'change_rms.csv')
    fig,ax=plt.subplots(figsize=(8,3.4),layout='constrained')
    out.drop(columns='cal').plot.bar(ax=ax,color=colors[:3],rot=0)
    ax.set(ylabel='Acceleration change RMS (m/s²)',xlabel='')
    ax.set_xticklabels(['Chair rise','Standing','TUG','Turn','Walk'])
    save(fig,H/'simulation.png')
