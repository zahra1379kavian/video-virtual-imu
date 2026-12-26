"""Recompute LK on recorder pixels. Save raw point-level errors and robust, mesh-gated segment fits.
The model sees no task, participant identifier or worn samples. Reseeds every fifth frame."""
import os,sys,ctypes,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import numpy as np,pandas as pd,torch,cv2,h5py,av
import vimu,tracks,keypoints as kp,resim
from sensor_reconstruction.track_fusion.tracking.shared import tracking as base
from sensor_reconstruction.track_fusion.tracking.shared.inputs import torso_size
from scipy.interpolate import CubicSpline
sys.path.insert(0,str(Path(os.environ['VIRTUAL_IMU_VENDOR'])/'GVHMR'))
from hmr4d.utils.body_model.smplx_lite import SmplxLite
P=Path(__file__).resolve().parent/'private'
STORE=Path(os.environ['VIRTUAL_IMU_STUDY_STORE'])
def init():
    global model,labels,faces,raster
    assert list(base.PARTS)==vimu.SITES
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    model=SmplxLite(model_path=STORE/'checkpoints/body_models/smplx/SMPLX_NEUTRAL.npz').eval()
    joints=model.lbs_weights.argmax(1).numpy()
    label=[0,3,4,0,5,6,0,7,8,1,7,8,1,1,1,2,9,10,11,12,13,14]+[2]*3+[13]*15+[14]*15
    labels=np.asarray(label,np.int32)[joints]
    faces=np.ascontiguousarray(model.faces,np.int32)
    raster=ctypes.CDLL(str(P/'raster.so')).raster
    I,V=ctypes.c_int,ctypes.c_void_p
    raster.argtypes=[I,I,V,V,V,I,I,V]
    raster.restype=None
def render(pts):
    # Source pixel grid restricted to the bounding rectangle of the mesh.
    assert pts.shape==(len(labels),3) and np.isfinite(pts).all()
    lo=np.maximum(np.floor(pts[:,:2].min(0)),0).astype(int)
    hi=np.minimum(np.ceil(pts[:,:2].max(0)+1),[2688,1520]).astype(int)
    w,h=np.maximum(hi-lo,1)
    p=np.ascontiguousarray(pts-np.r_[lo,0],np.float32)
    a=np.zeros((h,w),'u1')
    raster(len(faces),len(p),faces.ctypes.data,p.ctypes.data,labels.ctypes.data,w,h,a.ctypes.data)
    return lo,a
def mesh(c,ts,xy,offset):
    if not resim.has_motion(c): return None
    world=c['body_pos'].transpose(1,0,2).astype(float)
    t=c['video_t']
    uv=kp.site_points(xy)
    x=CubicSpline(t,world)(np.clip(ts,t[0],t[-1]))
    cam=kp.camera_axes(x,uv,30,1.5,.25)
    if cam is None: return None
    scale,axes=cam
    proj=np.einsum('tki,tsi->tsk',axes,x)*scale[:,None,None]
    origin=np.ma.median(np.ma.masked_invalid(uv-proj),axis=1).filled(np.nan)
    fit=np.linalg.norm(proj+origin[:,None,:]-uv,axis=2)
    indices=np.arange(0,len(ts),2)
    # Recovered clips sometimes retain the source-camera time axis. Verify via the cached pelvis.
    root=(c['mot_translation']+c['mot_rest'][0])@resim.WORLD_FROM_SMPL.T
    target=c['body_joints'][:,0]
    def score(delay):
        tt=c['mot_times']+delay
        if tt[0]>t[0]+.04 or tt[-1]<t[-1]-.04: return np.inf
        return np.median(np.linalg.norm(CubicSpline(tt,root)(t)-target,axis=1))
    delay=min([0.,offset],key=score)
    if score(delay)>.05: return None
    mt=c['mot_times']+delay
    idx=np.searchsorted(mt,ts[indices]).clip(1,len(mt)-1)
    idx-=abs(mt[idx-1]-ts[indices])<abs(mt[idx]-ts[indices])
    def tensor(a): return torch.tensor(np.asarray(a).copy(),dtype=torch.float32)
    with torch.no_grad():
        rot=tensor(c['mot_rotations'][idx])
        b=tensor(c['mot_betas'].reshape(-1,10).mean(0)).expand(len(idx),10)
        vertices=model(body_pose=rot[:,1:].reshape(-1,63),betas=b,global_orient=rot[:,0],transl=tensor(c['mot_translation'][idx])).numpy()
    v=vertices@resim.WORLD_FROM_SMPL.T
    R=np.concatenate((axes,np.cross(axes[:,0],axes[:,1])[:,None,:]),1)
    points=v@R[indices].swapaxes(1,2)
    points[:,:,:2]=points[:,:,:2]*scale[indices,None,None]+origin[indices,None]
    return points,np.nanmedian(fit),np.ma.median(np.ma.masked_invalid(fit),axis=1).filled(np.inf)
def robust(p,q,center):
    # Cauchy IRLS similarity, centered on site rather than feature centroid.
    p=p-center
    q=q-center
    w=np.ones(len(p))
    for _ in range(4):
        w=w/w.sum()
        a,b=w@p,w@q
        x,y=p-a,q-b
        den=w@np.sum(x*x,axis=1)
        if den<9: return None
        u=(w@np.sum(x*y,axis=1))/den
        v=(w@(x[:,0]*y[:,1]-x[:,1]*y[:,0]))/den
        R=np.array([[u,-v],[v,u]])
        d=b-R@a
        residual=np.linalg.norm(q-p@R.T-d,axis=1)
        w=1/(1+(residual/(2.5*np.median(residual)+.025))**2)
    return np.r_[d,np.arctan2(v,u),np.hypot(u,v)-1],residual
def flow(prev,frame,p,move):
    lo=np.maximum(np.floor(np.minimum(p,p+move).min(0)).astype(int)-44,0)
    hi=np.minimum(np.ceil(np.maximum(p,p+move).max(0)).astype(int)+45,frame.shape[::-1])
    region=np.s_[lo[1]:hi[1],lo[0]:hi[0]]
    a=(p-lo).astype('f')
    options=dict(winSize=(17,17),maxLevel=2,criteria=(3,20,.005),flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
    q,f,e=cv2.calcOpticalFlowPyrLK(prev[region],frame[region],a,a+move.astype('f'),**options)
    back,b,_=cv2.calcOpticalFlowPyrLK(frame[region],prev[region],q,None,**(options|dict(flags=0)))
    valid=(f[:,0]>0)&(b[:,0]>0)
    err=np.where(valid,e[:,0],np.nan)
    fb=np.where(valid,np.linalg.norm(back-a,axis=1),np.nan)
    return q+lo,valid,err,fb
def frames(r):
    with av.open(r.file) as src:
        st=src.streams.video[0]
        st.thread_count=1
        t0=r.first+r.origin-r.offset
        src.seek(max(0,int((t0+r.start-1)/st.time_base)),stream=st)
        for frame in src.decode(video=0):
            if frame.time is None: continue
            t=frame.time-t0
            if t<r.start-.12: continue
            if t>r.end+.12: break
            assert (frame.width,frame.height)==(2688,1520)
            yield t,frame.to_ndarray(format='gray')
def one(r):
    dest=P/'tracks'/f'{r.clip_id}__{r.camera}.npz'
    if dest.exists(): return 'cached'
    if r.status!='auto_verified_clip_source' or not r.exists or not np.isfinite(r.first+r.origin): return 'no proven source'
    assert Path(r.file).suffix.lower() in ('.avi','.dav','.mp4') and 'preprocessed' not in Path(r.file).parts
    c=vimu.load(r.clip_id)
    # Native pose clock (frame 0 of the task cut).
    ts,xy=base.pose(r.pose)
    ts+=r.offset
    k=(ts>=r.start-.2)&(ts<=r.end+.2)
    ts,xy=ts[k],xy[k]
    if len(ts)<30: return 'short pose'
    body=mesh(c,ts,xy,r.body_offset)
    if body is None: return 'no registered mesh'
    verts,registration,misfit=body
    rejected=0
    bg=base.choose_background(xy[::5],2688,1520)
    trunk=np.nanmedian(torso_size(xy))
    if not np.isfinite(trunk): return 'no torso'
    prev=None
    points=np.empty((0,2))
    record=[]
    raw=[]
    times=[]
    starts=0
    for t,image in frames(r):
        if times and t<=times[-1]: continue
        i=np.argmin(abs(ts-t))
        origin,v=base.centers(xy[i])
        if abs(ts[i]-t)>.024: origin[:]=np.nan
        centers=np.vstack([origin,bg])
        if times and t-times[-1]>.051: points=np.empty((0,2))
        delta=np.full((18,8),np.nan)
        if len(points):
            shift=np.nan_to_num(centers[ids]-old[ids]).clip(-80,80)
            q=np.empty_like(points)
            flags=np.zeros(len(q),bool)
            err=np.full(len(q),np.nan)
            fb=err.copy()
            for sel in [ids<15,ids==15,ids==16,ids==17]:
                if sel.any(): q[sel],flags[sel],err[sel],fb[sel]=flow(prev,image,points[sel],shift[sel])
            keep=flags&(fb<=.7)&(err<27)&(q>=0).all(1)&(q<[2688,1520]).all(1)
            res=np.full(len(q),np.nan)
            for j in np.unique(ids):
                z=keep&(ids==j)
                delta[j,4:6]=z.sum(),(ids==j).sum()
                if z.sum()>=4 and np.isfinite(old[j]).all():
                    fit=robust(points[z],q[z],old[j])
                    if fit is not None:
                        delta[j,:4],res[z]=fit
                        delta[j,6:]=np.sqrt(np.mean(res[z]**2)),np.median(fb[z])
            raw.append(np.column_stack([np.full(len(q),len(times)),ids,points,q,flags,keep,err,fb,res]).astype('f'))
            points,ids=q[keep],ids[keep]
        if len(times)%5==0 or not len(points):
            p,g=base.seed(image,origin,v,trunk,bg)
            h=np.searchsorted(ts[::2],t).clip(1,len(verts)-1)
            frac=np.clip((t-ts[2*h-2])/(ts[2*h]-ts[2*h-2]),0,1)
            surface=verts[h-1]*(1-frac)+verts[h]*frac
            if np.isfinite(surface).all() and abs(ts[i]-t)<=.024 and misfit[i]<=.25*trunk:
                lo,mask=render(surface)
                x,y=(np.rint(p).astype(int)-lo).T
                ok=(x>=0)&(y>=0)&(x<mask.shape[1])&(y<mask.shape[0])
                inside=ok.copy()
                ok[inside]=mask[y[inside],x[inside]]==np.where(g[inside]>=15,0,g[inside]+1)
                ok[~inside]=g[~inside]>=15
                starts+=int((g<15).sum())
                points,ids=p[ok],g[ok]
            else: points,ids=p[g>=15],g[g>=15]; rejected+=1
        prev,old=image,centers
        record.append(delta)
        times.append(t)
    if not raw or len(times)<30: return 'no flow'
    if times[0]>r.start+.1 or times[-1]<r.end-.1: return 'truncated'
    tmp=dest.with_suffix('.tmp.npz')
    ix=np.abs(ts[:,None]-times).argmin(0)
    seen=xy[ix].copy()
    seen[abs(ts[ix]-times)>.024]=np.nan
    np.savez(tmp,times=times,xy=seen,rejected=rejected,trunk=trunk,
             fits=np.asarray(record,'f'),points=np.concatenate(raw),registration=registration,seed_candidates=starts)
    tmp.replace(dest)
    return 'tracked'
def worker(r):
    try: return one(r)
    except Exception as e: return type(e).__name__+' '+str(e)[:200]
if __name__=='__main__':
    (P/'tracks').mkdir(exist_ok=True)
    df=pd.read_csv(P/'inventory.csv')
    df['body_offset']=df.clip_id.map(df[df.main].set_index('clip_id').offset)
    if sys.argv[1]=='pilot': df=df[df.main].groupby(['task','timebase']).head(1)
    elif sys.argv[1]=='main': df=df[df.main]
    elif sys.argv[1]=='other': df=df[~df.main]
    elif sys.argv[1]=='later': df=df[~df.main].iloc[1950:].copy()
    with ProcessPoolExecutor(int(sys.argv[2]),initializer=init) as pool:
        results=[]
        for i,s in enumerate(pool.map(worker,
              [__import__('types').SimpleNamespace(**x) for x in df.to_dict('records')])):
            results.append(s)
            if i%25==0: print(i,pd.Series(results).value_counts().head().to_dict(),flush=True)
    df['outcome']=results
    df.to_csv(P/(sys.argv[1]+'.csv'),index=False)
    print(df.outcome.value_counts())
