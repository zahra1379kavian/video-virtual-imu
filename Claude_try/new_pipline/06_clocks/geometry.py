"""T6 two-view check on development data. Estimated rigs only. No fitted realignment."""
import os,sys,json
from pathlib import Path
import numpy as np,pandas as pd,torch,h5py,av,cv2
import vimu
from common import ROOT,save,plt,colors
H=Path(__file__).resolve().parent
P=H/'private'
RIG=Path(os.environ['VIRTUAL_IMU_TRACKING_CACHE'])/'stage_6_7/results'
V=Path(os.environ['VIRTUAL_IMU_VENDOR'])/'GVHMR'
sys.path.insert(0,str(V))
from sensor_reconstruction.baselines.gvhmr_wimusim.pipeline.pilot import person_boxes
def jobs():
    rigs=json.loads((RIG/'camera_rigs.json').read_text())
    src=pd.read_csv(ROOT/'02b_recorder/private/inventory.csv')
    selected=[]
    for row in vimu.catalog('development').itertuples():
        group=src[src.clip_id==row.clip_id]
        a=next(group[group.main].itertuples())
        cameras=rigs[row.subject]['cameras']
        if a.camera not in cameras or not a.exists: continue
        base=cameras[a.camera]
        for b in group[(~group.main)&group.exists].itertuples():
            if b.camera not in cameras or b.status!='auto_verified_clip_source':continue
            cam=cameras[b.camera]
            if cam['anchor']!=base['anchor']: continue
            folder=Path(row.clip)
            # Prepared study timestamps belong to the source-camera pose grid.
            with np.load(folder/'timing.npz') as f:
                raw=f['model_timestamps']
            t=raw+a.offset
            if max(t[0]-b.start,b.end-t[-1])>.05:continue
            with h5py.File(b.pose) as f:
                ts=f['timestamps'][:]+b.offset
                ix=np.abs(ts[:,None]-t).argmin(0)
                lo,hi=min(ix),max(ix)+1
                xy=f['keypoints/clean_xy'][lo:hi,:23][ix-lo]
                ids=f['track_id'][lo:hi][ix-lo]
            ok=(ids>=0)&(abs(ts[ix]-t)<.024)&(np.isfinite(xy).all(2).sum(1)>=15)&(t>=b.start)&(t<=b.end)
            ok[1:]&=ids[1:]==ids[:-1]
            sl=vimu.longest(ok)
            n=sl.stop-sl.start
            if n<96:continue
            j=sl.start+(n-min(n,150))//2
            use=slice(j,j+min(150,n))
            selected.append((row,b,base,cam,t[use],person_boxes(xy[use]),use,a,(ts[ix]-t)[use]))
    # First accepted second view per development person and reference/second camera pair.
    keep={}
    for x in selected:
        r,b=x[:2]
        keep.setdefault((r.subject,r.camera,b.camera),x)
    return list(keep.values())
def crop(r,t,boxes):
    from hmr4d.utils.preproc.vitfeat_extractor import get_batch
    from hmr4d.utils.geo.hmr_cam import get_bbx_xys_from_xyxy
    bb=get_bbx_xys_from_xyxy(torch.as_tensor(boxes,dtype=torch.float32))
    anchor=r.first+r.origin-r.offset
    with av.open(r.file) as video:
        s=video.streams.video[0]
        s.thread_count=1
        video.seek(max(0,int((anchor+t[0]-.4)/s.time_base)),stream=s)
        frames=[]; times=[]
        for frame in video.decode(video=0):
            if frame.time is None:continue
            a=frame.time-anchor
            if a<t[0]-.08:continue
            if a>t[-1]+.08:break
            assert (frame.width,frame.height)==(2688,1520)
            frames.append(cv2.resize(frame.to_ndarray(format='rgb24'),(1344,760)))
            times.append(a)
    sel=abs(np.asarray(times)[:,None]-t).argmin(0)
    lag=np.asarray(times)[sel]-t
    if np.max(abs(lag))>.024: raise ValueError('recorder frame gap')
    imgs,_=get_batch(np.asarray(frames)[sel],bb*.5,img_ds=1.,path_type='np')
    return imgs,bb,lag
def networks():
    import hydra
    from hmr4d.configs import register_store_gvhmr
    from hmr4d.model.gvhmr.gvhmr_pl_demo import DemoPL
    from hmr4d.utils.preproc import Extractor,VitPoseExtractor
    from hmr4d.utils.body_model.smplx_lite import SmplxLiteCoco17
    register_store_gvhmr()
    with hydra.initialize_config_module(version_base='1.3',config_module='hmr4d.configs'):
        cfg=hydra.compose(config_name='demo',overrides=['static_cam=True','video_name=pilot'])
    model=hydra.utils.instantiate(cfg.model,_recursive_=False)
    model.load_pretrained_model(cfg.ckpt_path)
    return VitPoseExtractor(False),Extractor(False),model.eval().cuda(),SmplxLiteCoco17(model_path=V/'inputs/checkpoints/body_models/smplx/SMPLX_NEUTRAL.npz')
@torch.no_grad()
def test(job,nets):
    from hmr4d.utils.geo_transform import compute_cam_angvel
    from hmr4d.utils.net_utils import detach_to_cpu
    row,b,base,cam,t,boxes,sl,main,boxlag=job
    pose,ext,model,body=nets
    def predict(src,model_cam,box):
        x,bb,lag=crop(src,t,box)
        def batches(fn):return torch.cat([fn(x[i:i+4],bb[i:i+4]) for i in range(0,len(x),4)])
        k=torch.tensor(model_cam['K'],dtype=torch.float32).repeat(len(t),1,1)
        inp=dict(length=torch.tensor(len(t)),bbx_xys=bb,kp2d=batches(pose.extract),K_fullimg=k,
            cam_angvel=compute_cam_angvel(torch.eye(3).repeat(len(t),1,1)),f_imgseq=batches(ext.extract_video_features))
        return detach_to_cpu(model.predict(inp,static_cam=True)),lag
    with np.load(Path(row.clip)/'timing.npz') as inp:
        original=inp['bbx_xyxy'][sl]
    a,lag0=predict(main,base,original)
    pred,lag=predict(b,cam,boxes)
    def room(data,camera,ix):
        m=data['smpl_params_incam']
        joints=body(**{key:m[key][ix] for key in ('body_pose','betas','transl','global_orient')}).numpy()
        M=np.asarray(camera['world_to_camera'])
        np.testing.assert_allclose(M[:3,:3].T@M[:3,:3],np.eye(3),atol=1e-5)
        return (joints-M[:3,3])@M[:3,:3]
    first,second=room(a,base,slice(None)),room(pred,cam,slice(None))
    assert first.shape==second.shape==(len(t),17,3)
    err=np.linalg.norm(first-second,axis=-1)
    centred=first-second
    centred-=centred[:,11:13].mean(1,keepdims=True)
    assert np.isfinite(err).all()
    np.savez(P/f'{row.clip_id}__{b.camera}.npz',times=t,lag=lag,primary_lag=lag0,pose_lag=boxlag,first=first,second=second,
             **{k:v.numpy() for k,v in pred['smpl_params_global'].items()})
    from scipy.signal import butter,sosfiltfilt
    def speed(x):
        return np.gradient(sosfiltfilt(butter(2,3,fs=30,output='sos'),x,axis=0),axis=0)*30.
    dv=np.linalg.norm(speed(first)-speed(second),axis=-1)
    return dict(velocity_m_s=np.median(dv),relative_ms=1000*abs(lag-lag0).max(),task=row.task,subject=row.subject,clip_id=row.clip_id,main=row.camera,other=b.camera,n=len(t),
        sampling_ms=1000*abs(lag).max(),room_m=np.median(err),centred_m=np.median(np.linalg.norm(centred,axis=-1)),within=(err<=.05).mean())
if __name__=='__main__':
    torch.set_num_threads(1); cv2.setNumThreads(1)
    P.mkdir(exist_ok=True); os.chdir(V)
    group=jobs()
    print('candidate pairs',len(group),flush=True)
    if 'list' in sys.argv:
        print([(j[0].camera,j[1].camera,len(j[4])) for j in group]); sys.exit()
    nets=networks()
    results=[]
    for j in group:
        try: results.append(test(j,nets))
        except ValueError as e:
            if str(e)!='recorder frame gap':raise
            print(e);continue
        print(results[-1],flush=True)
    d=pd.DataFrame(results)
    d.to_csv(P/'pairs.csv',index=False)
    x=d.groupby('subject')[['room_m','centred_m','within','sampling_ms','velocity_m_s','relative_ms']].median()
    x.to_csv(P/'people.csv')
    d.groupby(['main','other','task'])[['room_m','centred_m','velocity_m_s','relative_ms']].median().to_csv(H/'pairs.csv')
    x.agg(['count','min','median','max']).to_csv(H/'geometry.csv')
    fig,ax=plt.subplots(figsize=(6,3.6),layout='constrained')
    ax.scatter(d.centred_m*100,d.room_m*100,color=colors[0])
    ax.axhline(5,ls=':',c=colors[1])
    ax.set(xlabel='Hip-centred joint distance (cm)',ylabel='Room joint distance (cm)')
    save(fig,H/'geometry.png')
