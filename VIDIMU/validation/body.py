"""Run the frozen HMR2 / GVHMR static-camera path on RTMW poses and original RGB frames."""
import os
import sys
import time
import traceback
import av
import cv2
import hydra
import numpy as np
import torch
from scipy.interpolate import interp1d
from scipy.ndimage import median_filter
from paths import VENDOR, WORK, ids
os.chdir(VENDOR/'GVHMR')
sys.path.insert(0,str(VENDOR/'GVHMR'))
from hmr4d.configs import register_store_gvhmr
from hmr4d.model.gvhmr.gvhmr_pl_demo import DemoPL
from hmr4d.network.hmr2.utils.preproc import IMAGE_MEAN, IMAGE_STD, crop_and_resize
from hmr4d.utils.geo.hmr_cam import estimate_K, get_bbx_xys_from_xyxy
from hmr4d.utils.geo_transform import compute_cam_angvel
from hmr4d.utils.preproc import Extractor

def load():
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    register_store_gvhmr()
    with hydra.initialize_config_module(version_base='1.3',config_module='hmr4d.configs'):
        cfg=hydra.compose(config_name='demo',overrides=['static_cam=True','video_name=vidimu'])
    model=hydra.utils.instantiate(cfg.model,_recursive_=False)
    model.load_pretrained_model(cfg.ckpt_path)
    return model.eval().cuda(), Extractor(tqdm_leave=False)

@torch.inference_mode()
def estimate(c,model,appearance,dest):
    with np.load(WORK/'pose'/(c+'.npz')) as f:
        xy=f['clean'][:,:23]; pts=f['pts']
    # The authors' BodyTrack rows and the IMU alignment use one frame per 1/30 s,
    # including files tagged with a different playback rate. Keep one-to-one indexing.
    n=len(pts)
    grid=np.arange(n)/30
    valid=np.isfinite(xy).all(axis=2)
    good=(valid[:,[5,6,11,12]].sum(1)>=2)&valid[:,13:17].any(1)&(valid[:,:17].sum(1)>=6)
    observed=np.flatnonzero(good)
    if not len(observed): raise ValueError('No usable RTMW poses')
    nearest=observed[np.searchsorted(observed,np.arange(n)).clip(0,len(observed)-1)]
    prev=observed[(np.searchsorted(observed,np.arange(n))-1).clip(0,len(observed)-1)]
    nearest=np.where(np.abs(prev-np.arange(n))<np.abs(nearest-np.arange(n)),prev,nearest)
    pts23=xy[nearest]
    lo,hi=np.nanmin(pts23,axis=1),np.nanmax(pts23,axis=1)
    xyxy=torch.tensor(np.column_stack([lo,hi])).float()
    boxes=torch.from_numpy(median_filter(get_bbx_xys_from_xyxy(xyxy).numpy(),size=(3,1)))
    coords=pts23[:,:17]
    finite=np.isfinite(coords).all(2)&(abs(grid[nearest]-grid)[:,None]<.11)
    kp=torch.tensor(np.dstack([np.nan_to_num(coords),finite]),dtype=torch.float32)
    stride=1 if c[4:7] in ('A01','A02','A03') else 3
    sampled=np.unique(np.r_[np.arange(0,n,stride),n-1])
    features=[]; crops=[]
    with av.open(str(WORK/'inputs'/c/'input.mp4')) as video:
        stream=video.streams.video[0]; stream.thread_count=2
        width,height=stream.width,stream.height
        for i,frame in enumerate(video.decode(stream)):
            if i!=sampled[len(features)*32+len(crops)]:continue
            patch,_=crop_and_resize(frame.to_ndarray(format='rgb24'),boxes[i,:2].numpy(),float(boxes[i,2]),256,enlarge_ratio=1.0)
            crops.append(patch)
            if len(crops)==32 or i==n-1:
                batch=(torch.from_numpy(np.stack(crops))/255.-IMAGE_MEAN)/IMAGE_STD
                features.append(appearance.extract_video_features(batch.permute(0,3,1,2),None).float())
                crops=[]
        assert i+1==n
    emb=interp1d(sampled,torch.cat(features).numpy(),axis=0)(np.arange(n)).astype('float32')
    K=estimate_K(width,height).repeat(n,1,1)
    data=dict(length=torch.tensor(n),bbx_xys=boxes,kp2d=kp,K_fullimg=K,
              cam_angvel=compute_cam_angvel(torch.eye(3).repeat(n,1,1)),f_imgseq=torch.from_numpy(emb))
    pred=model.predict(data,static_cam=True)
    keep={k:{a:b.detach().cpu() for a,b in pred[k].items()} for k in ('smpl_params_global','smpl_params_incam')}
    keep['K_fullimg']=K
    assert all(torch.isfinite(v).all() for v in keep['smpl_params_global'].values())
    dest.mkdir(parents=True,exist_ok=True)
    torch.save(dict(**data,bbx_xyxy=xyxy,source_pts=pts,good=good,sampled=sampled),dest/'inputs.pt')
    torch.save(keep,dest/'body.tmp')
    (dest/'body.tmp').replace(dest/'hmr4d_results.pt')
    return n, good.mean(), len(sampled)

if __name__=='__main__':
    model,appearance=load()
    for c in ids()[int(sys.argv[1])::int(sys.argv[2])]:
        d=WORK/'gvhmr'/c
        if (d/'hmr4d_results.pt').exists():continue
        while not (WORK/'pose'/(c+'.npz')).exists():
            if (WORK/'pose.done').exists():break
            time.sleep(2)
        tic=time.monotonic()
        try:
            n,g,k=estimate(c,model,appearance,d)
            print('done',c,n,round(g,3),k,round(time.monotonic()-tic,1),flush=True)
        except Exception:
            print('FAILED',c,flush=True);traceback.print_exc()
            if not list((WORK/'gvhmr').glob('*/hmr4d_results.pt')):raise
