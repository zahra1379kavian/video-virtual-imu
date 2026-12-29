"""Single-person VIDIMU front end using the study's RTMDet-m and RTMW-L checkpoints."""
import sys, time, traceback
from paths import WORK, ids
import numpy as np
import torch
import cv2
from mmcv.transforms import Compose
from mmengine.dataset import pseudo_collate
from mmengine.registry import DefaultScope
from run_pose_pipeline import (decoded_frames, init_detector_model, package_config, POSE_CONFIG,
    init_pose_model, POSE_CHECKPOINT, register_mmpose_modules, person_detections)
from pose_quality import quality_flags, clean_keypoints

def one(c,det,pose,transform,output):
    path=WORK/'inputs'/c/'input.mp4'
    times, images = zip(*[(t,img) for _,t,img in decoded_frames(path)])
    pts=np.array(times)-times[0]
    assert np.all(np.diff(pts)>0)
    n=len(images)
    # Fixed camera, one subject. Track the prominent person at 6 Hz and interpolate the boxes only.
    keep=np.unique(np.r_[np.arange(0,n,5),n-1])
    boxes=[]; scores=[]
    for start in range(0,len(keep),16):
        batch=[images[i] for i in keep[start:start+16]]
        with DefaultScope.overwrite_default_scope('mmdet'):
            if not hasattr(det,'vidimu_pipeline'):
                cfg=det.cfg.test_dataloader.dataset.pipeline.copy()
                cfg[0]=dict(type='mmdet.LoadImageFromNDArray')
                det.vidimu_pipeline=Compose(cfg)
            result=det.test_step(pseudo_collate([det.vidimu_pipeline(dict(img=img,img_id=i)) for i,img in enumerate(batch)]))
        for item in result:
            cand=person_detections(item)
            if not len(cand):
                boxes.append([np.nan]*4);scores.append(0);continue
            area=(cand[:,2]-cand[:,0])*(cand[:,3]-cand[:,1])
            best=cand[np.argmax(np.sqrt(area)*cand[:,4])]
            boxes.append(best[:4]); scores.append(float(best[4]))
    good=np.array(scores)>.15
    if not good.any(): raise ValueError('No person')
    rects=np.stack([np.interp(pts,pts[keep[good]],v[good]) for v in np.array(boxes).T],1).astype('f')
    xy=[]; conf=[]
    with DefaultScope.overwrite_default_scope("mmpose"):
        for start in range(0,n,32):
            inp=[transform(dict(img=im,bbox=bb[None],bbox_score=np.ones(1,dtype=np.float32),**pose.dataset_meta))
                 for im,bb in zip(images[start:start+32],rects[start:start+32])]
            preds=pose.test_step(pseudo_collate(inp))
            for pred in preds:
                xy.append(pred.pred_instances.keypoints[0])
                conf.append(pred.pred_instances.keypoint_scores[0])
    xy,conf=np.asarray(xy),np.asarray(conf)
    names=[pose.dataset_meta['keypoint_id2name'][i] for i in range(xy.shape[1])]
    h,w=images[0].shape[:2]
    flags=quality_flags(xy,conf,rects,w,h,names,.30)
    clean,inter=clean_keypoints(xy,pts,np.zeros(n,dtype=int),flags)
    with output.with_suffix('.tmp').open('wb') as f:
        np.savez_compressed(f,pts=pts,boxes=rects,det_frame=keep,det_score=scores,xy=xy,conf=conf,
                            clean=clean,inter=inter,names=names)
    output.with_suffix('.tmp').replace(output)
    print(c,n,round(pts[-1],2),'det',round(good.mean(),3),'pose',round(np.isfinite(clean[:,:17,0]).mean(),3),flush=True)

if __name__=='__main__':
    torch.set_num_threads(1);cv2.setNumThreads(1)
    det=init_detector_model(package_config('mmdet','configs/rtmdet/rtmdet_m_8xb32-300e_coco.py'),'cuda:0',640)
    register_mmpose_modules()
    pose=init_pose_model(str(package_config('mmpose',POSE_CONFIG)),str(POSE_CHECKPOINT),device='cuda:0')
    pose.test_cfg['flip_test']=False
    transform=Compose(pose.cfg.test_dataloader.dataset.pipeline)
    dest=WORK/'pose';dest.mkdir(exist_ok=True)
    with torch.inference_mode():
        for c in ids()[int(sys.argv[1])::int(sys.argv[2])]:
            out=dest/(c+'.npz')
            if out.exists():continue
            tick=time.time()
            try:
                one(c,det,pose,transform,out)
                print('done',c,round(time.time()-tick,1),flush=True)
            except Exception:
                print('FAILED',c,flush=True);traceback.print_exc()
                if not list(dest.glob('*.npz')):raise
