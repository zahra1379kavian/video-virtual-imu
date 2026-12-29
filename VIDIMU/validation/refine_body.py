"""HTD-Refine static SMPL-X settings from 01b_body/refine.py, no study catalogue dependency."""
import hashlib
import os
import sys
import time
import traceback
from types import SimpleNamespace
from paths import WORK, HTD, ids
import numpy as np
import torch
sys.path[:0]=[str(HTD/'pkg'),str(HTD/'HTD')]
from scripts import demo_pvanet as pva, demo_optimization as opt
from utils.gvhmr import load_gvhmr_result

def one(c,model,dest):
    dest.mkdir(parents=True,exist_ok=True)
    video=WORK/'inputs'/c/'input.mp4'
    folder=WORK/'gvhmr'/c
    motion=load_gvhmr_result(folder/'hmr4d_results.pt')
    boxes=torch.load(folder/'inputs.pt',map_location='cpu')['bbx_xys']
    K=motion['K_fullimg']
    n=len(boxes)
    assert len(motion['pred_smpl_params_global']['transl'])==n and K.shape==(n,3,3)
    path=dest/'pva.pt'
    if not path.exists():
        sample,_=pva._load_direct_sample(dict(video_path=str(video),bbx_xys=boxes,K_fullimg=K),torch.device('cuda'),False)
        assert sample['imgs'].size(1)==n
        with torch.inference_mode():
            xy,_,conf,v,a,*_=pva.run_pvanet_inference(model,sample,120,30,False)
        torch.save(pva.to_cpu_tree(dict(image_keypoints=xy,keypoint_confidence=conf,camera_velocities=v,camera_accelerations=a)),dest/'pva.tmp')
        (dest/'pva.tmp').replace(path)
        del sample,xy,conf,v,a
    print('PVA complete',c,n,round(torch.cuda.max_memory_allocated()/1e9,2),flush=True)
    aligned=opt.align_inputs(motion,opt.load_pva_targets(path),video,True,None,None)
    np.testing.assert_array_equal(aligned['frame_indices'],np.arange(n))
    args=SimpleNamespace(video=str(video),static_cam=True,source='gvhmr',overwrite=True,run_optimization=True,vel_thr=None)
    result=opt.run_optimization(aligned,args,dest,'smplx',torch.device('cuda'))
    assert all(x.isfinite().all() for x in result['smpl_params_global_optimized'].values())
    (dest/'done').write_text(str(n))

if __name__=='__main__':
    torch.set_num_threads(1);torch.manual_seed(2026)
    weights=HTD/'weights/pvanet.pt'
    with weights.open('rb') as f:
        h=hashlib.sha256()
        for part in iter(lambda:f.read(1048576),b''):h.update(part)
    assert h.hexdigest()=='a6e5f95a287a45dc1e4944fe7381e7d0c5fe02d4009c5794b09717077a4e1a26'
    model=pva.load_full_model(weights,device='cuda')
    clips=ids()[int(sys.argv[1])::int(sys.argv[2])]
    completed=0
    for c in clips:
        dest=WORK/'htd'/c
        if (dest/'done').exists(): continue
        # The optimizer retains CUDA allocations across trials. Reload only between
        # completed trials so the original FP32 settings fit on a 24 GiB card.
        if completed>=44:
            print('Reloading refinement worker between trials',flush=True)
            os.execv(sys.executable,[sys.executable,'-u',*sys.argv])
        while not (WORK/'gvhmr'/c/'hmr4d_results.pt').exists():
            if (WORK/'body.done').exists():break
            time.sleep(2)
        tic=time.monotonic()
        try:
            torch.cuda.reset_peak_memory_stats()
            one(c,model,dest)
            completed+=1
            print('done',c,round(time.monotonic()-tic,2),'GB',round(torch.cuda.max_memory_allocated()/1e9,2),flush=True)
        except Exception:
            traceback.print_exc()
            print('FAILED',c,flush=True)
            if not list((WORK/'htd').glob('*/done')):raise
        torch.cuda.empty_cache()
