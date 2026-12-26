"""T1b. Run authors' PVA and static-camera optimization with identical boxes and K."""
import sys,hashlib,time,os
from pathlib import Path
from types import SimpleNamespace
import torch,numpy as np
import vimu
P=Path(__file__).resolve().parent/'private'
sys.path[:0]=[str(P/'pkg'),str(P/'HTD')]
from scripts import demo_pvanet as pva,demo_optimization as opt
from utils.gvhmr import load_gvhmr_result
def prepare(r):
    root=Path(r.clip)
    video=root/'input.mp4'
    result=root/'gvhmr/hmr4d_results.pt'
    box=torch.load(root/'gvhmr/preprocess/bbx.pt',map_location='cpu')
    motion=load_gvhmr_result(result)
    K=motion['K_fullimg']
    n=opt.get_video_lwh(video)[0]
    assert len(box['bbx_xys'])==len(motion['pred_smpl_params_global']['transl'])==n
    assert K is not None and K.shape==(n,3,3)
    c=vimu.load(r.clip_id)
    assert len(c['mot_times'])==n and np.allclose(np.diff(c['mot_times']),1/30,atol=1e-5)
    np.testing.assert_allclose(c['mot_translation'],motion['pred_smpl_params_global']['transl'].numpy(),atol=1e-5)
    return video,motion,dict(video_path=str(video),bbx_xys=box['bbx_xys'],K_fullimg=K)
def one(r,model):
    dest=P/'htd'/r.clip_id
    dest.mkdir(parents=True,exist_ok=True)
    video,motion,input_data=prepare(r)
    # Hash inputs for resumption. Only a successful run writes its receipt.
    receipt=dest/'receipt'
    token=hashlib.sha256(Path(__file__).read_bytes()+b''.join(str(x.stat().st_mtime_ns).encode() for x in [video,Path(r.clip)/'gvhmr/hmr4d_results.pt',Path(r.clip)/'gvhmr/preprocess/bbx.pt'])).hexdigest()
    if receipt.exists() and receipt.read_text()==token and (dest/'opt_results.pt').is_file(): return
    path=dest/'pva.pt'
    if True:
        sample,_=pva._load_direct_sample(input_data,torch.device('cuda'),False)
        assert sample['imgs'].size(1)==len(input_data['K_fullimg'])
        with torch.inference_mode():
            xy,_,conf,v,a,*_=pva.run_pvanet_inference(model,sample,120,30,False)
        torch.save(pva.to_cpu_tree(dict(image_keypoints=xy,keypoint_confidence=conf,camera_velocities=v,camera_accelerations=a)),path.with_suffix('.tmp'))
        path.with_suffix('.tmp').replace(path)
        del sample,xy,conf,v,a
    aligned=opt.align_inputs(motion,opt.load_pva_targets(path),video,True,None,None)
    assert np.array_equal(aligned['frame_indices'],np.arange(len(input_data['K_fullimg'])))
    args=SimpleNamespace(video=str(video),static_cam=True,source='gvhmr',overwrite=True,run_optimization=True,vel_thr=None)
    result=opt.run_optimization(aligned,args,dest,'smplx',torch.device('cuda'))
    assert all(x.isfinite().all() for x in result['smpl_params_global_optimized'].values())
    receipt.write_text(token)
if __name__=='__main__':
    jobs=list(vimu.catalog('development').itertuples())
    if sys.argv[1]=='audit':
        for r in jobs: prepare(r)
        print('Frame/time checks passed',len(jobs))
    else:
        weights=P/'weights/pvanet.pt'
        with weights.open('rb') as f:
            h=hashlib.sha256()
            for part in iter(lambda:f.read(1048576),b''): h.update(part)
        assert h.hexdigest()=='a6e5f95a287a45dc1e4944fe7381e7d0c5fe02d4009c5794b09717077a4e1a26'
        torch.manual_seed(2026)
        model=pva.load_full_model(weights,device='cuda')
        for r in jobs[int(sys.argv[1])::int(sys.argv[2])]:
            start=time.monotonic()
            one(r,model)
            print('done',r.clip_id,round(time.monotonic()-start,2),flush=True)
