"""Video-only predictions for all 15 project sites. Never read worn measurements here."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from tempfile import NamedTemporaryFile
from types import SimpleNamespace
import cv2
import h5py
import numpy as np
import pandas as pd
import torch
from hmr4d.utils.body_model.smplx_lite import SmplxLite
from sensor_reconstruction import virtual_imu as sim
from shared import tracking
import quiet
import tracks
import vimu
from paths import VENDOR, WORK, ids

RATE = 50
MODEL = 'htd_quiet_dn'

@lru_cache(None)
def neutral():
    torch.set_num_threads(1)
    return SmplxLite(model_path=str(VENDOR/'GVHMR/inputs/checkpoints/body_models/smplx/SMPLX_NEUTRAL.npz'))

def track(c):
    """Run the single-view LK branch only when the pose-based stance gate opens."""
    video = str(WORK/'inputs'/c/'input.mp4')
    cap = cv2.VideoCapture(video)
    fps, height = cap.get(cv2.CAP_PROP_FPS), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    cap.release()
    with np.load(WORK/'pose'/(c+'.npz')) as z:
        xy = z['clean'][:, :23]
    n = len(xy)
    view = c+'__ch1'
    dest = WORK/'cache/results'
    (dest/'tracks').mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(suffix='.h5') as f:
        with h5py.File(f.name, 'w') as h:
            h['timestamps'] = np.arange(n)/fps
            h['keypoints/clean_xy'] = xy
            h['track_id'] = np.zeros(n, int)
        row = SimpleNamespace(view_id=view, pose=f.name, source_video=video, camera_offset_s=0.,
                              camera_start_s=0., camera_end_s=n/fps)
        _, state = tracking.track((row, dest))
        if state not in ('cached', 'tracked'):
            raise RuntimeError((view, state))
    path = dest/'tracks'/(view+'.npz')
    with np.load(path) as f:
        data = dict(f)
    assert len(data['times']) == n
    data.update(times=np.arange(n)/30, fps=30.)
    np.savez_compressed(path.with_suffix('.tmp.npz'), **data)
    path.with_suffix('.tmp.npz').replace(path)
    tracks._VIEWS = pd.DataFrame([dict(clip_id=c,camera='ch1',height_px=height,
                                       clock_uncertainty_s=0.,is_main=True)])
    assert tracks.lk_path(view) == path

def signals(p, betas, n):
    body = neutral()
    rest = body.get_skeleton(betas).detach().numpy()[:22].astype(float)
    y = (body.v_template + torch.einsum('vck,k->vc',body.shapedirs,betas))[:,1]
    height = float(y.max()-y.min())
    rotation = torch.cat([p['global_orient'].reshape(n,3),p['body_pose'].reshape(n,63)],1)
    motion = dict(times=np.arange(n)/30, translation=p['transl'].numpy().reshape(n,3).astype(float),
                  rotations=rotation.numpy().reshape(n,22,3).astype(float), rest=rest,
                  parents=body.parents.numpy()[:22].copy(), betas=betas.numpy())
    t, sensor, _, _ = sim.simulate(motion, RATE, 6)
    d = {key:np.stack([sensor[i][field] for i in vimu.SITES]) for key,field in
         zip(('acc','gyr','quat','pos'), ('acceleration','gyroscope','orientation','position'))}
    assert all(np.isfinite(a).all() and a.shape[:2] == (15,len(t)) for a in d.values())
    np.testing.assert_allclose(np.diff(t), 1/RATE, atol=1e-6)
    np.testing.assert_allclose(np.linalg.norm(d['quat'],axis=-1),1,atol=1e-4)
    return d, t, height

@torch.no_grad()
def one(c):
    dest = WORK/'signals'
    if all((dest/m/(c+'.npz')).exists() for m in ['gv',MODEL]):
        return c,'cached'
    gv = torch.load(WORK/'gvhmr'/c/'hmr4d_results.pt',map_location='cpu')['smpl_params_global']
    h = torch.load(WORK/'htd'/c/'opt_results.pt',map_location='cpu')
    p = h['smpl_params_global_optimized']
    betas = gv['betas'].reshape(-1,10).mean(0)
    n = int((WORK/'htd'/c/'done').read_text())
    np.testing.assert_array_equal(h['frame_indices'],np.arange(n))
    np.testing.assert_allclose(p['betas'].reshape(-1,10).mean(0),betas,atol=1e-4)
    for method,param in [('gv',gv),(MODEL,p)]:
        d,t,height = signals(param,betas,n)
        meta = dict(t=t, fs=RATE, sites=vimu.NAMES, ids=vimu.SITES, height_m=height)
        if method == MODEL:
            clip = dict(t=t,video_t=t,body_pos=d['pos'],body_quat=d['quat'],fs=RATE)
            if quiet.gate(clip,height)[1]:
                track(c)
            d['acc'],q,note = quiet.apply(clip,c,height,d['acc'],denoise=True)
            assert np.isfinite(d['acc']).all()
            meta.update(gate=q, **note)
        path = dest/method/(c+'.npz')
        path.parent.mkdir(parents=True,exist_ok=True)
        np.savez(path.with_suffix('.tmp.npz'),**meta,**{key:val.astype('f') for key,val in d.items()})
        path.with_suffix('.tmp.npz').replace(path)
    return c, len(t), height, note

if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers',type=int,default=6)
    parser.add_argument('--ready',action='store_true',help='pilot on completed reconstructions')
    args = parser.parse_args()
    todo = [c for c in ids() if (WORK/'htd'/c/'done').exists()]
    assert args.ready or todo == ids()
    with ProcessPoolExecutor(args.workers) as pool:
        for result in pool.map(one,todo):
            print(*result,flush=True)
