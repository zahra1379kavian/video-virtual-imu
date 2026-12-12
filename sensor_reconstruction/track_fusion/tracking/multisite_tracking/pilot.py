"""Five-person development comparison of the additional tracking models listed in Section 7.3."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import cv2
import numpy as np
import pandas as pd
import torch

from motion import FEET, INDEX, TRUNK, interp
from shared.background import view_data
from shared.evaluation import CLIP_KEYS, extract_features, feature_rows, load_pair, signal_scores
from shared.inputs import PARTS, RUN, STORAGE, catalog, torso_size
from shared.scoreboard import shared_validity
from shared.tracking import centers, seed
from tracker_benchmark.tracker_pilot import cotracker, deltas, load_model, upstream
from walking_reconstruction.tracking import SIZE, crop_geometry, estimate
from walking_reconstruction.walking import accelerations, observations, sensor_parts, view_geometry, walking_basis
from multisite_tracking.experiment import OUT, TRACKERS, WALK
from multisite_tracking.tracking import lk
from simulate_track_imu import variant

CACHE = STORAGE/'tmp/stage9_pilot'
PILOT = OUT/'five_person_pilot'
MODELS = [*TRACKERS,'anthrotap','tapnextpp']


def trials():
    rows = catalog().query("cohort=='development' and task=='walk'").sort_values(['subject','paired_start_s']).drop_duplicates('subject')
    ready = pd.read_csv(RUN/'manifest.csv').query("status=='ready' and camera=='ch5'")
    return [(r,SimpleNamespace(**ready[ready.clip_id.eq(r['clip_id'])].iloc[0].to_dict())) for r in rows.to_dict('records')]


def load(name, device):
    if name=='tapnextpp':
        sys.path.insert(0,str(CACHE/'tapnet'))
        from tapnet.tapnextpp.votsp2026.model import TAPNextPP
        return TAPNextPP.from_checkpoint(CACHE/'tapnextpp_512.ckpt',device=device,input_resolution=512)
    if name=='anthrotap':
        sys.path.insert(0,str(CACHE/'AnthroTAP/locotrack_pytorch'))
        from models.locotrack_model import LocoTrack
        net = LocoTrack(model_size='base')
        state = torch.load(CACHE/'anthro.ckpt',map_location='cpu',weights_only=True)['state_dict']
        net.load_state_dict({k.removeprefix('model.'):v for k,v in state.items()})
        return net.to(device).eval()
    return cotracker(upstream,device),load_model(STORAGE/'upstream/alltracker',STORAGE/'upstream/checkpoints/alltracker.pth',device)


def decode(r, v):
    with np.load(RUN/'tracks'/(v.view_id+'.npz')) as f:
        xy,t,fs = f['xy'],f['times'],float(f['fps'])
    step = max(1,round(fs/15))
    idx = np.arange(0,len(t),step)
    with np.load(Path(r['clip'])/'simulation/kinematics.npz') as kin:
        joints = interp(t[idx],kin['times'],kin['joints'])
    pivot,width = crop_geometry(xy[idx],joints)[0]
    origin = np.rint(pivot-width/2)
    cap = cv2.VideoCapture(v.source_video,cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])
    cap.set(cv2.CAP_PROP_POS_FRAMES,round((t[0]-v.camera_offset_s)*fs))
    frames = []
    try:
        for pos in origin:
            ok,img = cap.read()
            if not ok:
                raise OSError(v.view_id)
            transform = np.column_stack([np.eye(2),-pos])*(512/width)
            frames.append(cv2.cvtColor(cv2.warpAffine(img,transform,(512,512)),cv2.COLOR_BGR2RGB))
            for _ in range(step-1):
                cap.grab()
    finally:
        cap.release()
    return frames,xy[idx],t[idx],idx,origin,width,fs/step


def chunk(frames, xy, origin, width, name, model, device):
    small = [cv2.resize(f,(SIZE,SIZE),interpolation=cv2.INTER_AREA) for f in frames]
    if name=='comparison':
        result = estimate(small,xy,origin,width,TRUNK,*model,device)
        result['lk'] = lk_trunk(small,xy,origin,width)
        return result
    scale = SIZE/width
    p,vec = centers((xy[0]-origin[0])*scale)
    p[[INDEX[s] for s in PARTS if s not in TRUNK]]=np.nan
    points,groups = seed(cv2.cvtColor(small[0],cv2.COLOR_RGB2GRAY),p,vec,np.nan_to_num(torso_size(xy[:1])[0]*scale,nan=100.),np.empty((0,2)))
    if len(points)<4:
        return {}
    with torch.inference_mode():
        if name=='tapnextpp':
            state = None
            pos,visible = [],[]
            for f in frames:
                q,seen,state = model.track_frame(cv2.cvtColor(f,cv2.COLOR_RGB2BGR),points.astype(np.float32)*(512/SIZE) if state is None else None,state=state)
                pos.append(q*(SIZE/512))
                visible.append(np.asarray(seen).reshape(-1))
            pos,visible = np.array(pos),np.array(visible)
        else:
            pixels = np.stack([cv2.resize(f,(256,256),interpolation=cv2.INTER_AREA) for f in frames])
            video = torch.from_numpy(pixels).float().to(device)[None]/127.5-1
            q = np.column_stack([np.zeros(len(points)),points[:,::-1]*(256/SIZE)]).astype(np.float32)
            est = model(video,torch.from_numpy(q).to(device)[None],query_chunk_size=16)
            pos = est['tracks'][0].transpose(0,1).cpu().numpy()*(SIZE/256)
            prob = (1-est['occlusion'].sigmoid())*(1-est['expected_dist'].sigmoid())
            visible = (prob[0].transpose(0,1)>.5).cpu().numpy()
    return {name:deltas(pos,visible,groups)/scale+np.diff(origin,axis=0,prepend=origin[:1])[:,None]}


def lk_trunk(frames,xy,origin,width):
    # Setting limb keypoints to missing keeps the comparison seeds on the three requested sites.
    points = xy.copy()
    points[:,[7,8,9,10,13,14,15,16,17,18,19,20,21,22]]=np.nan
    return lk(frames,points,origin,width)


def track(name, device):
    model = load(name,device)
    for r,v in trials():
        dest = PILOT/(r['clip_id']+'_'+name+'.npz')
        frames,xy,t,idx,origin,width,fs = decode(r,v)
        support = {m:np.full((len(t),len(PARTS),2),np.nan) for m in (TRACKERS if name=='comparison' else [name])}
        for start in range(0,len(t)-1,23):
            sl = slice(start,min(start+24,len(t)))
            if len(frames[sl])<3:
                continue
            out = chunk(frames[sl],xy[sl],origin[sl],width,name,model,device)
            for m,a in out.items():
                support[m][start+1:sl.stop] = a[1:]
        np.savez_compressed(dest,times=t,indices=idx,fps=fs,**support)
        print(r['subject'],name,len(t),flush=True)
    if name!='comparison':
        repo,weight = ('tapnet','tapnextpp_512.ckpt') if name=='tapnextpp' else ('AnthroTAP','anthro.ckpt')
        digest = sha256()
        with (CACHE/weight).open('rb') as f:
            for block in iter(lambda:f.read(8*1024**2),b''):
                digest.update(block)
        receipt = dict(repo=repo,revision=subprocess.check_output(['git','-C',str(CACHE/repo),'rev-parse','HEAD'],text=True).strip(),weight=weight,sha256=digest.hexdigest(),device=device)
        (PILOT/(name+'_receipt.json')).write_text(json.dumps(receipt,indent=2)+'\n')


def score():
    signals,features,coverage = [],[],[]
    folds = json.loads((WALK/'settings.json').read_text())['folds']
    for r,v in trials():
        meta = {k:r[k] for k in CLIP_KEYS}
        real,base = load_pair(r)
        with np.load(Path(r['clip'])/'simulation/kinematics.npz') as f:
            kin = {k:f[k] for k in ['times','joints',*[s+'_position' for s in TRUNK]]}
        view = view_data(r,[v],RUN)[0]
        for name in ['comparison','anthrotap','tapnextpp']:
            with np.load(PILOT/(r['clip_id']+'_'+name+'.npz')) as f:
                idx = f['indices']
                np.testing.assert_array_equal(view['t'][idx],f['times'])
                bg = np.cumsum(np.nan_to_num(view['background']),axis=0)[idx]
                for m in TRACKERS if name=='comparison' else [name]:
                    view[m] = f[m]-np.diff(bg,axis=0,prepend=bg[:1])[:,None]
                rate = float(f['fps'])
        view.update(t=view['t'][idx],xy=view['xy'][idx],fs=rate)
        view['geometry']=view_geometry(r,view,kin)
        axes = walking_basis(base)
        methods = dict(real=real,baseline=base)
        for m in MODELS:
            corr,_ = observations([view],kin,base,axes,m)
            parts = sensor_parts(base,axes,corr)
            changes = accelerations(parts,'tracks',folds[r['subject']]['gains']['control'])
            methods[m] = variant(base,changes)
            for sid in TRUNK:
                coverage.append(meta|dict(tracker=m,sensor=sid,pixel_fraction=np.isfinite(view[m][:,INDEX[sid]]).all(1).mean(),native_update_fraction=corr[sid][2].mean()))
        paired = shared_validity(methods)
        truth = paired.pop('real')
        signals.extend(signal_scores(meta,truth,paired))
        with TemporaryDirectory() as tmp:
            for m,trial in {'real':truth,**paired}.items():
                vals,_ = extract_features(trial,Path(tmp)/m)
                features.append(feature_rows(vals,meta,m))
    pd.DataFrame(signals).to_csv(PILOT/'signals.csv',index=False)
    pd.concat(features).to_csv(PILOT/'features.csv',index=False)
    pd.DataFrame(coverage).to_csv(PILOT/'coverage.csv',index=False)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('method',choices=['tapnextpp','anthrotap','comparison','score'])
    p.add_argument('--device',default='cuda:0')
    args = p.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    PILOT.mkdir(exist_ok=True)
    if args.method=='score':
        score()
    else:
        track(args.method,args.device)
