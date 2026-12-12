"""Full-bout standing tracks on the same camera frames, moving crop, and patch seeds."""

from study_paths import TRACKING_CACHE

import argparse
from fcntl import LOCK_EX, LOCK_NB, flock
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

from motion import FEET, INDEX
from shared.inputs import PARTS, RUN, STORAGE, torso_size
from shared.tracking import centers, seed
from tracker_benchmark.tracker_pilot import cotracker, deltas, load_model, upstream
from walking_reconstruction.tracking import CHUNK, SIZE, estimate

OUT = TRACKING_CACHE / 'stage_9/results'
TRACKERS = ['lk','cotracker','alltracker']
SITES = [sid for sid in PARTS if sid not in FEET.values()]


def lk(frames, xy, origins, width):
    scale = SIZE/width
    coords = (xy[0]-origins[0])*scale
    p,vec = centers(coords)
    p[[INDEX[s] for s in FEET.values()]] = np.nan
    images = [cv2.cvtColor(im,cv2.COLOR_RGB2GRAY) for im in frames]
    span = np.nan_to_num(torso_size(xy[:1])[0]*scale,nan=100.)
    points,groups = seed(images[0],p,vec,span,np.empty((0,2)))
    if len(points)<4:
        return np.full((len(frames),len(PARTS),2),np.nan)
    pos = np.empty((len(frames),len(points),2),np.float32)
    pos[0] = points
    vis = np.ones(pos.shape[:2],bool)
    args = dict(winSize=(17,17),maxLevel=2,criteria=(3,16,.02))
    for t in range(1,len(frames)):
        moved,ok,err = cv2.calcOpticalFlowPyrLK(images[t-1],images[t],pos[t-1],None,**args)
        back,rev,_ = cv2.calcOpticalFlowPyrLK(images[t],images[t-1],moved,None,**args)
        pos[t] = moved
        vis[t] = vis[t-1] & ok.ravel().astype(bool) & rev.ravel().astype(bool) & (err.ravel()<27) & (np.linalg.norm(back-pos[t-1],axis=1)<.7) & (moved>=0).all(1) & (moved<SIZE).all(1)
    return deltas(pos,vis,groups)/scale+np.diff(origins,axis=0,prepend=origins[:1])[:,None]


def track(row, path, model, dense, device, sites=SITES, background_root=RUN):
    with np.load(background_root/'tracks'/(row.view_id+'.npz')) as f:
        xy,t,fs = f['xy'],f['times'],float(f['fps'])
    stride = max(1,round(fs/10))
    idx = np.arange(0,len(t),stride)
    coords = xy[idx]
    visible = np.isfinite(coords).all(2)
    span = np.nanmedian(torso_size(coords))
    # Standing pose is fixed. Use the full anatomical extent to include hands and shanks.
    points = coords[visible]
    low,high = np.percentile(points,[.5,99.5],axis=0)
    width = int(np.clip(max((high-low).max()*1.19,3.45*span),128,3000))
    origin = np.rint((high+low-width)/2)
    origins = np.broadcast_to(origin,(len(idx),2))
    transform = np.column_stack([np.eye(2),-origin])*(SIZE/width)
    cap = cv2.VideoCapture(row.source_video,cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])
    cap.set(cv2.CAP_PROP_POS_FRAMES,round((t[0]-row.camera_offset_s)*fs))
    tracks = {m:np.full((len(idx),len(PARTS),2),np.nan,np.float32) for m in (TRACKERS if model is not None else ['alltracker'])}
    frames = []
    start = 0
    try:
        for j in range(len(idx)):
            ok,frame = cap.read()
            if not ok:
                raise OSError(f'Missing frame {idx[j]} in {row.view_id}')
            crop = cv2.warpAffine(frame,transform,(SIZE,SIZE))
            frames.append(cv2.cvtColor(crop,cv2.COLOR_BGR2RGB))
            if j+1<len(idx):
                for _ in range(stride-1):
                    cap.grab()
            if len(frames)<CHUNK and j+1<len(idx):
                continue
            if j-start>=2:
                sl = slice(start,j+1)
                estimates = estimate(frames,coords[sl],origins[sl],width,sites,model,dense,device)
                if model is not None:
                    estimates['lk'] = lk(frames,coords[sl],origins[sl],width)
                for m,value in estimates.items():
                    tracks[m][start+1:j+1]=value[1:]
            frames,start = frames[-1:],j
    finally:
        cap.release()
    temp = path.with_suffix('.tmp.npz')
    np.savez_compressed(temp,times=t[idx],indices=idx,fps=fs/stride,view_id=row.view_id,**tracks)
    temp.replace(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--reverse',action='store_true')
    args = p.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    directory = OUT/'standing_tracks'
    directory.mkdir(parents=True,exist_ok=True)
    model = cotracker(upstream,args.device)
    dense = load_model(STORAGE/'upstream/alltracker',STORAGE/'upstream/checkpoints/alltracker.pth',args.device)
    ready = pd.read_csv(RUN/'manifest.csv').query("task=='sway' and status=='ready'")
    for scope in ['development','evaluation']:
        rows = list(ready[ready.scope.eq(scope)].itertuples())
        for row in rows[::-1] if args.reverse else rows:
            path = directory/(row.view_id+'.npz')
            if path.exists():
                continue
            with path.with_suffix('.lock').open('a') as lock:
                try:
                    flock(lock,LOCK_EX|LOCK_NB)
                except BlockingIOError:
                    continue
                if not path.exists():
                    track(row,path,model,dense,args.device)
                    print(row.view_id,flush=True)


if __name__=='__main__':
    main()
