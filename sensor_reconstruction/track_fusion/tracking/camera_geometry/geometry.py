"""Estimate a fixed, metric camera rig for each participant session from synchronized moving joints."""

from study_paths import TRACKING_CACHE

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from motion import POSE_2D, POSE_3D
from shared.inputs import RUN, catalog, pose

OUT = TRACKING_CACHE / 'stage_6_7/results'
BONES = [(0,1),(0,2),(1,3),(2,4),(3,5),(6,8),(7,9),(8,10),(9,11),(6,7)]


def intrinsics(path):
    cap = cv2.VideoCapture(str(path),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])
    w,h = cap.get(3),cap.get(4)
    cap.release()
    if min(w,h)<=0:
        raise OSError(path)
    f = np.hypot(w,h)
    return np.array([[f,0,w/2],[0,f,h/2],[0,0,1.]])


def transform(rotation, translation):
    out = np.eye(4)
    out[:3,:3],out[:3,3] = rotation,translation.ravel()
    return out


def pair_pose(samples, lengths, ka, kb):
    a,b,held = [np.concatenate([s[i] for s in samples]) for i in range(3)]
    good = np.isfinite(a).all(2)&np.isfinite(b).all(2)
    aa = (a-ka[:2,2])/ka[0,0]
    bb = (b-kb[:2,2])/kb[0,0]
    train = good & ~held[:,None]
    test = good & held[:,None]
    if train.any(1).sum()<12 or test.any(1).sum()<3:
        return None
    x,y = aa[train],bb[train]
    e,mask = cv2.findEssentialMat(x,y,np.eye(3),method=cv2.RANSAC,prob=.999,threshold=3./ka[0,0],maxIters=1700)
    if e is None or e.shape!=(3,3):
        return None
    n,r,t,_ = cv2.recoverPose(e,x,y,np.eye(3),mask=mask)
    if n<40:
        return None
    def reconstruct(valid):
        p = cv2.triangulatePoints(np.eye(3,4),np.column_stack([r,t]),aa[valid].T,bb[valid].T)
        xyz = np.full((*valid.shape,3),np.nan)
        z = (p[:3]/p[3]).T
        keep = (z[:,2]>.05)&((z@r.T+t.ravel())[:,2]>.05)&np.isfinite(z).all(1)
        xyz[valid] = np.where(keep[:,None],z,np.nan)
        return xyz
    xyz = reconstruct(train)
    lengths3 = np.stack([np.linalg.norm(xyz[:,u]-xyz[:,v],axis=1) for u,v in BONES],axis=1)
    use = np.isfinite(lengths3)&(lengths3>1e-5)
    if use.sum()<40:
        return None
    metric = np.median(np.broadcast_to(lengths,lengths3.shape)[use]/lengths3[use])
    xt,yt = aa[test],bb[test]
    xa,xb = [np.column_stack([v,np.ones(len(v))]) for v in (xt,yt)]
    la,lb = xb@e,xa@e.T
    denom = np.sqrt((la[:,:2]**2).sum(1)+(lb[:,:2]**2).sum(1)).clip(1e-12)
    err = np.abs((xb*lb).sum(1))/denom*np.sqrt(ka[0,0]*kb[0,0])
    xyz = reconstruct(test)*metric
    discrepancy = np.stack([abs(np.linalg.norm(xyz[:,u]-xyz[:,v],axis=1)-lengths[i]) for i,(u,v) in enumerate(BONES)],axis=1)
    if not np.isfinite(discrepancy).any():
        return None
    return dict(matrix=transform(r,t*metric).tolist(),train_points=int(train.sum()),test_points=int(test.sum()),inlier_fraction=n/len(x),median_epipolar_px=float(np.median(err)),median_bone_error_m=float(np.nanmedian(discrepancy)),positive_depth=float(np.isfinite(xyz).all(2).sum()/test.sum()),baseline_m=metric)


def session(job):
    subject,rows,clips = job
    cv2.setNumThreads(1)
    cv2.setRNGSeed(62026)
    sample = clips[0]
    with np.load(Path(sample['clip'])/'simulation/kinematics.npz') as kin:
        body = kin['joints'][:,POSE_3D]
    height = sample['height_m']/sample['mesh_height_m'] if np.isfinite(sample['height_m']*sample['mesh_height_m']) else 1.
    lengths = np.array([np.median(np.linalg.norm(body[:,u]-body[:,v],axis=1))*height for u,v in BONES])
    frames = pd.DataFrame(rows)
    ks = {v.camera:intrinsics(v.source_video) for v in frames.drop_duplicates('camera').itertuples()}
    pairs = {}
    for _,trial in frames[frames.task.ne('sway')].drop_duplicates(['camera','source_video']).groupby(['task','condition']):
        observed = {}
        for v in trial.itertuples():
            t,xy = pose(v.pose)
            observed[v.camera] = (t+v.camera_offset_s,xy[:,POSE_2D])
        for a,b in combinations(sorted(observed),2):
            ta,xa = observed[a]
            tb,xb = observed[b]
            times = np.arange(max(ta[0],tb[0]),min(ta[-1],tb[-1]),.18)
            if len(times)>420:
                times = times[np.linspace(0,len(times)-1,420).astype(int)]
            if len(times)<5:
                continue
            aligned = []
            for t,xy in [(ta,xa),(tb,xb)]:
                idx = np.searchsorted(t,times).clip(1,len(t)-1)
                idx -= abs(t[idx-1]-times)<abs(t[idx]-times)
                points = xy[idx].copy()
                points[abs(t[idx]-times)>.045] = np.nan
                aligned.append(points)
            held = (np.floor(times).astype(int)%5)==0
            pairs.setdefault((a,b),[]).append((*aligned,held))
    edges = []
    for (a,b),samples in pairs.items():
        fit = pair_pose(samples,lengths,ks[a],ks[b])
        if fit:
            accepted = fit['median_epipolar_px']<=8 and fit['median_bone_error_m']<=.10 and fit['positive_depth']>=.75 and fit['inlier_fraction']>=.28 and .15<fit['baseline_m']<15
            edges.append(dict(a=a,b=b,accepted=bool(accepted),**fit))
    trusted = sorted([e for e in edges if e['accepted']],key=lambda e:e['median_epipolar_px']+30*e['median_bone_error_m'])
    # Each connected component has its own explicitly identified origin and scale.
    cameras = {}
    remaining = set(ks)
    while remaining:
        counts = {c:sum(c in [e['a'],e['b']] for e in trusted) for c in sorted(remaining)}
        anchor = max(counts,key=counts.get)
        poses = {anchor:np.eye(4)}
        while True:
            next_edge = next((e for e in trusted if (e['a'] in poses)!=(e['b'] in poses)),None)
            if next_edge is None:
                break
            a,b = next_edge['a'],next_edge['b']
            h = np.array(next_edge['matrix'])
            if a in poses:
                poses[b] = h@poses[a]
            else:
                poses[a] = np.linalg.inv(h)@poses[b]
        for camera,h in poses.items():
            cameras[camera] = dict(anchor=anchor,component_size=len(poses),K=ks[camera].tolist(),world_to_camera=h.tolist(),center_m=np.linalg.inv(h)[:3,3].tolist())
        remaining -= poses.keys()
    return subject,dict(cameras=cameras,edges=edges)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=6)
    args = parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    manifest = pd.read_csv(RUN/'manifest.csv').query("status in ['ready','insufficient_torso_visibility']")
    clips = catalog()
    jobs = [(sid,v.to_dict('records'),clips[clips.subject.eq(sid)].to_dict('records')) for sid,v in manifest.groupby('subject')]
    with ProcessPoolExecutor(args.workers) as pool:
        result = dict(pool.map(session,jobs))
    temp = OUT/'camera_rigs.tmp'
    temp.write_text(json.dumps(result,indent=2)+'\n')
    temp.replace(OUT/'camera_rigs.json')
    pd.DataFrame([{'subject':s}|{k:v for k,v in edge.items() if k!='matrix'} for s,rig in result.items() for edge in rig['edges']]).to_csv(OUT/'camera_pairs.csv',index=False)
    print('sessions',len(result),'accepted pairs',sum(e['accepted'] for rig in result.values() for e in rig['edges']),flush=True)


if __name__=='__main__':
    main()
