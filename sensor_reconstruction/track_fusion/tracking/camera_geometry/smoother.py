"""Fuse anatomical positions and visible patch motion with a constant-acceleration smoother."""

from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
from scipy.linalg import solveh_banded
from scipy.ndimage import gaussian_filter1d
from scipy.sparse import diags
from scipy.spatial.transform import Rotation

from motion import FEET, INDEX, POSE_2D, POSE_3D, THIGHS, TRUNK, integrated, interp, kinematics_values
from simulate_track_imu import gravity
from shared.background import view_data
from shared.evaluation import GRAVITY, band
from shared.inputs import RUN
from walking_reconstruction.walking import on_clock
from camera_geometry.geometry import transform

# (cutoff Hz, relative camera precision, fraction blended into the accepted sensor)
NOISE = {'sway':[(.65,1.,.25),(.95,3.,.4),(1.30,6.,.6)],'sit_to_stand':[(2.,1.,.25),(2.8,3.,.4),(3.6,6.,.6)]}


def projection(points, extrinsic, k):
    camera = points@extrinsic[:3,:3].T+extrinsic[:3,3]
    depth = camera[...,2:].clip(.25)
    normalized = camera[...,:2]/depth
    image = normalized*k[0,0]+k[:2,2]
    jac = k[0,0]*(extrinsic[:2,:3]-normalized[...,None]*extrinsic[2,:3])/depth[...,None]
    return image,jac,camera[...,2]


def register(views, kin, rig, scale):
    fits = {}
    for view in views:
        v = view['row']
        xy = view['xy'][::8,POSE_2D]
        xyz = interp(view['t'][::8],kin['times'],kin['joints'][:,POSE_3D])*scale
        good = np.isfinite(xy).all(2)&np.isfinite(xyz).all(2)
        hold = np.broadcast_to(np.arange(len(xy))[:,None]%4==0,good.shape)
        train,test = good&~hold,good&hold
        k = np.array(rig[v.camera]['K'])
        if train.sum()<24 or test.sum()<6:
            continue
        ok,r,t,inliers = cv2.solvePnPRansac(xyz[train],xy[train],k,None,iterationsCount=150,reprojectionError=max(12.,v.height_px*.055),flags=cv2.SOLVEPNP_EPNP)
        if not ok or inliers is None or len(inliers)<12:
            continue
        intr = inliers.ravel()
        r,t = cv2.solvePnPRefineLM(xyz[train][intr],xy[train][intr],k,None,r,t)
        h = transform(cv2.Rodrigues(r)[0],t)
        fits[v.camera] = (h,xyz[test],xy[test])
    poses = {'local':{},'rig':{}}
    quality = []
    for view in views:
        v = view['row']
        cam = v.camera
        if cam not in fits:
            continue
        local,xyz,xy = fits[cam]
        cal = rig[cam]
        k = np.array(cal['K'])
        candidates = []
        for source,(pose,_,_) in fits.items():
            if rig[source]['anchor']!=cal['anchor']:
                continue
            anchor = np.linalg.inv(np.array(rig[source]['world_to_camera']))@pose
            errors = []
            for other,(_,points,pixels) in fits.items():
                if rig[other]['anchor']==cal['anchor']:
                    predicted,_,z = projection(points,np.array(rig[other]['world_to_camera'])@anchor,np.array(rig[other]['K']))
                    errors.append(np.median(np.linalg.norm(predicted-pixels,axis=1)) if np.median(z)>.4 else 1e6)
            candidates.append((np.mean(errors),source,anchor))
        _,source,anchor = min(candidates,key=lambda item:item[0])
        shared = np.array(cal['world_to_camera'])@anchor
        for method,h in [('local',local),('rig',shared)]:
            predicted,_,z = projection(xyz,h,k)
            error = np.median(np.linalg.norm(predicted-xy,axis=1))
            ok = error<=max(15.,v.height_px*.13) and np.mean(z>.4)>.9
            # Failed rig transfer may still have a validated clip-local projection.
            quality.append(dict(camera=cam,geometry=method,anchor=cal['anchor'],source=(source if method=='rig' else cam),component=cal['component_size'],error_px=error,usable=bool(ok)))
            if ok:
                poses[method][cam]=(h,k)
        if cam not in poses['rig'] and cam in poses['local']:
            poses['rig'][cam]=poses['local'][cam]
    return poses,quality


def inputs(row, base, cameras, rig, sites, side):
    times,fs = base['video_t'],base['fs']
    views = view_data(row,[SimpleNamespace(**c) for c in cameras],RUN)
    with np.load(Path(row['clip'])/'simulation/kinematics.npz') as f:
        kin = {k:f[k] for k in ['times','joints',*[sid+'_position' for sid in sites]]}
    scale = row['height_m']/row['mesh_height_m'] if np.isfinite(row['height_m']*row['mesh_height_m']) else 1.
    poses,quality = register(views,kin,rig,scale)
    result = {}
    standing = row['task']=='sway'
    lower,upper = (.095,1.8) if standing else (.70,4.)
    for sid in sites:
        prior = interp(times,kin['times'],kin[sid+'_position'])*scale
        position = gaussian_filter1d(prior,.12*fs,axis=0)
        for form,geometry in poses.items():
            normal,rhs = np.zeros((len(times),3,3)),np.zeros_like(position)
            for v in views:
                cam = v['row'].camera
                if cam not in geometry or (not standing and cam!=side):
                    continue
                h,k = geometry[cam]
                vt,rate = v['t'],v['fs']
                points = interp(vt,times,position)
                pixel,jac,z = projection(points,h,k)
                delta = v['shifts'][:,INDEX[sid]]-np.diff(pixel,axis=0,prepend=pixel[:1])
                delta[z<=.4]=np.nan
                residual = on_clock(vt,integrated(delta,rate,upper,lower),times,rate,5)
                good = np.isfinite(residual).all(1)
                if not good.any():
                    continue
                jac = interp(times,vt,jac)
                unit = np.linalg.norm(jac[:,0],axis=1).clip(1)
                design = jac/unit[:,None,None]
                weight = ((v['row'].height_px/650)**2/(1+10*v['row'].clock_uncertainty_s))*good
                normal += (design.transpose(0,2,1)@design)*weight[:,None,None]
                rhs += np.einsum('nji,nj->ni',design,np.nan_to_num(residual)/unit[:,None])*weight[:,None]
            result[sid,form] = (position,normal,rhs)
    return result,quality


def smooth(position, normal, residual, fs, cutoff, precision):
    # Third differences are innovations in acceleration. A banded Cholesky
    # forward/back solve gives the full-interval Gaussian posterior mean.
    n = len(position)
    diff = diags([-1.,3.,-3.,1.],[0,1,2,3],shape=(n-3,n))
    penalty = (diff.T@diff)/(2*np.sin(np.pi*cutoff/fs))**6
    matrix = np.zeros((10,3*n))
    for offset in range(4):
        v = np.repeat(penalty.diagonal(offset),3)
        matrix[3*offset,:len(v)] = v
    matrix[0] += 1
    for i in range(3):
        for j in range(i+1):
            matrix[i-j,j::3] += precision*normal[:,i,j]
    centered = position-position[0]
    rhs = centered+precision*(np.einsum('nij,nj->ni',normal,centered)+residual)
    return solveh_banded(matrix,rhs.ravel(),lower=True).reshape(n,3)+position[0]


def reconstruct(row, trial, data, sites, coverage, index, form):
    fs,t = trial['fs'],trial['video_t']
    cutoff,precision,mix = NOISE[row['task']][index]
    changes = {}
    for sid in sites:
        p,n,rhs = data[sid,'local' if form=='local' else 'rig']
        observed = n.trace(axis1=1,axis2=2)>.01
        if not observed.any() or (row['task']=='sway' and not coverage[sid]['reconstructed']):
            continue
        if form=='pose':
            precision_used = 0.
        else:
            precision_used = precision
        x = smooth(p,n,rhs,fs,cutoff,precision_used)
        weight = gaussian_filter1d(observed.astype(float),.15*fs)*observed*mix
        v = trial['sensors'][sid]['values']
        rot,g = gravity(v)
        if row['task']=='sit_to_stand':
            accel = np.gradient(np.gradient(x,t,axis=0),t,axis=0)
            dynamic = rot.apply(v['Accelerometer']-g)
            delta = band(accel-dynamic,fs,1.,3.)
            changes[sid] = dict(Accelerometer=v['Accelerometer']+rot.inv().apply(delta*weight[:,None]))
        else:
            lean = band(x,fs,.1,1.35)*coverage[sid]['gain']/coverage[sid]['lever_m']
            direction = np.column_stack([-lean[:,1],lean[:,0],np.zeros(len(t))])
            orientation = Rotation.from_rotvec(direction)*rot.mean()
            fused = rot*Rotation.from_rotvec((rot.inv()*orientation).as_rotvec()*weight[:,None])
            force = fused.inv().apply(np.broadcast_to(GRAVITY,(len(t),3)))
            changes[sid] = kinematics_values(fused,force,np.diff(t))
    return changes
