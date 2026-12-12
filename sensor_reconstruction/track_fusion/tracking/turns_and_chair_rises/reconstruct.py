"""Video-only chair posture correction and clock-aligned trunk acceleration swaps."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

from motion import FEET, INDEX, THIGHS, TRUNK, available_runs, interp, kinematics_values, motion_inputs
from simulate_track_imu import gravity, moving_values, sos_low, variant
from shared.background import view_data
from shared.evaluation import band, load_paired_clip
from shared.inputs import RUN, landmarks
from walking_reconstruction.walking import on_clock, view_geometry, walking_basis
from turns_and_chair_rises.tracking import OUT
from preprocessing.imu.movement_phase.algorithms import extract

TRACKERS = ['lk','cotracker','alltracker']
CHAIR = 'sit_to_stand'
TURN = 'turn_360'
TUG = 'tug'


def rise_count(trial):
    return sum(x['phase']=='rising' and x['complete'] and 'boundary_truncated' not in x['flags'] for x in extract(trial)['transitions'])


def ordered_phases(base):
    labels = extract(base)['lanes']['task']
    states = np.full(len(labels),'unassigned',dtype='<U12')
    states[np.isin(labels,['chair_rise','chair_turn_and_sit'])] = 'transfer'
    states[np.isin(labels,['outward_walk','return_walk','walking_unassigned'])] = 'walk'
    states[np.isin(labels,['180_turn','chair_turn'])] = 'turn'
    states[np.isin(labels,['pause','seated','standing'])] = 'rest'
    return labels,states


def image_to_world(row, base, kin, views, tracker, sid, lateral_only):
    t,fs = base['video_t'],base['fs']
    axes = walking_basis(base)
    directions = axes[:,:,1:] if lateral_only else axes
    n = directions.shape[2]
    normal,rhs = np.zeros((len(t),n,n)),np.zeros((len(t),n))
    pos = interp(t,kin['times'],kin[sid + '_position'])
    stature = row['height_m']/row['mesh_height_m'] if np.isfinite(row['height_m']*row['mesh_height_m']) else 1.
    pos *= stature
    velocity = np.gradient(gaussian_filter1d(pos,.16*fs,axis=0),t,axis=0)
    prior = np.gradient(velocity,t,axis=0)
    for v in views:
        geo = v['geometry']
        if geo is None:
            continue
        cam = geo['axes']
        vt,rate = v['t'],v['fs']
        i = INDEX[sid]
        pixels = (v[tracker][:,i] - geo['zoom_motion'][:,i]) * rate / geo['factors'][:,None]
        flow = on_clock(vt,pixels,t,rate,max(6,.55*rate))
        for span in available_runs(np.isfinite(flow).all(1)):
            if span.stop-span.start < .65*fs:
                continue
            speed = gaussian_filter1d(flow[span],.16*fs,axis=0)
            residual = np.gradient(speed,t[span],axis=0) - prior[span] @ cam.T
            # Downweight view boundaries before fusion, after differentiating each view.
            edge = np.minimum(np.arange(len(speed)),np.arange(len(speed))[::-1]) / (.35*fs)
            weight = geo['weight']*np.clip(edge,0,1)**2
            a = cam @ directions[span]
            normal[span] += weight[:,None,None]*(a.transpose(0,2,1)@a)
            rhs[span] += weight[:,None]*np.einsum('nij,ni->nj',a,residual)
    delta = np.linalg.solve(normal+.18*np.eye(n),rhs[...,None])[...,0]
    revised = prior + np.einsum('nij,nj->ni',directions,delta)
    return revised,velocity,normal.trace(axis1=1,axis2=2)>.05


def chair_camera(base, views):
    forward = walking_basis(base)[:,:,0]
    def score(v):
        g = v['geometry']
        if g is None:
            return np.inf
        depth = np.cross(*g['axes'])
        return (np.median(np.abs(forward@depth))+.05/max(g['weight'],.01))/(.2+v['row'].torso_fraction)
    return min(views,key=score)


def chair_observations(base, view):
    t,fs = base['video_t'],base['fs']
    vt,rate,xy,g = view['t'],view['fs'],view['xy'],view['geometry']
    empty = dict(cycles=0,height_range_m=0.,height_fraction=np.zeros(len(t)),thigh={},camera=view['row'].camera)
    if g is None:
        return empty
    vertical = g['axes'][:,2]
    if np.linalg.norm(vertical)<.45:
        return empty
    hip = landmarks(xy,[11,12])
    z = hip @ vertical / (np.linalg.norm(vertical)**2 * np.median(g['factors']))
    hip_z = on_clock(vt,z,t,rate,6)
    valid = np.isfinite(hip_z)
    if valid.sum()<fs:
        return empty
    filled = np.interp(t,t[valid],hip_z[valid])
    height = gaussian_filter1d(filled,.09*fs)
    low,high = np.percentile(height[valid],[8,92])
    if high-low < .10:
        return empty
    fraction = np.clip((height-low)/(high-low),0.,1.)
    cycles = 0
    for span in available_runs(valid):
        seated = False
        for value in fraction[span]:
            if value < .22:
                seated = True
            if value > .80 and seated:
                cycles += 1
                seated = False
    fraction[~valid] = 0
    axes = walking_basis(base)
    camera = g['axes'] @ axes[:,:,[0,2]]
    thigh = {}
    for sid,hip_id,knee in zip(THIGHS,[11,12],[13,14]):
        vec = on_clock(vt,xy[:,hip_id]-xy[:,knee],t,rate,6)
        good = np.isfinite(vec).all(1) & (np.abs(np.linalg.det(camera))>.24)
        angle = np.full(len(t),np.nan)
        projected = np.linalg.solve(camera[good],vec[good,:,None])[...,0]
        angle[good] = np.degrees(np.arctan2(abs(projected[:,0]),projected[:,1])).clip(0,100)
        if good.sum()>fs:
            angle = gaussian_filter1d(np.interp(t,t[good],angle[good]),.09*fs)
            thigh[sid] = (angle,good)
    return dict(cycles=int(cycles),height_range_m=high-low,height_fraction=fraction,thigh=thigh,camera=view['row'].camera)


def thigh_changes(base, observations, method):
    out = {}
    t = base['video_t']
    fraction = observations['height_fraction']
    for sid in THIGHS:
        s = base['sensors'][sid]
        v = s['values']
        r,_ = gravity(v)
        pitch,roll = np.radians([s['attrs']['quiet_pitch_vs_standing_deg'],s['attrs']['quiet_roll_vs_standing_deg']])
        ref = np.array([-np.sin(pitch)*np.cos(roll),-np.sin(roll)*np.cos(pitch),np.cos(pitch)*np.cos(roll)])
        axis = r.apply(ref/np.linalg.norm(ref))
        theta = np.degrees(np.arccos(axis[:,2].clip(-1,1)))
        upright = fraction>.86
        if upright.sum()<base['fs']*.25:
            continue
        if method=='upright':
            # Estimate the standing offset only at observed high-pelvis plateaus.
            offset = np.clip(np.percentile(theta[upright],35)-6.,0.,30.)
            correction = -offset*np.clip((fraction-.32)/.53,0.,1.)
        else:
            if sid not in observations['thigh']:
                continue
            estimate,good = observations['thigh'][sid]
            correction = np.where(good,.75*(estimate-theta).clip(-35,35),0.)
        tangent = np.cross([0.,0.,1.],axis)
        tangent /= np.linalg.norm(tangent,axis=1)[:,None].clip(.001)
        rot = Rotation.from_rotvec(np.radians(correction)[:,None]*tangent)*r
        accel = rot.inv().apply(r.apply(v['Accelerometer']))
        out[sid] = kinematics_values(rot,accel,np.diff(t))
    return out


def prepare(row, camera_rows):
    base = load_paired_clip(row,row['simulated_imu'])
    t,fs = base['video_t'],base['fs']
    views = view_data(row,[SimpleNamespace(**r) for r in camera_rows],RUN)
    if len(views)!=len(camera_rows) or not views:
        raise ValueError(f"Incomplete Stage 0 cache for {row['clip_id']}")
    sites = TRUNK if row['task']==TURN else TRUNK+THIGHS
    with np.load(Path(row['clip'])/'simulation/kinematics.npz') as f:
        kin = {k:f[k] for k in ['times','joints',*[s+'_position' for s in sites]]}
    audit = []
    for v in views:
        v['lk'] = v['shifts']
        v['geometry'] = view_geometry(row,v,kin)
        with np.load(OUT/'neural_tracks'/(v['row'].view_id+'.npz')) as f:
            np.testing.assert_array_equal(v['t'],f['times'])
            for tracker in TRACKERS[1:]:
                v[tracker] = f[tracker]-np.nan_to_num(v['background'])[:,None]
        for tracker in TRACKERS:
            for sid in sites:
                cov = np.isfinite(v[tracker][:,INDEX[sid]]).all(1).mean()
                audit.append(dict(camera=v['row'].camera,sensor=sid,tracker=tracker,pixel_coverage=cov,clock_uncertainty_s=v['row'].clock_uncertainty_s,usable_projection=v['geometry'] is not None))
    meta = {}
    data = {}
    if row['task']==CHAIR:
        view = chair_camera(base,views)
        obs = chair_observations(base,view)
        count = rise_count(base)
        proposed = {}
        for method in ['upright','projected']:
            revised = thigh_changes(base,obs,method)
            proposed[method] = rise_count(variant(base,revised))
            data[method] = revised
        target = min(obs['cycles'],5)
        best = min(proposed,key=lambda m:abs(proposed[m]-target))
        apply = count < target and count < proposed[best] <= target
        meta.update(video_cycles=obs['cycles'],baseline_video_count=count,side_camera=view['row'].camera,height_range_m=obs['height_range_m'],upright_count=proposed['upright'],projected_count=proposed['projected'],posture_route=best if apply else 'baseline')
        rotations = {s:gravity(v['values'])[0] for s,v in base['sensors'].items()}
        for tracker in TRACKERS:
            vv = [view | dict(shifts=view[tracker])]
            motion,_,_,_ = motion_inputs(row,vv,t,kin,rotations)
            # Chair movement swaps affect only 1–3 Hz, independent of the fitted gain.
            data[tracker] = moving_values(row,base,kin,motion,'tracks',{},'evaluation')
            if tracker=='lk':
                data['control'] = moving_values(row,base,kin,motion,'control',{},'evaluation') | {s:data[tracker][s] for s in FEET.values()}
    else:
        if row['task']==TUG:
            raw,states = ordered_phases(base)
            data['states'] = states
            # A single-support inverted pendulum gives an independent horizontal force estimate.
            joints = interp(t,kin['times'],kin['joints'][:,[0,7,8,10,11]])
            if np.isfinite(row['height_m']*row['mesh_height_m']):
                joints *= row['height_m']/row['mesh_height_m']
            ankles = .75*joints[:,1:3]+.25*joints[:,3:5]
            speed = np.linalg.norm(np.gradient(gaussian_filter1d(ankles,.12*fs,axis=0),t,axis=0),axis=2)
            height = ankles[:,:,2]-ankles[:,:,2].min(1)[:,None]
            w = np.exp(-np.minimum(speed/.35+height/.055,30))
            support = np.sum(ankles*w[:,:,None],axis=1)/w.sum(1)[:,None]
            delta = joints[:,0]-support
            horizontal = 9.80665*delta[:,:2]/delta[:,2:].clip(.45,1.25)
            pendulum = np.column_stack([horizontal,np.zeros(len(t))])
            data['pendulum'] = np.einsum('nji,nj->ni',walking_basis(base),sos_low(pendulum,fs,.9))
            meta['ordered_labels'] = '|'.join(dict.fromkeys(raw))
        for tracker in TRACKERS:
            subsets = {'':views}
            if tracker=='lk':
                subsets['_single'] = [v for v in views if v['row'].camera==row['camera']]
                if not subsets['_single']:
                    subsets['_single'] = [max(views,key=lambda v:v['row'].torso_fraction)]
            for suffix, subset in subsets.items():
                for sid in TRUNK:
                    data[(tracker+suffix,sid)] = image_to_world(row,base,kin,subset,tracker,sid,row['task']==TURN)
    return data, meta,audit


def fuse_posture(base, changes, tilts):
    result = changes.copy()
    for sid, replacement in tilts.items():
        prior = base['sensors'][sid]['values']
        old = gravity(prior)[0]
        new = gravity(replacement)[0]
        force = changes.get(sid,{}).get('Accelerometer',prior['Accelerometer'])
        result[sid] = replacement | dict(Accelerometer=new.inv().apply(old.apply(force)))
    return result


def chair_swaps(base, data, meta, gains):
    versions = {'baseline':{},'smooth_control':data['control']}
    best = meta['posture_route']
    for tracker in TRACKERS:
        changes = data[tracker]
        versions[tracker] = changes
        versions[tracker+'_card'] = fuse_posture(base,changes,data[best]) if best!='baseline' else changes
        forward = walking_basis(base)[:,:,0]
        for method in ['side_up','forward']:
            adjusted = changes.copy()
            for sid in TRUNK + THIGHS:
                values = base['sensors'][sid]['values']
                rot,g = gravity(values)
                origin = rot.apply(values['Accelerometer']-g)
                tracked = rot.apply(changes[sid]['Accelerometer']-g)
                ap_delta = np.sum((tracked-origin)*forward,axis=1)
                if method=='forward':
                    ap_delta += (1-gains['chair_forward'][sid])*band(np.sum(origin*forward,axis=1),base['fs'],1.,3.)
                adjusted[sid] = dict(Accelerometer=g+rot.inv().apply(tracked-ap_delta[:,None]*forward))
            versions[tracker+'_'+method+'_card'] = fuse_posture(base,adjusted,data[best]) if best!='baseline' else adjusted
    versions['lk_projected'] = fuse_posture(base,data['lk'],data['projected'])
    return versions


def slow_sources(base, data, tracker, sid):
    t,fs = base['video_t'],base['fs']
    axes = walking_basis(base)
    to_local = axes.transpose(0,2,1)
    rot,g = gravity(base['sensors'][sid]['values'])
    world = rot.apply(base['sensors'][sid]['values']['Accelerometer']-g)
    original = sos_low(world,fs,1.15)
    observed,velocity,good = data[(tracker,sid)]
    camera = sos_low(observed,fs,1.15)
    camera[~good] = original[~good]
    pose = np.einsum('nij,nj->ni',to_local,original)
    optical = np.einsum('nij,nj->ni',to_local,camera)
    pelvis = base['sensors']['6360']['values']
    rate = gravity(pelvis)[0].apply(pelvis['Gyroscope'])[:,2]
    speed = np.einsum('ni,ni->n',velocity,axes[:,:,0])
    yaw = sos_low(rate,fs,1.15)
    mechanics = optical.copy()
    mechanics[:,0] = np.gradient(sos_low(speed,fs,.85),t)
    mechanics[:,1] = sos_low(speed*yaw,fs,1.15)
    return np.stack([pose,optical,mechanics],axis=2),world-original,rot,g,axes


def phase_components(base, data, source):
    pose,cam,rigid = [source[:,:,i] for i in range(3)]
    states = data['states']
    phases = np.zeros_like(cam)
    # Unobserved starts/ends may contain any subset of the ordered TUG phases.
    policies = {'unassigned':.5*(cam+pose), 'rest':np.zeros_like(cam), 'transfer':cam, 'walk':cam.copy(), 'turn':cam.copy()}
    policies['walk'][:,0] = .60*pose[:,0]+.40*rigid[:,0]
    policies['turn'][:,0] = .65*pose[:,0]
    policies['turn'][:,1] = .4*cam[:,1]+.6*rigid[:,1]
    for name,value in policies.items():
        weight = gaussian_filter1d((states==name).astype(float),max(1.,.15*base['fs']))
        phases += weight[:,None]*value
    return phases


def moving_swaps(base, data, gains=None):
    versions = {'baseline':{},'smooth_control':{},'gravity_only':{}}
    for tracker in [*TRACKERS,'lk_single']:
        versions[tracker] = {}
        if base['task']==TUG:
            versions[tracker+'_ordered'] = {}
        for sid in TRUNK:
            src,fast,rot,g,axes = slow_sources(base,data,tracker,sid)
            pose,cam = src[:,:,0],src[:,:,1]
            if base['task']==TURN:
                cam = cam.copy()
                cam[:,0] = pose[:,0]
            predictions = {tracker:cam}
            if tracker=='lk':
                smooth = .45*pose
                if base['task']==TURN:
                    smooth[:,0] = pose[:,0]
                predictions['smooth_control'] = smooth
                predictions['gravity_only'] = np.zeros_like(pose) if base['task']==TUG else np.column_stack([pose[:,0],np.zeros_like(pose[:,1:])])
            if base['task']==TURN and tracker in TRACKERS:
                # Test a band-limited correction with the original forward signal and slow band.
                observed,_,good = data[(tracker,sid)]
                delta = band(observed-rot.apply(base['sensors'][sid]['values']['Accelerometer']-g),base['fs'],1.,3.)
                delta -= np.sum(delta*axes[:,:,0],axis=1)[:,None]*axes[:,:,0]
                correction = .35*delta*gaussian_filter1d(good.astype(float),.15*base['fs'])[:,None]
                v = base['sensors'][sid]['values']['Accelerometer']
                versions.setdefault(tracker+'_mid',{})[sid] = dict(Accelerometer=v+rot.inv().apply(correction))
            if base['task']==TUG:
                ordered = phase_components(base,data,src)
                predictions[tracker+'_ordered'] = ordered
                if tracker=='lk':
                    states = data['states']
                    # Low trust in absolute translation where the ordered task lane has no event.
                    weights = {'unassigned':.10,'rest':0.,'transfer':.45,'walk':.20,'turn':.25}
                    taper = gaussian_filter1d(np.array([weights[x] for x in states]),.15*base['fs'])
                    predictions['ordered_damped'] = taper[:,None]*ordered
                    support = ordered.copy()
                    support[:,:2] = .65*data['pendulum'][:,:2]+.35*ordered[:,:2]
                    active = gaussian_filter1d(np.isin(states,['walk','turn']).astype(float),.16*base['fs'])
                    predictions['pendulum_ordered'] = active[:,None]*support+(1-active[:,None])*taper[:,None]*ordered
                    for name in ['ordered_damped','pendulum_ordered']:
                        versions.setdefault(name,{})
                if tracker=='lk' and gains is not None:
                    fitted = np.stack([pose,cam,ordered],axis=2)
                    predictions['lk_calibrated'] = np.sum(fitted*np.asarray(gains[sid])[None],axis=2)
                    versions.setdefault('lk_calibrated',{})
            for name,local in predictions.items():
                world = np.einsum('nij,nj->ni',axes,local)+fast
                versions[name][sid] = dict(Accelerometer=g+rot.inv().apply(world))
    return versions
