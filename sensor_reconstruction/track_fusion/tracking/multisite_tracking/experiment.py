"""Export fixed tracker substitutions. Fit shared standing gains only on development participants."""

from study_paths import TRACKING_CACHE

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import pickle
from types import SimpleNamespace

import numpy as np
import pandas as pd

from motion import FEET, INDEX, TRUNK, available_runs, ground_axes, integrated, interp, spectral_fuse, standing_values
from simulate_track_imu import export_file
from shared.background import view_data
from shared.evaluation import band, load_pair, load_paired_clip, longest, rms
from shared.inputs import HERE, PARTS, RUN, catalog
from walking_reconstruction.walking import accelerations, sensor_parts, walking_basis
from turns_and_chair_rises.experiment import prepared
from turns_and_chair_rises.reconstruct import chair_swaps, moving_swaps
from multisite_tracking.tracking import OUT, SITES, TRACKERS

STAGE7 = TRACKING_CACHE / 'stage_6_7/results'
WALK = TRACKING_CACHE / 'stage_3/results'
CHAIR = TRACKING_CACHE / 'stage_4_5/results'


def features_path(row, method):
    root = STAGE7 if method=='stage7' else OUT/method
    return root/'virtual_imu'/row['clip_id']/'simulation/simulated_imu.h5'


@lru_cache(maxsize=1)
def manifest():
    return pd.read_csv(RUN/'manifest.csv').query("status=='ready' and task=='sway'")


def prepare(row):
    group = manifest()
    cameras = group[group.clip_id.eq(row['clip_id'])].to_dict('records')
    base = load_paired_clip(row,row['simulated_imu'])
    native = base['video_t']
    sources = {s:[] for s in SITES}
    with np.load(Path(row['clip'])/'simulation/kinematics.npz') as kin:
        ratio = row['height_m']/row['mesh_height_m'] if np.isfinite(row['height_m']*row['mesh_height_m']) else 1.
        floor = np.median(np.minimum(kin['7469_position'][:,2],kin['7452_position'][:,2]))
        levers = {s:max(.16,(np.median(kin[s+'_position'][:,2])-floor)*ratio) for s in SITES}
    audit = []
    for v in view_data(row,[SimpleNamespace(**c) for c in cameras],RUN):
        info = v['row']
        with np.load(OUT/'standing_tracks'/(info.view_id+'.npz')) as f:
            idx,t,fs = f['indices'],f['times'],float(f['fps'])
            np.testing.assert_array_equal(t,v['t'][idx])
            xy = v['xy'][idx]
            deltas = {m:f[m] for m in TRACKERS}
        height = row['height_m'] if np.isfinite(row['height_m']) else 1.6
        try:
            ax = ground_axes(xy,np.isfinite(xy).all(2))*(1.6/height)
            inverse = np.linalg.inv(ax.T)
        except (ValueError,np.linalg.LinAlgError):
            inverse = None
        bg = np.cumsum(np.nan_to_num(v['background']),axis=0)[idx]
        shake = np.diff(bg,axis=0,prepend=bg[:1])
        for sid in SITES:
            delta = {m:deltas[m][:,INDEX[sid]]-shake for m in TRACKERS}
            common = np.logical_and.reduce([np.isfinite(a).all(1) for a in delta.values()])
            meta = dict(clip_id=row['clip_id'],subject=row['subject'],cohort=row['cohort'],condition=row['condition'],camera=info.camera,sensor=sid,geometric_fit=inverse is not None,common_raw_fraction=common.mean())
            meta.update({m+'_fraction':np.isfinite(a).all(1).mean() for m,a in delta.items()})
            used = False
            if inverse is not None:
                disp = {m:integrated(np.where(common[:,None],a,np.nan),fs,2.) for m,a in delta.items()}
                mask = np.logical_and.reduce([np.isfinite(a).all(1) for a in disp.values()])
                sl = longest(mask)
                if sl.stop-sl.start>=4*fs and (sl.stop-sl.start)/len(t)>=.83:
                    support = (native>=t[sl.start])&(native<=t[sl.stop-1])
                    w = max(1.,info.height_px)**2/(1+5*info.clock_uncertainty_s)
                    sources[sid].append((w,support,{m:interp(native,t[sl],x[sl])@inverse for m,x in disp.items()}))
                    used = True
            audit.append(meta|dict(used=used))
    data = {}
    for sid,views in sources.items():
        if not views:
            continue
        support = np.logical_or.reduce([x[1] for x in views])
        if support.mean()<.75:
            continue
        # Fuse only cameras observing each interval. Short gaps retain the frozen simulation.
        patterns = np.stack([x[1] for x in views],axis=1)
        fusion = {m:np.zeros((len(native),2)) for m in TRACKERS}
        for active in np.unique(patterns,axis=0):
            if not active.any():
                continue
            select = (patterns==active).all(1)
            used = [v for v,yes in zip(views,active) if yes]
            for m in TRACKERS:
                value = spectral_fuse([v[2][m] for v in used],[v[0] for v in used],base['fs'])
                fusion[m][select] = value[select]
        data[sid] = (levers[sid],support,fusion)
    tree = OUT/'prepared'
    tree.mkdir(exist_ok=True)
    dest = tree/(row['clip_id']+'.pkl')
    temp = dest.with_suffix('.tmp')
    with temp.open('wb') as f:
        pickle.dump((data,audit),f,protocol=5)
    temp.replace(dest)
    return row['clip_id']


def standing_data(row):
    with (OUT/'prepared'/(row['clip_id']+'.pkl')).open('rb') as f:
        return pickle.load(f)


def calibration(row):
    data,_ = standing_data(row)
    real,base = load_pair(row)
    ratios = []
    for sid,(lever,mask,fusion) in data.items():
        ref = real['sensors'][sid]
        obs = ref['values']['Accelerometer']
        sl = longest(real['valid'] & base['valid'] & ref['valid'] & base['sensors'][sid]['valid'] & mask & np.isfinite(obs).all(1))
        if sl.stop-sl.start<4*base['fs']:
            continue
        truth = rms(band(obs[sl],base['fs'],.1,1.))
        for m in TRACKERS:
            pred = standing_values(base['sensors'][sid]['values'],fusion[m],lever,np.diff(base['video_t']),1.)['Accelerometer']
            size = rms(band(pred[sl],base['fs'],.1,1.))
            if size>1e-7:
                ratios.append(dict(subject=row['subject'],clip_id=row['clip_id'],sensor=sid,tracker=m,ratio=truth/size))
    return ratios


def make_lock(rows):
    dev = [r for r in rows if r['cohort']=='development' and r['task']=='sway']
    ratios = pd.DataFrame([row for clip in dev for row in calibration(clip)])
    ratios.to_csv(OUT/'standing_development_ratios.csv',index=False)
    ids = sorted({r['subject'] for r in dev})
    folds = {}
    for held in ['evaluation',*ids]:
        group = ratios[ratios.subject.ne(held)].groupby(['sensor','subject']).ratio.median()
        gain = group.groupby(level='sensor').median().clip(.15,2.)
        folds[held] = dict(gains=gain.to_dict(),training_subjects=sorted(set(ids)-{held}))
    record = dict(trackers=TRACKERS,folds=folds,standing_default_gain=1.,walking='tracked lateral and vertical, shared pose-control gains, unit forward gain',chair='tracker_card',turn='tracker_mid',tug='tracker_ordered',sha256={str(p):sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),OUT.parent/'tracking.py',WALK/'settings.json',CHAIR/'settings.json',STAGE7/'stage7_lock.json',RUN/'manifest.csv']})
    (OUT/'settings.json').write_text(json.dumps(record,indent=2)+'\n')


@lru_cache(maxsize=1)
def previous():
    return [json.loads((p/'settings.json').read_text()) for p in [WALK,CHAIR]]


def export(row):
    task = row['task']
    base = load_paired_clip(row,row['simulated_imu'])
    held = row['subject'] if row['cohort']=='development' else 'evaluation'
    walk,chair = previous()
    if task=='sway':
        settings = json.loads((OUT/'settings.json').read_text())
        gain = settings['folds'][held]['gains']
        data,audit = standing_data(row)
        dt = np.diff(base['video_t'])
        static = {sid:standing_values(base['sensors'][sid]['values'],None,1.,dt,1.,foot=True) for sid in FEET.values()}
        changes = {m:static.copy() for m in TRACKERS}
        for sid,(lever,support,fusion) in data.items():
            original = base['sensors'][sid]['values']
            for m in TRACKERS:
                new = standing_values(original,fusion[m],lever,dt,gain.get(sid,1.))
                changes[m][sid] = {k:np.where(support[:,None],v,original[k]) for k,v in new.items()}
    elif task=='walk':
        audit = []
        axes = walking_basis(base)
        gains = walk['folds'][held]['gains']['control']
        changes = {}
        with np.load(WALK/'prepared'/(row['clip_id']+'.npz')) as data:
            for m in TRACKERS:
                corr = {s:[data[f'{m}_{s}_{key}'] for key in ['world','acceleration','observed']] for s in TRUNK}
                parts = sensor_parts(base,axes,corr)
                changes[m] = accelerations(parts,'tracks',gains)
    else:
        data,diag,_ = prepared(row)
        audit = []
        names = {'sit_to_stand':'_card','turn_360':'_mid','tug':'_ordered'}
        arms = chair_swaps(base,data,diag,chair['folds'][held]) if task=='sit_to_stand' else moving_swaps(base,data)
        changes = {m:arms[m+names[task]] for m in TRACKERS}
    for m in TRACKERS:
        export_file(row,changes[m],base,OUT/m,dict(section=9,tracker=m,task=task),folder='virtual_imu')
    return audit


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=['prepare','fit','export'])
    p.add_argument('--cohort',choices=['development','evaluation'])
    p.add_argument('--tasks',choices=['sway','moving','all'],default='all')
    p.add_argument('--workers',type=int,default=6)
    a = p.parse_args()
    clips = catalog()
    if a.cohort:
        clips = clips[clips.cohort.eq(a.cohort)]
    if a.tasks!='all':
        clips = clips[clips.task.eq('sway') if a.tasks=='sway' else clips.task.ne('sway')]
    if a.phase=='prepare':
        clips = clips[clips.task.eq('sway')]
    rows = clips.to_dict('records')
    if a.phase=='fit':
        make_lock(rows)
        return
    audits = []
    with ProcessPoolExecutor(a.workers) as pool:
        for i,out in enumerate(pool.map(prepare if a.phase=='prepare' else export,rows),1):
            if a.phase=='export':
                audits.extend(out)
            if i%20==0 or i==len(rows):
                print(a.phase,i,len(rows),flush=True)
    if audits:
        pd.DataFrame(audits).to_csv(OUT/'standing_coverage.csv',index=False)


if __name__=='__main__':
    main()
