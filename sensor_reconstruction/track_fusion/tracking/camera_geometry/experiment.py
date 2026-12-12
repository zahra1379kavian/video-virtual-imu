"""Assemble the admitted swaps, fit smoother noise on development subjects, then export the join."""

from study_paths import TRACKING_CACHE

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import pickle
import shutil

import h5py
import numpy as np
import pandas as pd

from motion import FEET, THIGHS, TRUNK
from simulate_track_imu import export_file, variant
from shared.evaluation import CLIP_KEYS, load_pair, load_paired_clip, signal_scores
from shared.inputs import HERE, PARTS, RUN, catalog
from camera_geometry.geometry import OUT
from camera_geometry.smoother import NOISE, inputs, reconstruct

S2 = TRACKING_CACHE / 'stage_2/results'
S45 = TRACKING_CACHE / 'stage_4_5/results'
SURNAME = 'simulation/simulated_imu.h5'


@lru_cache(maxsize=1)
def inventory():
    gate = pd.read_csv(S2/'sensor_gate.csv',dtype={'sensor':str}).query('passed')
    eligible = gate.groupby('condition').sensor.apply(list).to_dict()
    cov = pd.read_csv(S2/'reconstruction_coverage.csv',dtype={'sensor':str}).set_index(['clip_id','sensor'])
    side = pd.read_csv(S45/'final_clip_audit.csv').set_index('clip_id').side_camera
    manifest = pd.read_csv(RUN/'manifest.csv').query("status=='ready'")
    rigs = json.loads((OUT/'camera_rigs.json').read_text())
    return eligible,cov,side,manifest,rigs


def sources(row):
    eligible,cov,side,_,_ = inventory()
    task,clip = row['task'],row['clip_id']
    if task=='sway':
        sites = eligible[row['condition']]
        return sites,cov.loc[clip].to_dict('index'),None
    if task=='sit_to_stand':
        return TRUNK+THIGHS,{},side[clip]
    return [],{},None


def path_for(row,folder):
    return OUT/folder/row['clip_id']/SURNAME


def simple_file(row, sites):
    task,clip = row['task'],row['clip_id']
    original = Path(row['simulated_imu'])
    previous = RUN/'virtual_imu'/clip/SURNAME if task=='sit_to_stand' else original
    dest = path_for(row,'simple_imu')
    dest.parent.mkdir(parents=True,exist_ok=True)
    temp = dest.with_suffix('.tmp.h5')
    shutil.copyfile(previous,temp)
    with h5py.File(temp,'r+') as h:
        if task=='sway':
            base = load_paired_clip(row,original)
            idx = np.searchsorted(h['Native/Time'][:],base['time_us'])
            with h5py.File(S2/'virtual_imu'/clip/SURNAME) as saved:
                np.testing.assert_array_equal(saved['Native/Time'][:],h['Native/Time'][:])
                for sid in ['6360',*sites,*FEET.values()]:
                    for key,field in saved['Native/Sensors'][sid].items():
                        h[field.name][idx] = field[idx]
        h.attrs['stage6_reference'] = json.dumps(dict(task=task,standing_sites=sites if task=='sway' else []))
    temp.replace(dest)
    return dest


def prepare_job(row):
    sites,cov,side = sources(row)
    path = simple_file(row,sites)
    if not sites:
        return [],[]
    _,_,_,manifest,rigs = inventory()
    base = load_paired_clip(row,path)
    cameras = manifest[manifest.clip_id.eq(row['clip_id'])].to_dict('records')
    data,geometry = inputs(row,base,cameras,rigs[row['subject']]['cameras'],sites,side)
    cache = OUT/'prepared'/(row['clip_id']+'.pkl')
    tmp = cache.with_suffix('.tmp')
    with tmp.open('wb') as f:
        pickle.dump(data,f,protocol=5)
    tmp.replace(cache)
    meta = {k:row[k] for k in CLIP_KEYS}
    support = [meta|dict(sensor=sid,geometry=form,tracked_fraction=(n.trace(axis1=1,axis2=2)>.01).mean(),side_camera=side) for (sid,form),(_,n,_) in data.items()]
    return [meta|g for g in geometry],support


def prepared(row):
    with (OUT/'prepared'/(row['clip_id']+'.pkl')).open('rb') as f:
        return pickle.load(f)


def train_scores(row):
    sites,cov,_ = sources(row)
    real,_ = load_pair(row)
    base = load_paired_clip(row,path_for(row,'simple_imu'))
    data = prepared(row)
    candidates = {'simple':base}
    for i in range(len(NOISE[row['task']])):
        changes = reconstruct(row,base,data,sites,cov,i,'rig')
        candidates[str(i)] = variant(base,changes)
    meta = {k:row[k] for k in CLIP_KEYS}
    signals = pd.DataFrame(signal_scores(meta,real,candidates))
    freq = 'slow' if row['task']=='sway' else 'mid'
    return signals.query("sensor in @sites and signal=='Accelerometer' and band==@freq")


def learn(table, held):
    selection = {}
    for task,group in table[table.subject.ne(held)].groupby('task'):
        joined = group.pivot(index=['subject','clip_id','sensor'],columns='method',values='waveform_share')
        gain = joined.drop(columns='simple').sub(joined.simple,axis=0)
        score = gain.groupby(level='subject').median().median().sort_values(ascending=False)
        selection[task]=int(score.index[0])
    return selection


def locked_job(job):
    row,settings = job
    sites,cov,_ = sources(row)
    src = path_for(row,'simple_imu')
    if not sites:
        dest = path_for(row,'joined_imu')
        dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(src,dest)
        return []
    simple = load_paired_clip(row,src)
    data = prepared(row)
    gains = settings['folds'][row['subject'] if row['cohort']=='development' else 'evaluation']
    selected = gains[row['task']]
    choices = {}
    for form in ['rig','local','pose']:
        changes = reconstruct(row,simple,data,sites,cov,selected,form)
        if form=='rig':
            export_file(row|dict(simulated_imu=str(src)),changes,simple,OUT,dict(stage=6,noise=selected,geometry=form),folder='joined_imu')
        choices[form]=variant(simple,changes)
    real,_ = load_pair(row)
    meta = {k:row[k] for k in CLIP_KEYS}
    table = pd.DataFrame(signal_scores(meta,real,choices|{'simple':simple}))
    return table.query("sensor in @sites and signal=='Accelerometer' and band in ['slow','mid','high']").to_dict('records')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=['prepare','fit','join'])
    p.add_argument('--workers',type=int,default=6)
    a = p.parse_args()
    rows = catalog().to_dict('records')
    with ProcessPoolExecutor(a.workers) as pool:
        if a.phase=='prepare':
            (OUT/'prepared').mkdir(parents=True,exist_ok=True)
            audits,support = [],[]
            for i,(geometry,sensors) in enumerate(pool.map(prepare_job,rows),1):
                audits.extend(geometry)
                support.extend(sensors)
                if i%40==0 or i==len(rows):
                    print('prepared',i,flush=True)
            pd.DataFrame(audits).to_csv(OUT/'registration.csv',index=False)
            pd.DataFrame(support).to_csv(OUT/'track_coverage.csv',index=False)
        elif a.phase=='fit':
            dev = [r for r in rows if r['cohort']=='development' and r['task'] in NOISE]
            scores = pd.concat(pool.map(train_scores,dev))
            scores.to_csv(OUT/'development_noise_scores.csv',index=False)
            ids = sorted({r['subject'] for r in dev})
            folds = {held:learn(scores,held) for held in ['evaluation',*ids]}
            files = [Path(__file__),OUT.parent/'geometry.py',OUT.parent/'smoother.py',OUT.parent/'decision.py',RUN/'manifest.csv',OUT/'camera_rigs.json',S2/'sensor_gate.csv']
            info = dict(folds=folds,development_subjects=ids,training_subjects={held:sorted(set(ids)-{held}) for held in folds},noise=NOISE,hashes={str(f):sha256(f.read_bytes()).hexdigest() for f in files},gate='all signed noninferiority margins >= -1e-7 and at least one target waveform gain > 1e-6 on development and evaluation')
            (OUT/'stage6_lock.json').write_text(json.dumps(info,indent=2)+'\n')
            print('noise',folds,flush=True)
        else:
            settings = json.loads((OUT/'stage6_lock.json').read_text())
            results = []
            for i,ablation in enumerate(pool.map(locked_job,[(r,settings) for r in rows]),1):
                results.extend(ablation)
                if i%40==0 or i==len(rows):
                    print('joined',i,flush=True)
            pd.DataFrame(results).to_csv(OUT/'geometry_ablations.csv',index=False)


if __name__=='__main__':
    main()
