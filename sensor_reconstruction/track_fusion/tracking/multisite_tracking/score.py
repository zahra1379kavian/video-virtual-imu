"""Read back all tracker HDF5s and score them on the same native samples."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import numpy as np
import pandas as pd

from downstream import window_features
from shared.evaluation import CLIP_KEYS, check_paired_samples, extract_features, feature_rows, load_pair, load_paired_clip, signal_scores
from shared.inputs import PARTS, catalog
from shared.person_metrics import coordination_rows
from shared.scoreboard import other_person_scores, shared_validity
from multisite_tracking.experiment import OUT, TRACKERS, features_path

METHODS = ['baseline','stage7',*TRACKERS]
TABLES = ['signals','features','coordination','other_person_signals','activity_inputs','export_checks']


def reconstruction(row):
    paths = {m:(row['simulated_imu'] if m=='baseline' else features_path(row,m)) for m in METHODS}
    return {m:load_paired_clip(row,p) for m,p in paths.items()}


def score(job):
    row,peer = job
    meta = {k:row[k] for k in CLIP_KEYS}
    real,base = load_pair(row)
    trials = {'baseline':base}
    checks = []
    with h5py.File(row['simulated_imu']) as raw:
        times = raw['Native/Time'][:]
        idx = np.searchsorted(times,base['time_us'])
        np.testing.assert_array_equal(times[idx],base['time_us'])
        outside = np.ones(len(times),bool)
        outside[idx]=False
        for m in METHODS[1:]:
            path = features_path(row,m)
            with h5py.File(path) as h:
                np.testing.assert_array_equal(times,h['Native/Time'][:])
                assert set(h['Native/Sensors'])==set(PARTS)
                for sid in PARTS:
                    group = h['Native/Sensors'][sid]
                    assert set(group)==set(raw[group.name])
                    for name,field in group.items():
                        np.testing.assert_array_equal(field[:][outside],raw[field.name][:][outside])
            trials[m] = load_paired_clip(row,path)
            check_paired_samples(base,trials[m],path)
            checks.append(meta|dict(method=m,path=str(path),native_samples=len(times),paired_samples=len(idx),sensors=len(PARTS)))
    trials = shared_validity({'real':real,**trials})
    real = trials['real']
    signals = signal_scores(meta,real,{m:trials[m] for m in METHODS})
    features = []
    with TemporaryDirectory() as scratch:
        for m,trial in trials.items():
            rows,_ = extract_features(trial,Path(scratch)/m)
            features.append(feature_rows(rows,meta,m))
    coord = coordination_rows(meta,trials,real['valid'],include_timing=True)
    null = other_person_scores(meta,real,reconstruction(peer),peer['subject'])
    sid = '6360'
    values = {m:np.column_stack([t['sensors'][sid]['values'][s] for s in ['Accelerometer','Gyroscope']]) for m,t in trials.items()}
    windows,n = window_features(values,real['time_us']*1e-6,real['valid'] & real['sensors'][sid]['valid'],real['fs'])
    activity = [meta|dict(windows=n)|w for w in windows]
    return [pd.DataFrame(signals),pd.concat(features),pd.DataFrame(coord),pd.DataFrame(null),pd.DataFrame(activity),pd.DataFrame(checks)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scope',choices=['moving','sway'])
    parser.add_argument('--workers',type=int,default=6)
    args = parser.parse_args()
    clips = catalog()
    clips = clips[clips.task.eq('sway') if args.scope=='sway' else clips.task.ne('sway')]
    folder = OUT/args.scope
    folder.mkdir(exist_ok=True)
    jobs = []
    for _,block in clips.groupby(['cohort','task','condition']):
        records = block.to_dict('records')
        for r in records:
            other = min([a for a in records if a['subject']!=r['subject']],key=lambda a:abs(a['paired_duration_s']-r['paired_duration_s']))
            jobs.append((r,other))
    with ProcessPoolExecutor(args.workers) as pool:
        table = [[] for _ in TABLES]
        for i,values in enumerate(pool.map(score,jobs),1):
            for batch,item in zip(table,values):
                batch.append(item)
            if i%20==0 or i==len(jobs):
                print(i,len(jobs),flush=True)
    for name,batch in zip(TABLES,table):
        target = folder/(name+'.csv')
        tmp = target.with_suffix('.tmp.csv')
        pd.concat(batch,ignore_index=True).to_csv(tmp,index=False)
        tmp.replace(target)


if __name__=='__main__':
    main()
