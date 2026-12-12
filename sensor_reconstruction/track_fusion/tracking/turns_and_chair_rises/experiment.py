"""Preprocess, fit on five participants, freeze the choices, and evaluate stages 4 and 5."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from fcntl import LOCK_EX, LOCK_NB, flock
from hashlib import sha256
import json
from pathlib import Path
import pickle
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

from motion import THIGHS, TRUNK
from simulate_track_imu import export_file, gravity, variant
from shared.evaluation import CLIP_KEYS, FEATURE_KEYS, GRAVITY, band, extract_features, feature_agreement, feature_rows, load_pair, longest, summarize_signals, signal_scores
from shared.inputs import RUN, catalog
from shared.scoreboard import shared_validity
from walking_reconstruction.walking import walking_basis
from turns_and_chair_rises.reconstruct import CHAIR, TURN, TUG, TRACKERS, chair_swaps, moving_swaps, phase_components, prepare, slow_sources
from turns_and_chair_rises.tracking import OUT, TASKS

CHAIR_CHOICES = [m+'_card' for m in TRACKERS] + [m+'_'+direction+'_card' for m in TRACKERS for direction in ['side_up','forward']] + TRACKERS + ['smooth_control']
TURN_CHOICES = [*[m+'_mid' for m in TRACKERS], *TRACKERS]
TUG_CHOICES = ['ordered_damped','pendulum_ordered','lk_calibrated',*[m+'_ordered' for m in TRACKERS]]


def prepare_job(job):
    row, cameras = job
    path = OUT/'prepared'/(row['clip_id']+'.pkl')
    data,meta,audit = prepare(row,cameras)
    temp = path.with_suffix('.partial')
    with temp.open('wb') as f:
        pickle.dump((data,meta,audit),f,protocol=5)
    temp.replace(path)
    return row['clip_id']


def prepared(row):
    with (OUT/'prepared'/(row['clip_id']+'.pkl')).open('rb') as f:
        return pickle.load(f)


def chair_calibration(row):
    real,base = load_pair(row)
    values = {}
    forward = walking_basis(base)[:,:,0]
    for sid in TRUNK + THIGHS:
        a,b = [t['sensors'][sid] for t in (real,base)]
        pelvis = real['sensors']['6360']
        valid = real['valid'] & base['valid'] & a['valid'] & b['valid'] & pelvis['valid']
        for sensor in [a,b,pelvis]:
            q = sensor['values']['Orientation']
            valid &= np.isfinite(q).all(1) & (np.linalg.norm(q,axis=1)>.1)
        for sensor in [a,b]:
            valid &= np.isfinite(sensor['values']['Accelerometer']).all(1)
        sl = longest(valid)
        if sl.stop-sl.start<2.5*base['fs']:
            continue
        measured_axis = Rotation.from_quat(pelvis['values']['Orientation'][sl][:,[1,2,3,0]]).as_matrix()[:,:,0].copy()
        measured_axis[:,2] = 0
        measured_axis /= np.linalg.norm(measured_axis,axis=1)[:,None].clip(.01)
        rms = []
        for sensor,axis in [(a,measured_axis),(b,forward[sl])]:
            rotation = Rotation.from_quat(sensor['values']['Orientation'][sl][:,[1,2,3,0]])
            motion = rotation.apply(sensor['values']['Accelerometer'][sl])-GRAVITY
            projected = band(np.sum(motion*axis,axis=1),base['fs'],1.,3.)
            rms.append(np.sqrt(np.mean(projected**2)))
        if rms[1]>1e-6:
            values[sid] = rms[0]/rms[1]
    return row['subject'],values


def calibration(row):
    real,base = load_pair(row)
    data,_,_ = prepared(row)
    values = {}
    for sid in TRUNK:
        src,_,_,_,_ = slow_sources(base,data,'lk',sid)
        ordered = phase_components(base,data,src)
        sources = np.stack([src[:,:,0],src[:,:,1],ordered],axis=2)
        measured = real['sensors'][sid]
        pelvis = real['sensors']['6360']
        valid = real['valid'] & base['valid'] & measured['valid'] & pelvis['valid'] & base['sensors'][sid]['valid']
        for s in [measured,pelvis]:
            q = s['values']['Orientation']
            valid &= np.isfinite(q).all(1) & (np.linalg.norm(q,axis=1)>.1)
        valid &= np.isfinite(measured['values']['Accelerometer']).all(1)
        sl = longest(valid)
        if sl.stop-sl.start < 2.5*base['fs']:
            continue
        rotations = [Rotation.from_quat(s['values']['Orientation'][sl][:,[1,2,3,0]]) for s in [measured,pelvis]]
        forward = rotations[1].as_matrix()[:,:,0].copy()
        forward[:,2] = 0
        forward /= np.linalg.norm(forward,axis=1)[:,None].clip(.001)
        up = np.broadcast_to([0.,0.,1.],forward.shape)
        directions = np.stack([forward,np.cross(up,forward),up],axis=1)
        dynamic = rotations[0].apply(measured['values']['Accelerometer'][sl])-GRAVITY
        target = band(np.einsum('nij,nj->ni',directions,dynamic),base['fs'],.1,1.)
        x = band(sources[sl],base['fs'],.1,1.)
        values[sid] = (np.einsum('ndi,ndj->dij',x,x)/len(x),np.einsum('ndi,nd->di',x,target)/len(x))
    return row['subject'],values


def fit(samples,held):
    gains = {}
    prior = np.array([.15,.25,.60])
    for sid in TRUNK:
        rows = [values[sid] for sub,values in samples if sub!=held and sid in values]
        cov,xy = [np.mean([r[i] for r in rows],axis=0) for i in [0,1]]
        penalty = .18*np.trace(cov,axis1=1,axis2=2)/3+.01
        system = cov+penalty[:,None,None]*np.eye(3)
        gains[sid] = np.linalg.solve(system,(xy+penalty[:,None]*prior)[...,None])[...,0].clip(-1.5,1.5).tolist()
    return gains


def score(job):
    row, gains, selected = job
    task = row['task']
    real,base = load_pair(row)
    data,diagnostics,views = prepared(row)
    methods = chair_swaps(base,data,diagnostics,gains) if task==CHAIR else moving_swaps(base,data,gains)
    meta = {k:row[k] for k in CLIP_KEYS}
    if selected is not None:
        chosen = selected[task]
        methods['candidate'] = methods[chosen]
        export_file(row,methods[chosen],base,OUT,dict(stage=4 if task==CHAIR else 5,method=chosen),folder='candidate_imu')
    trials = {name:variant(base,changes) for name,changes in methods.items()}
    paired = shared_validity({'real':real,**trials})
    truth = paired.pop('real')
    signals = signal_scores(meta,truth,paired)
    features = []
    with TemporaryDirectory() as tmp:
        for name,trial in {'real':truth,**paired}.items():
            rows,_ = extract_features(trial,Path(tmp)/name)
            features.append(feature_rows(rows,meta,name))
    return signals,pd.concat(features),meta|diagnostics,[meta|v for v in views]


def duration_pairs(features, attribute):
    data = features[features.feature.eq(attribute)].pivot_table(index='clip_id',columns='method',values='value')
    return data


def gates(summary, features, cohort):
    rows = []
    for task in TASKS:
        signals = summary.query("task==@task and cohort==@cohort and sensor=='6360' and signal=='Accelerometer'")
        sig = signals.pivot(index='method',columns='band',values='waveform_share')
        sub = features.query("task==@task and cohort==@cohort")
        durations = duration_pairs(sub,'five_rise_duration' if task==CHAIR else 'turn_duration')
        if task==CHAIR:
            counts = duration_pairs(sub,'complete_rise_count')
        peaks = duration_pairs(sub,'turn_peak_angular_speed')
        for m, result in sig.iterrows():
            gate = dict(task=task,cohort=cohort,method=m,slow=result.slow,mid=result.mid,delta_slow=result.slow-sig.loc['baseline','slow'],delta_mid=result.mid-sig.loc['baseline','mid'])
            if task==CHAIR:
                gate.update(five=int(counts[m].eq(5).sum()),real_count_agreement=int(counts[m].eq(counts.real).sum()),count_mae=(counts[m]-counts.real).abs().mean())
                delta = (durations[m]-durations.baseline).abs().dropna()
                gate.update(duration_median_drift=delta.median(),duration_max_drift=delta.max(),duration_comparisons=len(delta),duration_lost=int((durations.baseline.notna() & durations[m].isna()).sum()))
                gate['passed'] = gate['five'] >= (5 if cohort=='development' else 28) and gate['delta_mid']>=.10 and delta.median()<=.1 and gate['duration_lost']==0
            elif task==TURN:
                delta = (durations[m]-durations.baseline).abs().dropna()
                peak = (peaks[m]-peaks.baseline).abs().dropna()
                gate.update(duration_median_drift=delta.median(),peak_median_drift=peak.median())
                gate['passed'] = gate['delta_slow']>=0 and gate['delta_mid']>=0 and delta.median()<=.1 and peak.median()<=1.
            else:
                gate['passed'] = result.slow>=.4
            rows.append(gate)
    return pd.DataFrame(rows)


def select(gate):
    selected = {}
    for task,names in [(CHAIR,CHAIR_CHOICES),(TURN,TURN_CHOICES),(TUG,TUG_CHOICES)]:
        group = gate[gate.task.eq(task)].set_index('method').loc[names].copy()
        # Prefer the visually supported chair task card when the five development
        # files require no count correction and the waveform results tie.
        fields = ['passed','five','real_count_agreement','delta_mid'] if task==CHAIR else ['passed','slow']
        selected[task] = group.sort_values(fields,ascending=False,kind='stable').index[0]
    return selected


def evaluate(pool, rows, folds, selected, prefix):
    jobs = [(r,folds[r['subject'] if r['cohort']=='development' else 'evaluation'],selected) for r in rows]
    outputs = []
    for i,value in enumerate(pool.map(score,jobs),1):
        outputs.append(value)
        if i%10==0 or i==len(rows):
            print(f'{prefix} scored {i}/{len(rows)}',flush=True)
    signals = pd.DataFrame([r for item in outputs for r in item[0]])
    features = pd.concat([item[1] for item in outputs],ignore_index=True)
    summary = summarize_signals(signals)
    gate = pd.concat([gates(summary,features,c) for c in features.cohort.unique()],ignore_index=True)
    tables = dict(signal_clips=signals,signal_summary=summary,features=features,feature_agreement=feature_agreement(features),gates=gate,clip_audit=pd.DataFrame([item[2] for item in outputs]),views=pd.DataFrame([r for item in outputs for r in item[3]]))
    for key,table in tables.items():
        temp = OUT/(prefix+'_'+key+'.partial')
        table.to_csv(temp,index=False)
        temp.replace(OUT/(prefix+'_'+key+'.csv'))
    return gate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=['prepare','lock','evaluate'])
    parser.add_argument('--cohort',choices=['development','evaluation'])
    parser.add_argument('--workers',type=int,default=5)
    args = parser.parse_args()
    clips = catalog().query('task in @TASKS')
    dev = clips.query("cohort=='development'").to_dict('records')
    with (OUT/(args.phase+(args.cohort or '')+'.lock')).open('a') as lock, ProcessPoolExecutor(args.workers) as pool:
        flock(lock,LOCK_EX|LOCK_NB)
        if args.phase=='prepare':
            if not args.cohort:
                parser.error('prepare needs --cohort')
            (OUT/'prepared').mkdir(exist_ok=True)
            ready = pd.read_csv(RUN/'manifest.csv').query("task in @TASKS and status=='ready'")
            records = clips[clips.cohort.eq(args.cohort)].to_dict('records')
            jobs = [(r,ready[ready.clip_id.eq(r['clip_id'])].to_dict('records')) for r in records]
            for clip in pool.map(prepare_job,jobs):
                print(clip,flush=True)
        elif args.phase=='lock':
            samples = list(pool.map(calibration,[r for r in dev if r['task']==TUG]))
            subjects = sorted({r['subject'] for r in dev})
            folds = {held:fit(samples,held) for held in ['evaluation',*subjects]}
            chair = list(pool.map(chair_calibration,[r for r in dev if r['task']==CHAIR]))
            for held,parameters in folds.items():
                parameters['training_subjects'] = sorted(set(subjects)-{held})
                parameters['chair_forward'] = {sid:float(np.clip(np.median([v[sid] for sub,v in chair if sub!=held and sid in v]),.35,1.)) for sid in TRUNK+THIGHS}
            gate = evaluate(pool,dev,folds,None,'development')
            selected = select(gate)
            record = dict(selected=selected,folds=folds,development_subjects=subjects,development_clips=[r['clip_id'] for r in dev],manifest_sha256=sha256((RUN/'manifest.csv').read_bytes()).hexdigest(),code_sha256={p.name:sha256(p.read_bytes()).hexdigest() for p in OUT.parent.glob('*.py')})
            temp = OUT/'settings.partial'
            temp.write_text(json.dumps(record,indent=2)+'\n')
            temp.replace(OUT/'settings.json')
            print(selected,flush=True)
        else:
            settings = json.loads((OUT/'settings.json').read_text())
            gate = evaluate(pool,clips.to_dict('records'),settings['folds'],settings['selected'],'final')
            outcome = {}
            for task,method in settings['selected'].items():
                rows = gate[gate.task.eq(task) & gate.method.eq('candidate')].set_index('cohort')
                outcome[task] = dict(candidate=method,development_pass=bool(rows.loc['development','passed']),evaluation_pass=bool(rows.loc['evaluation','passed']),accepted=method if rows.passed.all() else 'baseline')
            (OUT/'decision.json').write_text(json.dumps(outcome,indent=2)+'\n')
            print(outcome,flush=True)


if __name__=='__main__':
    main()
