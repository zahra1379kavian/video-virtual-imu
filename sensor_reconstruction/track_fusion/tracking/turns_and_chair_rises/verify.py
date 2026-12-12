"""Check the candidate HDF5s and compare movement features on identical participants."""

from hashlib import sha256
import json

import h5py
import numpy as np
import pandas as pd

from motion import FEET, THIGHS, TRUNK
from simulate_track_imu import gravity
from shared.evaluation import CLIP_KEYS, FEATURE_KEYS, agreement, load_paired_clip
from shared.inputs import PARTS, RUN, catalog
from walking_reconstruction.walking import walking_basis
from turns_and_chair_rises.reconstruct import CHAIR, TURN
from turns_and_chair_rises.tracking import OUT, TASKS


def clinical_table(features):
    keys = ['task','condition','cohort',*FEATURE_KEYS]
    values = features.fillna({k:'' for k in FEATURE_KEYS})
    groups = values.pivot_table(index=[*keys,'subject','clip_id'],columns='method',values='value')
    rows = []
    for key,block in groups.groupby(level=keys,sort=True):
        triple = block[['real','baseline','candidate']].dropna().groupby(level='subject').mean()
        row = dict(zip(keys,key)) | {name+'_available':int(block[name].notna().sum()) for name in ['real','baseline','candidate']}
        row['participants'] = len(triple)
        if len(triple):
            real = triple.real.to_numpy()
            for name in ['baseline','candidate']:
                statistics = agreement(real,triple[name].to_numpy())
                for metric in ['icc','rho','mae']:
                    row[name+'_'+metric] = statistics[metric]
            if len(real)>1:
                row['other_person_mae'] = np.mean(abs(real-(real.sum()-real)/(len(real)-1)))
        rows.append(row)
    return pd.DataFrame(rows)


def check_file(row, decision):
    base = load_paired_clip(row,row['simulated_imu'])
    path = OUT/'candidate_imu'/row['clip_id']/'simulation/simulated_imu.h5'
    prior = RUN/'virtual_imu'/row['clip_id']/'simulation/simulated_imu.h5'
    assert prior.is_file()
    modified = set()
    foot_gyro = turn_forward_error = 0.
    with h5py.File(path) as new,h5py.File(row['simulated_imu']) as old:
        native = new['Native']
        clock = native['Time'][:]
        np.testing.assert_array_equal(clock,old['Native/Time'][:])
        assert set(native['Sensors'])==set(old['Native/Sensors'])==set(PARTS)
        indices = np.searchsorted(clock,base['time_us'])
        np.testing.assert_array_equal(clock[indices],base['time_us'])
        outside = np.ones(len(clock),dtype=bool)
        outside[indices] = False
        for sid in PARTS:
            group = native['Sensors'][sid]
            assert set(group)==set(old[group.name])
            for ch,field in group.items():
                a,b = field[:],old[field.name][:]
                np.testing.assert_array_equal(a[outside],b[outside])
                if np.array_equal(a,b,equal_nan=True):
                    continue
                modified.add((sid,ch))
                assert np.isfinite(a[indices]).all(),field.name
                if row['task']==CHAIR:
                    assert sid in TRUNK+THIGHS+list(FEET.values())
                    if sid in TRUNK:
                        assert ch=='Accelerometer'
                else:
                    assert sid in TRUNK and ch=='Accelerometer'
                if row['task']==TURN:
                    rot = gravity(base['sensors'][sid]['values'])[0]
                    delta = rot.apply((a[indices]-b[indices]).astype(float))
                    forward = walking_basis(base)[:,:,0]
                    turn_forward_error = max(turn_forward_error,np.abs(np.sum(delta*forward,axis=1)).max())
            if row['task']==CHAIR and sid in FEET.values():
                foot_gyro = max(foot_gyro,np.abs(group['Gyroscope'][indices]).max())
                accel = group['Accelerometer'][indices]
                np.testing.assert_allclose(np.ptp(accel,axis=0),0,atol=1e-6)
        assert foot_gyro < 1e-6 and turn_forward_error < 1e-5
    accepted = decision['development_pass'] and decision['evaluation_pass']
    return {k:row[k] for k in CLIP_KEYS} | dict(samples=len(indices),sensors=len(PARTS),modified_channels=len(modified),chair_foot_gyro_max_rad_s=foot_gyro if row['task']==CHAIR else None,turn_forward_delta_max_m_s2=turn_forward_error if row['task']==TURN else None,candidate_sha256=sha256(path.read_bytes()).hexdigest(),candidate_path=str(path),frozen_baseline_path=row['simulated_imu'],existing_extension_path=str(prior),use_new_candidate=accepted,recommended_path=str(path if accepted else prior))


def verify():
    lock = json.loads((OUT/'settings.json').read_text())
    for name,expected in lock['code_sha256'].items():
        assert sha256((OUT.parent/name).read_bytes()).hexdigest()==expected,name
    assert sha256((RUN/'manifest.csv').read_bytes()).hexdigest()==lock['manifest_sha256']
    clips = catalog().query('task in @TASKS')
    dev = set(clips.query("cohort=='development'").subject)
    assert dev.isdisjoint(set(clips.query("cohort=='evaluation'").subject))
    assert set(lock['development_clips'])==set(clips.query("cohort=='development'").clip_id)
    for held,parameters in lock['folds'].items():
        assert set(parameters['training_subjects'])==dev-{held}
    coverage = pd.read_csv(OUT/'scoreboard/scoreboard_coverage.csv')
    assert set(coverage.query("status=='scored'").clip_id)==set(clips.clip_id)
    decisions = json.loads((OUT/'decision.json').read_text())
    exports = pd.DataFrame([check_file(row,decisions[row['task']]) for row in clips.to_dict('records')])
    exports.to_csv(OUT/'accepted_exports.csv',index=False)

    keys = CLIP_KEYS+FEATURE_KEYS
    read = lambda path: pd.read_csv(path,dtype={k:str for k in keys}).fillna({k:'' for k in keys})
    scoreboard = read(OUT/'scoreboard/features.csv')
    clinical_table(scoreboard).to_csv(OUT/'paired_features.csv',index=False)
    chair_counts = scoreboard.query("task=='sit_to_stand' and feature=='complete_rise_count'").pivot(index=CLIP_KEYS,columns='method',values='value').reset_index()
    full = pd.read_csv(RUN/'real_full_features.csv')
    truth = full.query("task=='sit_to_stand' and feature=='complete_rise_count'")[['clip_id','value']].rename(columns={'value':'full_recorded'})
    chair = pd.read_csv(OUT/'final_clip_audit.csv')
    columns = ['clip_id','side_camera','height_range_m','video_cycles','posture_route','upright_count','projected_count']
    chair_counts.merge(chair[columns],on='clip_id').merge(truth,on='clip_id',how='left').to_csv(OUT/'chair_counts.csv',index=False)
    tables = []
    for features in [read(OUT/'final_features.csv'),scoreboard]:
        candidate = features[features.method.eq('candidate')].set_index(keys).value
        assert candidate.index.is_unique
        tables.append(candidate)
    pairs = pd.concat(tables,axis=1,keys=['memory','hdf5'])
    assert pairs.notna().all().all()
    error = (pairs.memory-pairs.hdf5).abs()
    scaled = error/(1+pairs.memory.abs())
    assert scaled.max()<.001,pairs.loc[scaled.idxmax()]
    measures = ['size_ratio','waveform_share']
    order = ['task','cohort','method','sensor','signal','band']
    direct = pd.read_csv(OUT/'scoreboard/signal_summary.csv').set_index(order).sort_index()
    memory = pd.read_csv(OUT/'final_signal_summary.csv').query("method in ['baseline','candidate']").set_index(order).sort_index()
    assert direct.index.equals(memory.index)
    np.testing.assert_allclose(direct[measures],memory[measures],atol=2e-4,rtol=1e-5,equal_nan=True)
    clipscores = pd.read_csv(OUT/'scoreboard/signal_clips.csv')
    lumbar = clipscores.query("cohort=='evaluation' and sensor==6360 and signal=='Accelerometer' and band in ['mid','slow']")
    rng = np.random.default_rng(452026)
    differences = []
    for (task,freq),block in lumbar.groupby(['task','band']):
        values = block.groupby(['subject','method']).waveform_share.median().unstack().dropna()
        a,b = values[['baseline','candidate']].to_numpy().T
        ix = rng.integers(len(a),size=(4000,len(a)))
        lower,upper = np.percentile(np.median(b[ix],axis=1)-np.median(a[ix],axis=1),[2.5,97.5])
        differences.append(dict(task=task,band=freq,people=len(a),baseline=np.median(a),candidate=np.median(b),delta=np.median(b)-np.median(a),lower=lower,upper=upper))
    pd.DataFrame(differences).to_csv(OUT/'lumbar_intervals.csv',index=False)
    summary = dict(files=len(exports),people=clips.subject.nunique(),development_people=len(dev),evaluation_people=clips.query("cohort=='evaluation'").subject.nunique(),views=len(list((OUT/'neural_tracks').glob('*.npz'))),features_compared=len(pairs),max_scaled_feature_error=float(scaled.max()),max_feature_error=float(error.max()),max_chair_foot_gyro=float(exports.chair_foot_gyro_max_rad_s.max()),max_turn_forward_change=float(exports.turn_forward_delta_max_m_s2.max()))
    (OUT/'verification.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(summary)


if __name__=='__main__':
    verify()
