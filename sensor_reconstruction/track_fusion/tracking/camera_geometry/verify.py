"""Verify source routing, native clocks, smoothing numerics and complete Stage 7 readback."""

from hashlib import sha256
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy.sparse import diags

from motion import FEET, THIGHS, TRUNK
from shared.evaluation import CLIP_KEYS, FEATURE_KEYS, load_paired_clip
from shared.inputs import PARTS, catalog
from camera_geometry.experiment import OUT, path_for, sources
from camera_geometry.smoother import smooth


def check_solver():
    rng = np.random.default_rng(6)
    n = 28
    p = rng.normal(size=(n,3))
    j = rng.normal(size=(n,2,3))
    normal = j.transpose(0,2,1)@j
    offset = rng.normal(size=(n,3))
    d = diags([-1.,3.,-3.,1.],[0,1,2,3],shape=(n-3,n)).toarray()
    matrix = np.kron(np.eye(n)+d.T@d/(2*np.sin(np.pi*2/30))**6,np.eye(3))
    idx = np.arange(3*n).reshape(-1,3)
    matrix[idx[:,:,None],idx[:,None,:]] += 3*normal
    rhs = p+3*(np.einsum('nij,nj->ni',normal,p)+offset)
    expected = np.linalg.solve(matrix,rhs.ravel()).reshape(n,3)
    error = np.max(abs(expected-smooth(p,normal,offset,30,2.,3.)))
    assert error<1e-9
    return error


def check_file(row, route):
    sites,_,_ = sources(row)
    original = Path(row['simulated_imu'])
    joined,simple,final = [path_for(row,m) for m in ['joined_imu','simple_imu','virtual_imu']]
    selected = joined if route=='joined' else simple
    assert sha256(final.read_bytes()).digest()==sha256(selected.read_bytes()).digest()
    paired = load_paired_clip(row,original)['time_us']
    changed = []
    retained = set(sites)|{'6360',*FEET.values()} if row['task']=='sway' else set(TRUNK+THIGHS+list(FEET.values())) if row['task']=='sit_to_stand' else set()
    with h5py.File(original) as raw,h5py.File(simple) as before,h5py.File(joined) as after:
        time = raw['Native/Time'][:]
        for h in [before,after]:
            np.testing.assert_array_equal(h['Native/Time'][:],time)
            assert set(h['Native/Sensors'])==set(PARTS)
        idx = np.searchsorted(time,paired)
        np.testing.assert_array_equal(time[idx],paired)
        outside = np.ones(len(time),dtype=bool)
        outside[idx]=False
        for sid in PARTS:
            group = raw['Native/Sensors'][sid]
            assert set(group)==set(before[group.name])==set(after[group.name])
            for ch,f in group.items():
                a,b,c = f[:],before[f.name][:],after[f.name][:]
                np.testing.assert_array_equal(a[outside],b[outside])
                np.testing.assert_array_equal(b[outside],c[outside])
                if sid not in retained:
                    np.testing.assert_array_equal(a,b)
                if not np.array_equal(b,c,equal_nan=True):
                    assert sid in sites and ch in (['Accelerometer'] if row['task']=='sit_to_stand' else ['Accelerometer','Gyroscope','Orientation','Angles'])
                    assert np.isfinite(c[idx]).all()
                    changed.append(f'{sid}/{ch}')
    return dict(clip_id=row['clip_id'],task=row['task'],native_samples=len(time),paired_samples=len(paired),sensors=len(PARTS),new_channels='|'.join(changed))


def main():
    stage6 = json.loads((OUT/'stage6_lock.json').read_text())
    stage7 = json.loads((OUT/'stage7_lock.json').read_text())
    for name,digest in stage6['hashes'].items():
        assert sha256(Path(name).read_bytes()).hexdigest()==digest
    assert sha256((OUT/'stage6_lock.json').read_bytes()).hexdigest()==stage7['stage6_lock_sha256']
    assert sha256((OUT/'stage6_gates.csv').read_bytes()).hexdigest()==stage7['gate_sha256']
    clips = catalog()
    dev = set(clips[clips.cohort.eq('development')].subject)
    assert dev.isdisjoint(clips[clips.cohort.eq('evaluation')].subject)
    for held,training in stage6['training_subjects'].items():
        assert set(training)==dev-{held}
    coverage = pd.read_csv(OUT/'scoreboard/scoreboard_coverage.csv')
    assert set(coverage[coverage.status.eq('scored')].clip_id)==set(clips.clip_id)
    route = stage7['accepted_route']
    results = pd.DataFrame([check_file(row,route) for row in clips.to_dict('records')])
    results.to_csv(OUT/'native_verification.csv',index=False)
    comparisons = {}
    keys = CLIP_KEYS+FEATURE_KEYS
    for table,index,numbers in [('features',keys+['method'],['value']),('signal_clips',CLIP_KEYS+['sensor','signal','band','method'],['waveform_share','size_ratio'])]:
        frames = []
        for folder in [route+'_scores','scoreboard']:
            frame = pd.read_csv(OUT/folder/(table+'.csv'),dtype={k:str for k in index}).fillna({k:'' for k in index})
            frame = frame[frame.method.eq('candidate')].set_index(index).sort_index()
            assert frame.index.is_unique
            frames.append(frame[numbers])
        a,b = frames
        pd.testing.assert_frame_equal(a,b,check_exact=True)
        comparisons[table]=len(a)
    audit = dict(files=len(results),subjects=clips.subject.nunique(),development_people=len(dev),evaluation_people=clips[clips.cohort.eq('evaluation')].subject.nunique(),clips_with_join_changes=int(results.new_channels.ne('').sum()),native_time_and_outside_window_checks=True,retained_sources_verified=True,independently_reproduced=comparisons,dense_solver_max_error=check_solver())
    (OUT/'verification.json').write_text(json.dumps(audit,indent=2)+'\n')
    print(audit,flush=True)


if __name__=='__main__':
    main()
