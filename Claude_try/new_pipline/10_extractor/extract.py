"""Use the original study extractor and strict pairing schema. Load study files once per clip.
Use the nominal anatomical frame in the extractor and the mounted frame in waveform evaluation."""
import sys,os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from tempfile import TemporaryDirectory
import numpy as np,pandas as pd
import vimu,features,followup,reconstruct_virtual_imus as m
from scipy.spatial.transform import Rotation
from motion import kinematics_values
from common import ROOT
from sensor_reconstruction import compare_pilot as ext
from preprocessing.imu.movement_phase.extract_phases import phase_intervals
from feature_status import MAIN
P=Path(__file__).resolve().parent/'private'
SELECT={s for g in MAIN.values() for s,_ in g}
def one(job):
    r,spec,mode=job
    cid=r['clip_id']
    real,body,rout=followup.unpack(r)
    dt=np.diff(body['video_t'])
    out=[]
    for name,folder in spec.items():
        dst=P/name/f'{cid}.pkl'
        if folder is None:
            trial={'worn':real,'body':body,'rout':rout}[name]
        else:
            with np.load(folder/f'{cid}.npz') as f:
                acc,gyr,quat=[f[k].astype(float) for k in ('acc','gyr','quat')]
            assert acc.shape==gyr.shape==(15,len(dt)+1,3)
            if mode=='htd':
                changes={}
                for i,sid in enumerate(vimu.SITES):
                    rot=Rotation.from_quat(quat[i][:,[1,2,3,0]])
                    changes[sid]=kinematics_values(rot,acc[i],dt)|dict(Gyroscope=gyr[i])
            else:
                from anatomy import anatomical
                changes=anatomical(body,cid,name,acc,gyr,quat)
            trial=m.p.replace(body,changes)
        if name=='recorder_stage' and r['task'] in ('tug','walk'):
            from eligibility import checks
            d=[dict(method=label,subject=r['subject'],task=r['task'],criterion=k,eligible=bool(v)) for label,u in [('worn',real),('body',body),(name,trial)] for k,v in checks(u,r['task']).items()]
            pd.DataFrame(d).to_pickle(P/name/f'{cid}.checks')
        if r['task']=='tug':
            from eligibility import prepared
            phase=ext.extract(prepared(trial))
            intervals=pd.DataFrame([x for x in phase_intervals(trial,phase) if x['lane']=='task'])
            intervals.to_pickle(P/name/f'{cid}.phases')
        if mode=='phases' or folder is None and name!="body": continue
        with TemporaryDirectory() as tmp:
            rows,_=m.movement_features(trial,dict(r),Path(tmp))
        t=pd.DataFrame(rows).reindex(columns=[*m.p.FEATURE_KEYS,'value'])
        t[m.p.FEATURE_KEYS]=t[m.p.FEATURE_KEYS].fillna('').astype(str)
        t=m.normalize_feature_ids(t)
        t['value']=pd.to_numeric(t.value,errors='coerce')
        t=t[t.feature.isin(SELECT)].groupby(m.p.FEATURE_KEYS,as_index=False).value.mean()
        data=t.assign(method=name,clip_id=cid,subject=r['subject'],task=r['task'],condition=r['condition'])
        data.to_pickle(dst.with_suffix('.tmp'))
        dst.with_suffix('.tmp').replace(dst)
        out.append(data)
    return pd.concat(out,ignore_index=True) if out else pd.DataFrame()
if __name__=='__main__':
    mode=sys.argv[1]
    cat=vimu.catalog('development' if mode=='htd' else None)
    if mode=='htd': spec={n:ROOT/'01b_body/private'/n for n in ['gv','htdref','matched']}
    elif mode in ('cached','phases','anatomy'):
        spec={n:ROOT/'05_simulation/private'/n for n in ['cal','atten','stage','uniform']}
        if mode=='anatomy':
            spec.update({'recorder_'+n:ROOT/'05_simulation/recorder/private'/n for n in ['stage','uniform','atten']})
        spec.update(round2=vimu.PRIVATE/'pred/a40v2_oe',body=None,worn=None,rout=None)
    else:
        spec={mode+'_'+n:ROOT/'05_simulation'/mode/'private'/n for n in sys.argv[2:]}
    for name in spec: (P/name).mkdir(exist_ok=True,parents=True)
    rows=followup.catalog()
    if mode=='multi':
        views=pd.read_csv(ROOT/'07_multiview/private/views.csv')
        assert len(spec)==1
        cat=cat[cat.task.eq('sway')&cat.clip_id.isin(views[views['mode'].eq(sys.argv[2])].clip_id)]
    if mode=='phases': cat=cat[cat.task=='tug']
    jobs=[(r,spec,mode) for r in rows[rows.clip_id.isin(cat.clip_id)].to_dict('records')]
    assert len(jobs)==len(cat)
    with ProcessPoolExecutor(12) as pool:
        data=[]
        for j,d in enumerate(pool.map(one,jobs)):
            data.append(d)
            if j%100==0: print(j,len(jobs),flush=True)
    if mode=='phases': sys.exit(0)
    allrows=pd.concat(data,ignore_index=True)
    allrows.groupby('method').clip_id.nunique().to_csv(P/((mode+'_'+sys.argv[2] if mode=='multi' else mode)+'_completed.csv'))
    if mode in ('cached','anatomy'):
        key=['clip_id','subject',*features.KEYS]
        def comparable(x):
            return x[x.feature.isin(SELECT)].groupby(key).value.mean().dropna().sort_index()
        x=comparable(allrows[allrows.method=='body'])
        cal=comparable(allrows[allrows.method=='cal'])
        assert x.index.equals(cal.index)
        np.testing.assert_allclose(x,cal,atol=1.e-8)
        y=comparable(features.load_method('body'))
        print('Nominal re-extraction keys, stored, overlap',len(x),len(y),len(x.index.intersection(y.index)))
        shared=x.index.intersection(y.index)
        assert len(shared)==len(x)==len(y)
        np.testing.assert_allclose(x.loc[shared],y.loc[shared],rtol=1e-5,atol=1e-6)
    for n,t in allrows.groupby('method'):
        t.to_csv(P/f'{n}.csv.gz',index=False)
        print(n,len(t),t.clip_id.nunique())
