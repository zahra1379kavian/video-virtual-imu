"""T1. Full aligned walks. Cleaned landmark availability is a visibility proxy.
Worn task lanes and complete stride cycles used only to audit coverage."""
import sys,os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import h5py
import numpy as np
import pandas as pd
from common import ROOT,plt,colors,save
from preprocessing.imu.movement_phase.data import read_trial
from preprocessing.imu.movement_phase.algorithms import extract
from imu_feature_math import temporal_features
from sensor_reconstruction.track_fusion.tracking.shared.inputs import read_clock,CAMERAS
HERE=Path(__file__).resolve().parent
P=HERE/'private'
OUT=Path(os.environ['VIRTUAL_IMU_STUDY_STORE'])/'outputs'
def runs(t,ok,ids,gap):
    keep=np.flatnonzero(ok)
    if not len(keep): return []
    breaks=(np.diff(keep)>1)|(np.diff(t[keep])>gap)|(np.diff(ids[keep])!=0)
    return [(t[g[0]],t[g[-1]]) for g in np.split(keep,np.flatnonzero(breaks)+1) if len(g)>1]
def union(spans):
    result=[]
    for a,b in sorted(spans):
        if b<=a: continue
        if result and result[-1][1]>=a:
            result[-1]=(result[-1][0],max(result[-1][1],b))
        else: result.append((a,b))
    return result
def one(r):
    w=read_trial(r['aligned'])
    phase=extract(w)
    t=w['video_t']
    assert np.all(np.diff(t)>0)
    straight=runs(t,(phase['lanes']['task']=='straight_walking')&w['valid'],np.zeros(len(t)),1.5/w['fs'])
    cycles=[dict(side=x['side'],value=x['value'],a=np.interp(x['start_s'],w['t'],t),b=np.interp(x['end_s'],w['t'],t))
            for x in temporal_features(w,phase) if x['feature']=='stride_time']
    subject=r['subject']
    def clock(c): return read_clock(f"{subject}_walk_6min_{c}")[:2]
    base,e=clock(r['camera'])
    report,stretches,allviews,conservative=[],[],[],[]
    def record(cam,spans,err,status):
        segments=[(max(a,u),min(b,v)) for a,b in spans for u,v in straight if max(a,u)<min(b,v)]
        longest=max([b-a for a,b in segments],default=0)
        strides=[]
        for a,b in segments:
            counts=[sum(x['a']>=a and x['b']<=b and x['side']==side for x in cycles) for side in ['left','right']]
            stretches.append(dict(subject=subject,camera=cam,start=a,end=b,left=counts[0],right=counts[1]))
            strides.append(min(counts))
        report.append(dict(subject=subject,camera=cam,status=status,clock_bound=err,
            visible_s=sum(b-a for a,b in spans),straight_s=sum(b-a for a,b in segments),
            longest_s=longest,max_bilateral=minmax(strides),record_s=t[-1]-t[0]))
    for c in CAMERAS:
        path=Path(r['pose']).parents[2]/c/'walking'/'pose_clean.h5'
        origin,err=clock(c)
        off,bound=(0,0) if c==r['camera'] else (origin-base,err+e)
        if not path.is_file() or not np.isfinite(off+bound):
            record(c,[],np.nan,'no pose' if not path.is_file() else 'no clock')
            continue
        with h5py.File(path) as f:
            ts=f['timestamps'][:]+off
            ids=f['track_id'][:]
            land=np.isfinite(f['keypoints/clean_xy'][:,:23]).all(2)
        assert np.all(np.diff(ts)>0)
        ok=(ids>=0)&land[:,:5].any(1)&land[:,5:17].all(1)&land[:,17:20].any(1)&land[:,20:23].any(1)
        spans=union([(max(t[0],a),min(b,t[-1])) for a,b in runs(ts,ok,ids,.051)])
        allviews.extend(spans)
        conservative.extend((a+bound,b-bound) for a,b in spans)
        record(c,spans,bound,'ok')
    record('union',union(allviews),np.nan,'proxy')
    record('eroded',union(conservative),np.nan,'proxy')
    np.savez(P/f'{subject}.npz',t=t,straight=straight,cycles=pd.DataFrame(cycles).reindex(columns=['a','b','value','side']).to_records(index=False),
             union=np.asarray(union(allviews)).reshape(-1,2),eroded=np.asarray(union(conservative)).reshape(-1,2))
    return report,stretches
def minmax(x): return max(x,default=0)
if __name__=='__main__':
    P.mkdir(exist_ok=True)
    inv=pd.concat([pd.read_csv(OUT/s/'task_inventory.csv') for s in ['pilot_20261027','main_clock_checked_20261027']])
    jobs=inv[inv.task.eq('walk')].to_dict('records')
    if not any(x['subject']=='Sub021' for x in jobs):
        ref=pd.read_csv(OUT/'paper_alltracker/visible_intervals.csv').query("subject=='Sub021' and task=='walk'").iloc[0]
        jobs.append(dict(subject=ref.subject,pose=ref.pose,camera=ref.reference_camera,aligned=ref.aligned))
    assert len(set(j['subject'] for j in jobs))==len(jobs)==40
    with ProcessPoolExecutor(8) as pool: result=list(pool.map(one,jobs))
    table=pd.DataFrame([x for a,b in result for x in a])
    table.to_csv(P/'coverage.csv',index=False)
    pd.DataFrame([x for a,b in result for x in b]).to_csv(P/'stretches.csv',index=False)
    assert (table.straight_s<=table.visible_s+1e-6).all() and (table.visible_s<=table.record_s+1e-6).all()
    wide=table.pivot(index='subject',columns='camera',values='straight_s')
    assert (wide.union+1e-5>=wide.drop(columns='union').max(axis=1)).all()
    valid=table[table.status.isin(['ok','proxy'])]
    summary=valid.groupby('camera').agg(n=('subject','size'),visible_s=('visible_s','median'),straight_s=('straight_s','median'),
        longest_s=('longest_s','median'),max_bilateral=('max_bilateral','median'),five=('max_bilateral',lambda x:(x>=5).sum()))
    print(summary,table.groupby(['camera','status']).size())
    summary.to_csv(HERE/'coverage.csv')
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    names=[*CAMERAS,'union','eroded']
    for ax,key,label in zip(axes,['straight_s','max_bilateral'],['Straight walking (s)','Best stretch (strides per side)']):
        ax.boxplot([valid.loc[valid.camera==n,key] for n in names],vert=False,labels=names,medianprops={'color':colors[1]})
        ax.set_xlabel(label)
    axes[1].axvline(5,ls=':',color=colors[0])
    save(fig,HERE/'coverage.png')
