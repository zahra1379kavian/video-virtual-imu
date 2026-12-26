"""T1. Full aligned walks. Cleaned landmark availability is a visibility proxy.
Worn task lanes and complete stride cycles used only to audit coverage."""
import sys,os,sync,vimu
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import h5py
from clocks import accepted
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
    # At worn time t the aligned video sample is earlier by the positive delay.
    t=w['video_t']-sync.lag_samples(r['clip_id'],w['fs'])/w['fs']
    assert np.all(np.diff(t)>0)
    straight=runs(t,(phase['lanes']['task']=='straight_walking')&w['valid'],np.zeros(len(t)),1.5/w['fs'])
    cycles=[dict(side=x['side'],value=x['value'],a=np.interp(x['start_s'],w['t'],t),b=np.interp(x['end_s'],w['t'],t))
            for x in temporal_features(w,phase) if x['feature']=='stride_time']
    subject=r['subject']
    def clock(c): return read_clock(f"{subject}_walk_6min_{c}")[:2]
    base,e=clock(r['camera'])
    short=[]
    extra=[]
    report,stretches,allviews,conservative=[],[],[],[]
    def record(cam,spans,err,status):
        segments=[(max(a,u),min(b,v)) for a,b in spans for u,v in straight if max(a,u)<min(b,v)]
        longest=max([b-a for a,b in segments],default=0)
        strides=[]
        total=np.zeros(2,int)
        for a,b in segments:
            counts=[sum(x['a']>=a and x['b']<=b and x['side']==side for x in cycles) for side in ['left','right']]
            stretches.append(dict(subject=subject,camera=cam,start=a,end=b,left=counts[0],right=counts[1]))
            total+=counts
            strides.append(min(counts))
        report.append(dict(subject=subject,camera=cam,status=status,clock_bound=err,
            visible_s=sum(b-a for a,b in spans),straight_s=sum(b-a for a,b in segments),
            longest_s=longest,left=total[0],right=total[1],max_bilateral=minmax(strides),record_s=t[-1]-t[0]))
    sc=accepted().query("task=='walk' and subject==@subject")
    primary=set(r['primary'])
    for c in CAMERAS:
        path=Path(r['pose']).parents[2]/c/'walking'/'pose_clean.h5'
        origin,err=clock(c)
        off,bound=(0,0) if c==r['camera'] else (origin-base,err+e)
        syncs=sc.loc[sc.camera==c,'offset_s']
        original=off
        if c in primary and np.isfinite(off+bound): original=off
        kind='reference' if c==r['camera'] else ('body OCR' if c in primary and np.isfinite(off+bound) else 'ocr')
        if c!=r['camera'] and len(syncs) and np.ptp(syncs)<=.05:
            off=float(syncs.median())
            bound=.05 # sensitivity only, not a validated error bound
            kind='track'
        if not path.is_file():
            record(c,[],np.nan,'no pose' if not path.is_file() else 'no clock')
            continue
        with h5py.File(path) as f:
            ts=f['timestamps'][:]+(off if np.isfinite(off) else 0)
            ids=f['track_id'][:]
            land=np.isfinite(f['keypoints/clean_xy'][:,:23]).all(2)
        assert np.all(np.diff(ts)>0)
        ok=(ids>=0)&land[:,:5].any(1)&land[:,5:17].all(1)&land[:,17:20].any(1)&land[:,20:23].any(1)
        raw=sum(b-a for a,b in runs(ts,ok,ids,.051))
        if not np.isfinite(off+bound):
            record(c,[],np.nan,'no clock')
            report[-1].update(native_visible_s=raw)
            continue
        spans=union([(max(t[0],a),min(b,t[-1])) for a,b in runs(ts,ok,ids,.051)])
        # Secondary sensitivity only, bridge <=0.12 s within the same track
        ix=np.flatnonzero(ok)
        if kind!='ocr': short.extend((max(t[0],a),min(t[-1],b)) for a,b in runs(ts[ix],np.ones(len(ix),bool),ids[ix],.12))
        extra.extend(spans)
        if kind!='ocr': allviews.extend(spans)
        if kind!='ocr': conservative.extend((a+bound,b-bound) for a,b in spans)
        record(c,spans,bound,'ok')
        report[-1].update(clock=kind,native_visible_s=raw,offset=off,diff_ocr_s=off-original,conflict=len(syncs)>1 and np.ptp(syncs)>.05)
    record('with OCR',union(extra),np.nan,'proxy')
    record('bridged',union(short),np.nan,'proxy')
    record('union',union(allviews),np.nan,'proxy')
    record('eroded',union(conservative),np.nan,'proxy')
    np.savez(P/f'{subject}.npz',t=t,straight=straight,cycles=np.array([(x['a'],x['b'],x['value'],x['side']) for x in cycles],dtype=[('a','f8'),('b','f8'),('value','f8'),('side','U8')]),
             union=np.asarray(union(allviews)).reshape(-1,2),eroded=np.asarray(union(conservative)).reshape(-1,2))
    return report,stretches
def minmax(x): return max(x,default=0)
if __name__=='__main__':
    P.mkdir(exist_ok=True)
    inv=pd.concat([pd.read_csv(OUT/s/'task_inventory.csv') for s in ['pilot_20261027','main_clock_checked_20261027']])
    jobs=inv[inv.task.eq('walk')].to_dict('records')
    cat=vimu.catalog().query("task=='walk'")
    if not any(x['subject']=='Sub021' for x in jobs):
        ref=pd.read_csv(vimu.PRIVATE/'views.csv').query("subject=='Sub021' and task=='walk'").iloc[0]
        jobs.append(dict(subject=ref.subject,pose=ref.pose))
    for j in jobs:
        g=cat[cat.subject.eq(j['subject'])]
        assert g.real_aligned_imu.nunique()==g.reference_camera.nunique()==1
        assert len(set(sync.lag_samples(cid) for cid in g.clip_id))==1
        j.update(primary=list(g.camera.unique()),aligned=g.real_aligned_imu.iloc[0],camera=g.reference_camera.iloc[0],clip_id=g.clip_id.iloc[0])
    assert len(set(j['subject'] for j in jobs))==len(jobs)==40
    with ProcessPoolExecutor(8) as pool: result=list(pool.map(one,jobs))
    table=pd.DataFrame([x for a,b in result for x in a])
    table.to_csv(P/'coverage.csv',index=False)
    pd.DataFrame([x for a,b in result for x in b]).to_csv(P/'stretches.csv',index=False)
    assert (table.straight_s<=table.visible_s+1e-6).all() and (table.visible_s<=table.record_s+1e-6).all()
    wide=table.pivot(index='subject',columns='camera',values='straight_s')
    assert (wide.union+1e-5>=wide.eroded).all()
    valid=table[table.status.isin(['ok','proxy'])]
    summary=valid.groupby('camera').agg(n=('subject','size'),left=('left','median'),right=('right','median'),visible_s=('visible_s','median'),straight_s=('straight_s','median'),
        longest_s=('longest_s','median'),max_bilateral=('max_bilateral','median'),five=('max_bilateral',lambda x:(x>=5).sum()))
    print(table.groupby('camera').native_visible_s.agg(['median','count']),table.record_s.describe())
    print(table.groupby('clock').diff_ocr_s.describe(),table.conflict.value_counts())
    print(summary,table.groupby(['camera','status']).size())
    summary.to_csv(HERE/'coverage.csv')
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    names=[*CAMERAS,'union','eroded','bridged']
    for ax,key,label in zip(axes,['straight_s','max_bilateral'],['Straight walking (s)','Best stretch (strides per side)']):
        ax.boxplot([valid.loc[valid.camera==n,key] for n in names],vert=False,labels=[f'{n} ({(valid.camera==n).sum()})' for n in names],medianprops={'color':colors[1]})
        ax.set_xlabel(label)
    axes[1].axvline(5,ls=':',color=colors[0])
    save(fig,HERE/'coverage.png')
