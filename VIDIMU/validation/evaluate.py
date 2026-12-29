"""Paired scoring of virtual IMUs and measured VIDIMU orientations. Predictions are read-only."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline
import movement
from scipy.spatial.transform import Rotation, Slerp
import stride_peaks
import vimu
from paths import HERE,WORK,ids

FS=50
MODEL='htd_quiet_dn'
METHODS=['gv',MODEL]
SOURCES=['worn',*METHODS]
REGIONS=['Lumbar','Thighs','Shanks','Upper trunk','Upper arms','Wrists']
ZONES={0:REGIONS[0],3:REGIONS[1],4:REGIONS[1],5:REGIONS[2],6:REGIONS[2],
       1:REGIONS[3],9:REGIONS[4],10:REGIONS[4],11:REGIONS[5],12:REGIONS[5]}
TASKS=dict(zip([f'A{i:02d}' for i in range(1,14)],
    ['Forward walk','Backward walk','Line walk','Chair rises','Move bottle, R','Move bottle, L',
     'Drink, R','Drink, L','Build tower','Throw and catch','Reach, R','Reach, L','Tear paper']))
GROUPS=['Walking','Chair rises','Arm tasks']
GAIT=['Stride time (s)','Stride SD (ms)','Stride CV (%)']
ARM=['Wrist RMS (rad/s)','Wrist P95 (rad/s)','Wrist tilt range (°)']
PRIVATE=HERE/'private'

def rot(q):
    return Rotation.from_quat(q[..., [1,2,3,0]])

def derivative(r):
    """Centered rotation-vector derivative, resolved in the local sensor frame (rad/s)."""
    vel=(r[2:]*r[:-2].inv()).as_rotvec()*(FS/2)
    return r[1:-1].inv().apply(vel)

def tilt(r):
    return np.rad2deg(np.arccos(np.clip(r.as_matrix()[:,2,2],-1,1)))

def change(r):
    k=FS//2
    return np.rad2deg((r[k:]*r[:-k].inv()).magnitude())

def corr(x,y):
    return np.corrcoef(x,y)[0,1] if min(x.std(),y.std())>1.e-10 else np.nan

def gait(gyr,t):
    vals=np.array([x[2] for x in stride_peaks.strides(gyr,t,FS)])
    kept=vals
    if len(vals):
        m=np.median(vals)
        kept=vals[np.abs(vals-m)<=3*max(1e-3,1.4826*np.median(np.abs(vals-m)))]
    if len(kept)<10:
        return [np.nan]*3,len(vals),len(kept)
    sd=kept.std(ddof=1)
    return [kept.mean(),1000*sd,100*sd/kept.mean()],len(vals),len(kept)

def features(c,t,motion):
    """Extract independent per-source, per-side measurements before matching."""
    a=c[4:7]
    rows=[]
    for source in SOURCES:
        def add(site,group,labels,values,**note):
            for feat,value in zip(labels,values):
                rows.append(dict(source=source,site=site,group=group,feature=feat,value=value,**note))
        if a<='A04':
            rows.extend(row|dict(source=source,group=GROUPS[int(a=='A04')]) for row in movement.paired(c,t,motion,source))
            if a<'A04':
                for i in [5,6]:
                    vals,count,kept=gait(motion[i][source]['gyr'],t)
                    add(vimu.NAMES[i],'Mid-swing',GAIT,vals,events=count,kept=kept)
        else:
            sides=[12] if a in ('A05','A07','A11') else [11] if a in ('A06','A08','A12') else [11,12]
            for i in sides:
                wrist=motion[i][source]
                speed=np.linalg.norm(vimu.band(wrist['gyr'],FS,.1,6),axis=1)
                add(vimu.NAMES[i],GROUPS[2],ARM,[np.sqrt(np.mean(speed**2)),np.percentile(speed,95),
                    np.ptp(np.percentile(wrist['tilt'],[5,95]))])
    return rows

def one(c):
    s,a,_=c.split('_')
    with np.load(WORK/'reference'/(c+'.npz')) as f:
        ref=dict(f)
    pred={}
    predicted_acc={}
    for method in METHODS:
        with np.load(WORK/'signals'/method/(c+'.npz')) as f:
            assert list(f['sites'])==vimu.NAMES
            pred[method]={k:f[k] for k in ('t','gyr','quat')}
            trunk=0 if a<='A04' else 1
            valid=(f['t']>=.25)&(f['t']<=f['t'][-1]-.25)
            acc=vimu.band(f['acc'][trunk,valid],FS,.1,6)
            predicted_acc['acc_rms_'+method]=np.sqrt(np.mean(np.sum(acc**2,axis=1)))
            if method==MODEL:
                meta={k:float(f[k]) for k in ('height_m','gated','views','replaced','stretches')}
    with np.load(WORK/'pose'/(c+'.npz')) as f:
        assert int(ref['frames'])==len(f['pts'])
        meta.update(pose_valid=np.isfinite(f['clean'][:,:17]).all(2).mean(),
                    det_valid=(f['det_score']>.15).mean(),pts_span=f['pts'][-1])
    vt=pred[MODEL]['t']
    np.testing.assert_array_equal(vt,pred['gv']['t'])
    base=dict(clip=c,subject=s,task=a)
    offset=int(ref['shift'])/30
    qt=np.arange(len(ref['quat']))/FS
    # Sample predictions on the unchanged worn grid, after shifting the video time origin.
    t=qt-offset
    keep=(t>=.25)&(t<=vt[-1]-.25)&(qt>=.25)&(qt<=qt[-1]-.25)
    video=t[keep]
    assert len(video)>=FS*2.5
    meta.update(**base,**predicted_acc,paired_s=len(video)/FS,video_start=video[0],video_end=video[-1])
    waves,orient=[],[]
    motion={}
    for j,i in enumerate(ref['sites']):
        key=base|dict(site=vimu.NAMES[i],region=ZONES[i],reference=ref['names'][j])
        worn=rot(ref['quat'][:,j])
        step=np.rad2deg((worn[1:]*worn[:-1].inv()).magnitude())
        calibrated=worn[keep]*rot(ref['q0'][j]).inv()
        wgyro=derivative(worn)[keep[1:-1]]
        wt,wc=tilt(calibrated),change(calibrated)
        motion[i]={'worn':dict(gyr=wgyro,tilt=wt,r=calibrated,anatomical=rot(ref['q0'][j]).apply(wgyro))}
        for method,d in pred.items():
            vg=CubicSpline(vt,d['gyr'][i])(video)
            vr=Slerp(vt,rot(d['quat'][i]))(video)
            ht,hc=tilt(vr),change(vr)
            motion[i][method]=dict(gyr=vg,tilt=ht,r=vr,anatomical=vg)
            orient.append(key|dict(method=method,tilt_mae=np.mean(np.abs(wt-ht)),tilt_r=corr(ht,wt),
                      turn_mae=np.mean(np.abs(wc-hc)),turn_r=corr(hc,wc),tilt_bias=np.mean(ht-wt),
                      unchanged=np.mean(step<1e-5),max_step=step.max(),
                      turn_bias=np.mean(hc-wc),worn_turn=wc.mean()))
            for period in ['all','post_sync']:
                idx=np.ones(len(video),bool) if period=='all' else (video>=6.5)&(qt[keep]>=6.5)
                if idx.sum()<2.5*FS:continue
                for band,(lo,hi) in vimu.BANDS.items():
                    if period=='post_sync' and band!='full': continue
                    x,y=vimu.band(vg[idx],FS,lo,hi),vimu.band(wgyro[idx],FS,lo,hi)
                    score=vimu.scores(vimu.cross_half(x,y),y)
                    if a<='A04':
                        score['r_anatomical']=vimu.scores(x,rot(ref['q0'][j]).apply(y))['r']
                    # A rotation-invariant scalar check without fitting sensor axes.
                    speed_r=corr(np.linalg.norm(x,axis=1),np.linalg.norm(y,axis=1))
                    waves.append(key|score|dict(method=method,band=band,period=period,
                                                   speed_r=speed_r,seconds=idx.sum()/FS))
    feature=[row|base for row in features(c,video,motion)]
    return waves,orient,feature,meta

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--ready',action='store_true')
    args=p.parse_args()
    clips=[c for c in ids() if (WORK/'signals'/MODEL/(c+'.npz')).is_file()]
    assert args.ready or ids()==clips
    dest=PRIVATE/'pilot' if args.ready else PRIVATE
    dest.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(7) as pool:
        outputs=list(pool.map(one,clips))
    for j,name in enumerate(['waveforms','orientation','measurements','trials']):
        data=pd.DataFrame([line for x in outputs for line in x[j]] if j!=3 else [x[j] for x in outputs])
        if j==3:
            info=pd.read_json(WORK/'reference/alignment.json')
            data=data.merge(info,on='clip',validate='one_to_one')
        data.to_pickle(dest/(name+'.pkl'))
        print(name,len(data))
