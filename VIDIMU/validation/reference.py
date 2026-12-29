"""Independent reference preparation. Uses the authors' original synchronization functions."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import json
import numpy as np
from paths import HERE, WORK, ids
sys.path.insert(0,str(HERE.parent/'vidimu-tools'))
from utils import syncUtilities as sync, signalProcessing as signal, fileProcessing as file

LOWER = dict(pelvis_imu=0,femur_r_imu=4,tibia_r_imu=6,femur_l_imu=3,tibia_l_imu=5)
UPPER = dict(torso_imu=1,humerus_r_imu=10,radius_r_imu=12,humerus_l_imu=9,radius_l_imu=11)
PUBLISHED = {'S40_A01_T01':0,'S41_A01_T02':-4,'S42_A01_T01':-3,'S44_A01_T01':1}

def one(c):
    folder=WORK/'inputs'/c
    s,a,t=c.split('_')
    mot,csv=file.readMOTandCSV(str(folder),s,a,t)
    joint,bones=sync.getMainJointFromMotAndMainBonesFromCSV(mot,csv,a)
    x=signal.downsampleSignal(file.getJointAngleMotAsNP(mot,joint),50,30)
    y=signal.fill_nan(file.getJointAngleCsvAsNP(bones))
    x,y=[signal.centerSignalInMean(signal.applyMovingAverageFilter(arr),samples=195) for arr in (x,y)]
    before,ni,ri,bi,nv,rv,bv=sync.getSamplesToSynchronize(x,y,maxshift=15,fitlength=180)
    shift=int(ni if bi else -nv if bv else 0)
    if c in PUBLISHED:
        assert shift==PUBLISHED[c]
    lines=(folder/(c+'.sto')).read_text().splitlines()
    mapping=LOWER if a<='A04' else UPPER
    names=lines[5].split()[1:]
    assert names==list(mapping) and lines[0]=='DataRate=50', (c,names)
    arr=np.loadtxt([line.replace(',',' ') for line in lines[6:]])
    assert arr.shape==(len(mot),21) and np.isfinite(arr).all(), (c,arr.shape,len(mot))
    np.testing.assert_allclose(arr[:,0],np.arange(len(arr))/50,atol=1e-5)
    q=arr[:,1:].reshape(len(arr),5,4)
    np.testing.assert_allclose(np.linalg.norm(q,axis=-1),1,atol=1e-4)
    # The authors' .mot loader removes the separate N-pose. Do the same for quaternions.
    np.savez(WORK/'reference'/(c+'.npz'),q0=q[0],quat=q[1:],sites=list(mapping.values()),
             names=names,shift=shift,frames=len(csv))
    return dict(clip=c,frames=len(csv),movement_samples=len(q)-1,
                duration_gap_s=round(len(csv)/30-(len(q)-1)/50,6),
                shift_frames=shift,joint=joint,rmse_before=float(before),
                rmse_after=float(ri if bi else rv if bv else before))

if __name__=='__main__':
    out=WORK/'reference'
    out.mkdir(exist_ok=True)
    with ProcessPoolExecutor(6) as pool:
        meta=list(pool.map(one,ids()))
    (out/'alignment.json').write_text(json.dumps(meta,indent=2,allow_nan=False)+'\n')
    print(len(meta),sum(d['frames'] for d in meta),'frames')
    for k in ('shift_frames','duration_gap_s','rmse_after'):
        print(k,np.percentile([d[k] for d in meta],[0,25,50,75,100]))
