"""Controlled 30 s 30 fps HEVC translations on a study texture, at source pixel spacing.
Linear superposition stresses small and large motion. Block inference for memory-limited trackers.
No patient frames in aggregate outputs."""
import sys,os,json,subprocess
from pathlib import Path
from functools import partial
import cv2, numpy as np, pandas as pd, h5py
import vimu
from common import plt,save,colors
H=Path(__file__).resolve().parent
P=H/'private'
U=Path(os.environ['VIRTUAL_IMU_STUDY_STORE'])/'upstream'
sys.path[:0]=[str(P/'pkg'),str(P/'cowtracker2'),str(U/'co-tracker')]
freq=np.array([.1,.5,1.7,3.,6.])
def amplitude(k):
    return [np.zeros(5),np.full(5,.01),np.full(5,.1),np.ones(5),np.array([0.,0.,0.,25.,0.]),np.array([.01,.1,1.,25.,.5])][k]
t=np.arange(901)/30.
sine=np.sin(2*np.pi*t[:,None]*freq)

cv2.setNumThreads(1)
def texture():
    # first archived development chair rise, mid-recording central trunk crop
    r=vimu.catalog('development').query("task=='sit_to_stand'").iloc[0]
    meta=json.loads((Path(r.real_aligned_imu).parent/'alignment.json').read_text())['imu_camera_maps'][r.camera]
    src=meta['provenance']
    with h5py.File(meta['pose_source']) as f:
        i=np.argmin(abs(f['timestamps'][:]-7))
        x,y=np.rint(np.nanmean(f['keypoints/clean_xy'][i,[5,6,11,12]],0)).astype(int)
    cap=cv2.VideoCapture(src['source_file'])
    assert abs(cap.get(5)-30)<.02
    cap.set(1,round((src['source_start_s']+7)*30))
    ok,frame=cap.read()
    assert ok and frame.shape[:2]==(1520,2688)
    print('crop',x,y)
    image=frame[y-160:y+160,x-208:x+208].astype(float)
    assert image.shape==(320,416,3)
    cap.release()
    return image
def prepare(k):
    dx=sine@amplitude(k)
    image=texture()
    z=np.fft.fft(image,axis=1)
    video=np.empty((len(dx),320,320,3),np.uint8)
    for i,d in enumerate(dx):
        a=np.fft.ifft(z*np.exp(-2j*np.pi*np.fft.fftfreq(416)*d)[None,:,None],axis=1).real
        video[i]=np.rint(a[:,48:-48]).clip(0,255)
    # match codec, fps and approximate bits/pixel of 4.18 Mb/s recorder; not a bit-exact firmware emulator
    path=str(P/f'input{k}.mp4')
    subprocess.run(f'ffmpeg -y -loglevel error -f rawvideo -pix_fmt bgr24 -s 320x320 -r 30 -i - -c:v libx265 -pix_fmt yuv420p -b:v 105k -x265-params pools=4:log-level=error'.split()+[path],input=video.tobytes(),check=True)
    v=cv2.VideoCapture(path)
    for i in range(len(video)):
        ok,img=v.read()
        assert ok
        video[i]=img[:,:,::-1]
    np.save(P/f'video{k}.npy',video)
def estimate(method,k):
    import torch
    video=np.load(P/f'video{k}.npy')
    gray=np.stack([cv2.cvtColor(x,cv2.COLOR_RGB2GRAY) for x in video])
    mask=np.zeros_like(gray[0])
    mask[65:255,75:245]=255
    points=cv2.goodFeaturesToTrack(gray[0],48,.002,9,mask=mask).reshape(-1,2)
    assert len(points)>=8
    q=np.column_stack([np.zeros(len(points)),points]).astype('f')
    if method=='cow':
        from cowtracker2 import CoWTracker2,track_points
        model=CoWTracker2.from_pretrained(str(P/'cowtracker2.safetensors'))
        model.autocast_dtype=torch.float32
        model.window_len=model.window_stride=24
        model.window_memory=4
    if method=='co':
        from cotracker.predictor import CoTrackerPredictor
        path=Path(os.environ['VIRTUAL_IMU_FUSION_ARCHIVE'])/'Results/GVHMR_WIMUSim_enhancement/runs/step1/scaled_offline.pth'
        model=CoTrackerPredictor(checkpoint=str(path),offline=True).cuda().eval()
        model.model.forward=partial(model.model.forward,fmaps_chunk_size=12)
    if method=='all':
        sys.path.insert(0,str(U/'alltracker'))
        from nets.alltracker import Net
        model=Net(16,init_weights=False)
        model.load_state_dict(torch.load(U/'checkpoints/alltracker.pth',map_location='cpu',weights_only=True)['model'])
        model=model.cuda().eval()
    torch.manual_seed(1)
    with torch.inference_mode():
        if method=='lk':
            pred=lk(gray,points,None)
        elif method=='cow':
            out=track_points(model,video,q)
            pred=out['tracks']
            pred[~out['visible']]=np.nan
        else:
            chunks=[]
            # Each chunk re-queries estimated positions. No access to ground truth after frame zero.
            pos=points.copy()
            alive=np.ones(len(pos),bool)
            for a in range(0,900,100):
                clip=torch.from_numpy(video[a:a+101]).permute(0,3,1,2)[None].float()
                if method=='co':
                    q[:,1:]=pos
                    xy,vis=model(clip.cuda(),queries=torch.from_numpy(q)[None].cuda())
                    arr=xy[0].cpu().numpy()
                    arr[~vis[0].bool().cpu().numpy()]=np.nan
                else:
                    flow,vis,_,_=model.forward_sliding(clip,iters=4)
                    x,y=np.rint(pos).astype(int).clip(0,319).T
                    arr=pos+flow[0].cpu().numpy()[:,:,y,x].transpose(0,2,1)
                    valid=vis[0,:,1].cpu().numpy()[:,y,x]>.1
                    valid[0]=True
                    arr[~valid]=np.nan
                # Never count a re-query at a stale position as the same point.
                arr[:,~alive]=np.nan
                alive&=np.isfinite(arr[-1]).all(1)
                pos=np.where(alive[:,None],arr[-1],pos)
                chunks.append(arr[int(a>0):])
                print(method,a,flush=True)
            pred=np.concatenate(chunks)
    np.save(P/f'{method}{k}.npy',pred-points)
    if method!='lk':
        np.save(P/f'{method}_lk{k}.npy',lk(gray,points,pred)-points)
def lk(gray,points,initial):
    path=[points.copy()]
    for i in range(1,len(gray)):
        base=path[-1] if initial is None else points
        ok=np.isfinite(base).all(1)
        base=np.where(ok[:,None],base,points)
        init=None if initial is None else np.where(np.isfinite(initial[i]),initial[i],base).astype('f')
        p,st,err=cv2.calcOpticalFlowPyrLK(gray[i-1 if initial is None else 0],gray[i],base,init,winSize=(21,21),maxLevel=3,criteria=(3,30,.001),
            flags=0 if init is None else cv2.OPTFLOW_USE_INITIAL_FLOW)
        if initial is not None: ok &= np.isfinite(initial[i]).all(1)
        p[(st.ravel()==0)|~ok]=np.nan
        path.append(p)
    return np.stack(path)
def score():
    rows=[]
    fig,ax=plt.subplots(1,2,figsize=(11,4.5),layout='constrained')
    for name in ['lk','all','co','cow','all_lk','co_lk','cow_lk','segment_lk']:
        for k in range(6):
            amp=amplitude(k)
            dx=sine@amp
            if name=='segment_lk':
                with np.load(P/f'segment{k}.npz') as f:
                    y,n=f['delta'][:,0],f['count']
            else:
                a=np.load(P/f'{name}{k}.npy')[:,:,0]
                if name in ('all','co'):
                    for j in range(100,900,100):
                        assert not np.isfinite(a[j+1:,~np.isfinite(a[j])]).any(), 'stale point at block boundary'
                n=np.isfinite(a).sum(1)
                y=np.nanmedian(a,1)
            coverage=n>=4
            design=np.column_stack([np.ones(len(t)),t,sine,np.cos(2*np.pi*t[:,None]*freq)])
            beta=np.linalg.lstsq(design[coverage],y[coverage],rcond=None)[0]
            gain=np.hypot(beta[2:7],beta[7:])/np.where(amp>0,amp,np.nan)
            phase=np.degrees(np.arctan2(beta[7:],beta[2:7]))
            error=y-dx
            ok=coverage[1:]&coverage[:-1]
            residual=y-design@beta
            noise=np.sqrt(np.mean(np.diff(residual)[ok]**2))
            drift=abs(beta[1]*30)
            benchmark=bool(coverage.all() and noise<=.03 and drift<=.03 and np.all(((gain>=.9)&(gain<=1.1)&(abs(phase)<=10))|(amp==0)))
            # Pre-scoring safeguards against fitting away spurious static motion.
            step_rmse=np.sqrt(np.mean(np.diff(error)[ok]**2))
            spurious=np.hypot(beta[2:7],beta[7:])[amp==0]
            passed=bool(benchmark and step_rmse<=.03 and np.all(spurious<=.03))
            for i,(f,g,b) in enumerate(zip(freq,gain,amp)):
                rows.append(dict(method=name,stimulus=k,hz=f,px=b,gain=g,phase_deg=phase[i] if b else np.nan,
                    observed_px=np.hypot(beta[2+i],beta[7+i]),noise_px=noise,drift_px=drift,available=coverage.mean(),
                    min_points=n.min(),total_step_rmse=np.sqrt(np.mean(np.diff(error)[ok]**2)),passed=passed,benchmark=benchmark,
                    r=np.corrcoef(y[coverage],dx[coverage])[0,1] if k else np.nan))
            if k==3:
                ax[0].plot(t[coverage],error[coverage],lw=.8,label=name)
                ax[1].plot(freq,gain,'o-',ms=4,label=name)
    ax[0].set(xlabel='Time (s)',ylabel='Translation error (px)')
    ax[1].axhspan(.9,1.1,color='gray',alpha=.2)
    ax[1].set(xlabel='Frequency (Hz)',ylabel='Gain at 1 px per tone',xscale='log')
    ax[1].legend(fontsize=11,ncol=2)
    save(fig,H/'bench.png')
    df=pd.DataFrame(rows)
    df.to_csv(H/'bench.csv',index=False)
    print(df.groupby(['method','stimulus']).agg({'passed':'all','gain':'median','drift_px':'mean','noise_px':'mean','available':'mean'}).to_string())
if __name__=='__main__':
    for method in sys.argv[1:]:
        if method=='score': score()
        else:
            for k in [int(x) for x in __import__('os').environ.get('STIMULI','301245')]:
                print(method,k,flush=True)
                if method=='prepare': prepare(k)
                elif not (P/f'{method}{k}.npy').exists() or (method!='lk' and not (P/f'{method}_lk{k}.npy').exists()): estimate(method,k)
