"""T2 addendum. Same LK flow, reverse check, cutoffs, five-frame reseeding,
and similarity estimate as in 02b. A rigid texture fills the frame so the point
mask is a square. No pose or mesh oracle and no background to subtract."""
from pathlib import Path
import sys
import numpy as np,cv2
from bench import P
sys.path.insert(0,str(P.parents[1]/'02b_recorder'))
from track import flow,robust
def run(k):
    video=np.load(P/f'video{k}.npy',mmap_mode='r')
    cv2.setNumThreads(1)
    steps=np.zeros((len(video),2))
    n=np.zeros(len(video),int)
    start=np.array([160.,160.])
    centre=start.copy()
    shift=np.zeros(2)
    for j,f in enumerate(video):
        frame=cv2.cvtColor(f,cv2.COLOR_RGB2GRAY)
        if j:
            if len(x):
                q,valid,err,fb=flow(prev,frame,x,np.broadcast_to(shift,x.shape))
                keep=valid&(fb<=.7)&(err<27)&(q>=0).all(1)&(q<320).all(1)
                fit=robust(x[keep],q[keep],centre) if keep.sum()>=4 else None
                if fit is not None:
                    shift=fit[0][:2]
                    steps[j]=shift
                    centre+=shift
                    n[j]=keep.sum()
                else:shift=np.zeros(2)
                x=q[keep]
            else:shift=np.zeros(2)
        if j%5==0 or not len(x):
            mask=np.zeros_like(frame)
            cx,cy=np.rint(centre).astype(int)
            mask[max(0,cy-57):cy+57,max(0,cx-57):cx+57]=255
            a=cv2.goodFeaturesToTrack(frame,48,.002,9,mask=mask)
            x=a.reshape(-1,2) if a is not None else np.empty((0,2))
            if not j:n[j]=len(x)
        prev=frame
    np.savez(P/f'segment{k}.npz',delta=np.cumsum(steps,axis=0),count=n)
    print(k,n.min(),(n>=4).mean(),steps.sum(0))
if __name__=='__main__':
    for k in range(6):run(k)
