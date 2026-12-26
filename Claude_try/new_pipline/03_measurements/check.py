import numpy as np
from observe import innovation
t=np.arange(901)/30.
x=np.stack([.7+.04*np.sin(2*np.pi*2*t),.3*np.ones_like(t),3+t/10],-1)[:,None]
P=np.tile(np.eye(3)[:2],(len(t),1,1))
z=x[:,0,2]/1500
for amp in (0.,.001):
    truth=amp*np.sin(2*np.pi*4*t)
    a=x[:,:,:2].copy()
    a[:,0,0]+=truth
    u=a/z[:,None,None]+np.array([1344,760])
    d=innovation(t,x,P,z,t,None,np.diff(u,axis=0,prepend=u[:1]),np.ones(u.shape[:2],bool),u)
    err=np.max(abs(np.cumsum(d[:,0,0])-truth))
    assert err<1e-10
    print('4 Hz, amplitude (m)',amp,'max cumulative error (m)',err)
