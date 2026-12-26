"""Synthetic test for multi-camera normal equations and weighted flags.
NumPy uses stacked least squares. Torch solves normal equations with batched
conjugate gradients for portable Metal support. No participant data."""
import sys
import numpy as np,torch
def run(device):
    rng=np.random.default_rng(30)
    N=4096
    I=np.broadcast_to(np.eye(3),(N,3,3))
    X=rng.normal(size=(N,3,1))
    intended=rng.normal(size=(N,3,1))
    poses=np.linalg.qr(rng.normal(size=(N,3,3)))[0]
    P1=poses[:,:2]
    P2=poses[:,1:]
    w1=rng.uniform(.01,5,(N,1,1))
    w2=rng.uniform(.01,3,(N,1,1))
    w2[:1024]=0
    a=rng.uniform(0,1,(N,1,1))
    a[1::2]=1.
    n=poses[:,2:]
    # Unit body-plane prior, depth split into (1-a) body and a zero-motion.
    G=np.concatenate([P1,np.sqrt(1.-a)*n,np.sqrt(a)*n,np.sqrt(w1)*P1,np.sqrt(w2)*P2],1)
    u=np.concatenate([P1@X,np.sqrt(1.-a)*n@X,np.zeros((N,1,1)),np.sqrt(w1)*P1@intended,np.sqrt(w2)*P2@intended],1)
    target=np.linalg.pinv(G)@u
    def tensor(x):return torch.tensor(np.ascontiguousarray(x),device=device,dtype=torch.float32)
    e,r,s,x,t,d,w,v=map(tensor,[I,P1,P2,X,intended,a,w1,w2])
    W=r.transpose(-1,-2)@r
    V=s.transpose(-1,-2)@s
    A=e+w*W+v*V
    rhs=(w*W+v*V)@(t-x)-d*((e-W)@x)
    p=res=rhs
    y=torch.zeros_like(p)
    for _ in range(6):
        Ap=A@p
        energy=(res*res).sum(1,keepdim=True)
        step=energy/(p*Ap).sum(1,keepdim=True).clamp_min(1.e-24)
        y=y+step*p
        res=res-step*Ap
        p=res+(res.square().sum(1,keepdim=True)/energy.clamp_min(1.e-24))*p
    observed=(y+x).cpu().numpy()
    error=abs(observed-target)
    one=X+w1/(1+w1)*(P1.transpose(0,2,1)@P1@(intended-X))-a*(n.transpose(0,2,1)@n@X)
    np.testing.assert_allclose(observed[:1024],one[:1024],rtol=0,atol=2.e-5)
    assert np.max(error)<2.e-5
    print(device,torch.__version__,N,'max abs error',float(error.max()),'dropout error',float(error[:1024].max()))
if len(sys.argv)<2:raise SystemExit('choose cpu, mps or cuda')
for device in sys.argv[1:]:run(device)
if __file__ not in ('-','<stdin>') and 'cpu' in sys.argv:
    from solve import system
    from observe import bands,filt
    from refine_a import weights,taper
    fs=128
    T=640
    rng=np.random.default_rng(31)
    x=.002*rng.normal(size=(T,15,3))
    R=np.broadcast_to(np.eye(3),(T,15,3,3))
    beta=np.zeros((3,16))
    beta[:,4:8]=-.5
    beta[1:,12:]=.72
    cams=[]
    for i in [2,0]:
        p=bands(.001*rng.normal(size=x.shape),fs)
        p[:,:,:,i]=0
        support=np.ones((T,15))
        if not i:support[:T//2]=0
        cams.append(dict(plane=p,support=support,normal=np.broadcast_to(np.eye(3)[i],(T,3)),quality=np.zeros((T,15,4))))
    actual,flags,m=system(cams,beta,x,R,fs)
    assert not m[:,:T//2].any() and m[:,T//2:].all()
    def prec(o):
        w=taper(weights(o,beta)[0],fs)
        return (w/(1-w))[...,None]
    b,c=map(prec,cams)
    normal=np.array([0,0,1.])
    den=1+b*(1-normal)+c*np.array([0,1,1])
    depth=beta[:,None,None,12:13]*normal
    target=(b*cams[0]['plane']+c*cams[1]['plane']-depth*bands(x,fs))/den
    np.testing.assert_allclose(filt(target.sum(0),fs,6).swapaxes(0,1),actual,atol=1.e-8)
    shares=np.stack([np.broadcast_to(1-depth,den.shape),den-1,np.broadcast_to(depth,den.shape)],-1)
    np.testing.assert_array_equal(shares.argmax(-1).transpose(0,2,1,3),flags)
    print('Production solve passed unequal measurements, dropout, coverage, axis labels')
