"""Independent CPU and Metal/CUDA checks of the stage A position update.
Local orthographic basis is orthonormal. High-frequency unobserved depth is penalized toward zero."""
import sys,numpy as np,torch
def check(device):
    rng=np.random.default_rng(212)
    R=np.linalg.qr(rng.normal(size=(4096,3,3)))[0]
    p=R[:,:2]
    n=R[:,2:]
    x=rng.normal(size=(4096,3,1))
    u=rng.normal(size=(4096,2,1))
    b,w,z=rng.uniform(.02,2,(3,len(p),1,1))
    eye=np.eye(3)
    lhs=b*eye+w*(p.transpose(0,2,1)@p)+z*(n.transpose(0,2,1)@n)
    rhs=b*x+w*(p.transpose(0,2,1)@u)
    truth=np.linalg.solve(lhs,rhs)
    x,u,p,n,b,w,z=[torch.as_tensor(a.copy(),device=device,dtype=torch.float32) for a in (x,u,p,n,b,w,z)]
    y=x+(w/(b+w))*(p.transpose(1,2)@(u-p@x))-(z/(b+z))*(n.transpose(1,2)@(n@x))
    assert y.device.type==device
    err=np.max(np.abs(y.cpu().numpy()-truth))
    assert err<5e-6
    print('4096 single-view systems',device,torch.__version__,'max abs error',err)
if len(sys.argv)==1: raise SystemExit("choose cpu, cuda or mps")
for device in sys.argv[1:]: check(device)
