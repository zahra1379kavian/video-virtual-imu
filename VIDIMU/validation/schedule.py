"""Give each CUDA card to one of our three already loaded validation workers at a time.

Use only with the pose.py, body.py and refine_body.py PIDs of this invocation.
Resumes the workers on exit. The simpler run.sh does not need this pilot scheduler.
"""
from paths import VENDOR, HERE, ids, WORK
from pathlib import Path
import signal,sys,time,os

def main():
    gpu=int(sys.argv[1])
    procs=list(map(int,sys.argv[2:]))
    clips=ids()[gpu::2]
    names=['pose.py','body.py','refine_body.py']
    def owned(i):
        p=Path('/proc')/str(procs[i])
        try:
            return (p/'cwd').resolve() == (VENDOR/"GVHMR" if i==1 else HERE).resolve() and (p/'cmdline').read_bytes().split(b'\0')[-4:-1]==[names[i].encode(),str(gpu).encode(),b'2']
        except FileNotFoundError:
            return False
    def change(i,sig):
        if owned(i): os.kill(procs[i],sig)
    assert len(procs)==3 and all(owned(i) for i in range(3)), procs
    def count(i):
        return sum((WORK/fmt.format(c)).exists() for c in clips for fmt in (['pose/{}.npz','gvhmr/{}/hmr4d_results.pt','htd/{}/done'][i],))
    last=None
    def dispatch(i,goal):
        nonlocal last
        if not owned(i) or count(i)>=goal:return
        for other in range(3):
            if other!=i:change(other,signal.SIGSTOP)
        change(i,signal.SIGCONT)
        print(time.ctime(),gpu,names[i],count(i),goal,flush=True)
        last=i
        while owned(i) and count(i)<goal:time.sleep(1)
        if count(i)<goal:raise RuntimeError(f'{names[i]} ended before target {goal}')
    try:
        dispatch(2,5)
        for goal in range(13,len(clips)+1,13):
            for i in range(3):dispatch(i,goal)
        assert all(count(i)==len(clips) for i in range(3))
        print('completed',len(clips),flush=True)
    finally:
        for i in range(3):change(i,signal.SIGCONT)

if __name__=='__main__':main()
