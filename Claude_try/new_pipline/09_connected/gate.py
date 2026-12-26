"""Do not fit a connected-body model unless Stage A first meets every prerequisite."""
from pathlib import Path
import pandas as pd
from common import ROOT,save,plt,colors
H=Path(__file__).resolve().parent
def read(rel):return pd.read_csv(ROOT/rel)
if __name__=='__main__':
    t=read('02_tracker/bench.csv')
    assert t.groupby('method').stimulus.nunique().eq(6).all() and len(t)==240
    assert t.passed.notna().all() and t.passed.dtype==bool
    checks=t.groupby(['method','stimulus']).passed.all().unstack()
    checks.to_csv(H/'tracker_eligibility.csv')
    core=read('03b_uncertainty/gate.csv')
    raw=read('03b_uncertainty/recorder/gate.csv')
    assert len(raw)==len(core)==80
    f=read('11_evaluation/gates.csv')
    assert len(f)==1 and not f.isna().any().any() and (f.dtypes==bool).all()
    f=f.iloc[0]
    rows=[('T2   Segment LK',int(checks.loc['segment_lk'].sum()),6),('T2   Eligible trackers',int(checks.all(axis=1).any()),1),
        ('T3   Cached',int(core.passed.sum()),80),('T3   Recorder',int(raw.passed.sum()),80),
        ('T4   Features',sum(int(f[k]) for k in ['complete_keys','standing','chair_velocity','preservation']),4),
        ('T5   Orientation',int(f.gyro)+int(f.turning),2)]
    summary=pd.DataFrame(rows,columns=['test','passed','required'])
    summary['met']=summary.passed==summary.required
    summary.to_csv(H/'prerequisites.csv',index=False)
    # T2 segment LK tests the similarity fit on a moving texture only.
    eligible=bool(summary.met.all() and 'segment_lk' in checks.index and checks.loc['segment_lk'].all())
    (H/'decision.txt').write_text('T9 withheld. No validated Stage A chain. See prerequisites.csv.\n' if not eligible else 'Ready for T9.\n')
    print(summary.to_string(index=False), 'T9 authorized',eligible)
    fig,ax=plt.subplots(figsize=(8,3.5),layout='constrained')
    ax.barh(summary.test,summary.passed/summary.required,color=[colors[2] if x else colors[1] for x in summary.met])
    for i,(_,x,n) in enumerate(rows):ax.text(x/n+.02,i,f'{x}/{n}',va='center')
    ax.set(xlim=(0,1.22),xticks=[0,.25,.5,.75,1],xlabel='Fraction of required checks passed')
    save(fig,H/'prerequisites.png')
