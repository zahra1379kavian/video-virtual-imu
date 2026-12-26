"""Check wide vs narrow offset consistency only. Both use the same video."""
import pandas as pd
import numpy as np
import vimu
from pathlib import Path
from clocks import accepted
from common import save,plt,colors
H=Path(__file__).resolve().parent
s=pd.read_csv(vimu.PRIVATE/'checks/sync_cameras.csv')
a=s[s.source.eq('refined')&s.narrow_peak.ge(.3)&s.narrow_lag_s.abs().le(.2)&s.wide_lag_s.notna()].copy()
err=1000*(a.wide_lag_s-a.narrow_lag_s).abs()
rows=[]
fig,ax=plt.subplots(figsize=(7,3.6),layout='constrained')
for i,label in enumerate(['original','relaxed','added only']):
    keep=(a.wide_peak>=.3)&(a.wide_lag_s.abs()<=2.2)&((a.wide_peak-a.wide_second)>=np.where(a.task.eq('walk'),.04 if i else .05,.12 if i else .15))
    b=accepted(i!=0)
    if i==0: old=keep.copy()
    if i==2:
        keep=keep&~old
        b=b.loc[~b.index.isin(accepted(False).index)]
    d=err[keep].sort_values().to_numpy()
    rows.append(dict(setting=label,accepted_groups=len(b),refined_diagnostic_n=len(d),within10=(d<=10).sum(),within50=(d<=50).sum(),
                     median_ms=np.median(d) if len(d) else None,max_ms=max(d,default=np.nan)))
    if len(d): ax.step(d,np.arange(1,len(d)+1)/len(d),where='post',label=label,color=colors[i])
ax.set(xlabel='Absolute disagreement (ms)',ylabel='Cumulative proportion',xscale='symlog')
ax.axvline(10,c='k',ls=':')
ax.legend()
save(fig,H/'clock.png')
print(pd.DataFrame(rows))
pd.DataFrame(rows).to_csv(H/'clock.csv',index=False)
