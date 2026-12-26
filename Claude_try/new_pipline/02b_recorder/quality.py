from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np,pandas as pd
from common import save,plt,colors
P=Path(__file__).resolve().parent/'private'
def summarize(p):
    with np.load(p) as d:
        t=d['times']
        a=d['points']
        fits=d['fits']
        valid=a[:,6]>0
        kept=a[:,7]>0
        assert np.all(np.diff(t)>0) and np.all(valid>=kept)
        assert np.max(a[kept,9],initial=0)<=.70001 and np.max(a[kept,8],initial=0)<27
        assert np.all((fits[:,:,4]>=4)|np.isnan(fits[:,:,0]))
        sites=kept&(a[:,1]<15)
        return dict(key=p.stem,n=len(t),dt=np.median(np.diff(t)),gaps=(np.diff(t)>.051).sum(),
            n_points=(a[:,1]<15).sum(),accepted=sites.sum(),rejected=int(d['rejected']),fit_fraction=np.isfinite(fits[:,:15,0]).mean(),
            bg=np.isfinite(fits[:,15:,0]).any(1).mean(),fb=np.nanmedian(a[sites,9]),residual=np.nanmedian(a[sites,10]),
            registration=float(d['registration']/d['trunk']))
if __name__=='__main__':
    inv=pd.read_csv(P/'inventory.csv')
    inv['key']=inv.clip_id+'__'+inv.camera
    with ProcessPoolExecutor(8) as pool:
        df=pd.DataFrame(pool.map(summarize,sorted(p for p in (P/'tracks').glob('*.npz') if '.tmp.' not in p.name))).merge(inv,on='key',validate='one_to_one')
    df.to_csv(P/'quality.csv',index=False)
    tab=df.groupby(['main','timebase']).agg(views=('n','size'),frames=('n','sum'),dt=('dt','median'),gaps=('gaps','sum'),points=('n_points','sum'),accepted=('accepted','sum'),fb=('fb','median'),residual=('residual','median'),registration=('registration','median'),fit_fraction=('fit_fraction','median'),bg=('bg','median'))
    print(tab.to_string(),df.describe().T.to_string())
    tab.to_csv(P.parent/'quality.csv')
    fig,ax=plt.subplots(1,2,figsize=(9,3.5),layout='constrained')
    for j,(name,g) in enumerate(df.groupby('main')):
        label='Primary' if name else 'Additional'
        ax[0].scatter(g.registration,g.fit_fraction,s=9,alpha=.5,color=colors[j],label=label)
        ax[1].scatter(g.fb,g.residual,s=9,alpha=.5,color=colors[j])
    ax[0].set(xlabel='Registration error / torso length',ylabel='Site fit fraction')
    ax[1].set(xlabel='Forward–backward error (px)',ylabel='Point fit residual (px)')
    ax[0].legend()
    save(fig,P.parent/'points.png')
