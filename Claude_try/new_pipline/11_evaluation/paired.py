"""Supplementary paired uncertainty after the primary gates. No tuning or new decision.
Use the same windows, estimable entries and aggregation as the main results.
Interval endpoints are pointwise. The ten methods and all features share the person draws.
"""
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import pandas as pd
import clinical as c
from common import save,plt,colors
H=Path(__file__).resolve().parent
METHODS=c.FULL
def summarize(data, labels, start):
    # data is (original+draws) x methods x stats
    out=[]
    for j,m in enumerate(METHODS):
        for i,metric in enumerate(labels):
            for measure,x in [('estimate',data[:,j,i]),('stage_minus_method',data[:,METHODS.index(c.CAND),i]-data[:,j,i])]:
                count=np.isfinite(x[1:]).sum()
                ci=np.nanquantile(x[1:],[.025,.975]) if count>.95*(len(x)-1) else [np.nan]*2
                out.append(start|dict(method=m,metric=metric,measure=measure,estimate=x[0],lo=ci[0],hi=ci[1],valid_draws=count))
    return out
def features():
    with TemporaryDirectory() as d:
        tab,arrays=c.run(c.pair(METHODS),'evaluation',METHODS,Path(d)/'rerun.csv')
    cols=['group','feature','method']
    old=pd.read_csv(H/'same.csv').set_index(cols).sort_index()
    new=tab.set_index(cols).sort_index()
    assert old.index.equals(new.index)
    for name in ['rho','icc','ratio','keys','n']:
        np.testing.assert_allclose(old[name],new[name],atol=1e-10,equal_nan=True)
    assert ((tab["keys"]==tab.expected)|(tab["keys"]==0)).all()
    out=[]
    for family in ['all','moving','standing']:
        keep=[a for (group,_),a in arrays.items() if family=='all' or group.startswith('sway')==(family=='standing')]
        # An undefined entry invalidates a replicate for that method and statistic.
        out+=summarize(np.mean(keep,axis=0),['rho','icc'],dict(family=family,entries=len(keep)))
    df=pd.DataFrame(out)
    df.to_csv(H/'feature_differences.csv',index=False)
    print(df.query("metric=='rho' and measure=='stage_minus_method' and method in ['body','rout','round2']").round(4))
def signals():
    raw=pd.read_pickle(H/'private/frozen.pkl')
    vals=['r','fixed','ratio','rmse']
    assert np.isfinite(raw[vals].to_numpy()).all()
    assert set(raw.method)==set(METHODS)
    k=['signal','region','band']
    assert not raw.duplicated(['signal','site','band','clip_id','method']).any()
    assert raw.groupby(['signal','site','band','clip_id']).size().eq(len(METHODS)).all()
    p=raw.groupby(k+['subject','method','task'])[vals].median().groupby(level=k+['subject','method']).mean()
    ref=pd.read_csv(H/'signal_summary.csv').set_index(k+['method'])
    out=[]
    for key,g in p.groupby(level=k):
        t=g.droplevel(k).unstack('method').sort_index()
        x=np.stack([t[mv][METHODS].to_numpy() for mv in vals],axis=2)
        assert np.isfinite(x).all()
        np.testing.assert_allclose(x.mean(0),ref.loc[key].loc[METHODS,vals],atol=1e-9)
        rng=np.random.default_rng(4818)
        ix=rng.integers(len(x),size=(5000,len(x)))
        data=np.concatenate([x.mean(0,keepdims=True),x[ix].mean(1)])
        out+=summarize(data,vals,dict(zip(k,key))|dict(people=len(x)))
    df=pd.DataFrame(out)
    df.to_csv(H/'wave_differences.csv',index=False)
    fig,ax=plt.subplots(1,3,sharex=True,sharey=True,figsize=(11.5,4.8),layout='constrained')
    z=df.query("measure=='stage_minus_method' and signal=='acc' and metric=='r'")
    for i,a in enumerate(ax):
        zone=z[z.band==['slow','mid','high'][i]]
        a.axvline(0,c='gray',ls=':',lw=.8)
        for j,m in enumerate(['body','recorder_atten','recorder_uniform','rout','round2']):
            x=zone[zone.method==m].set_index('region').loc[['trunk','arm','leg','foot']]
            y=np.arange(4)[::-1]-(j-2)*.135
            a.hlines(y,x.lo,x.hi,color=colors[j],lw=1.25)
            a.scatter(x.estimate,y,s=17,c=colors[j],label=['GVHMR','Depth only','Uniform','Report','Round two'][j])
        a.set(title=['0.1–1 Hz','1–3 Hz','3–6 Hz'][i],yticks=[3,2,1,0],yticklabels=['Trunk','Arms','Legs','Feet'])
    fig.supxlabel('Difference in acceleration correlation    ·    Stage A minus comparator')
    ax[1].legend(ncol=5,loc='lower center',bbox_to_anchor=(.5,1.09),fontsize=11,frameon=False)
    save(fig,H/'wave_differences.png')
if __name__=='__main__':
    signals()
    features()
