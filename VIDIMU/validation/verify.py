"""Independent numerical and completeness checks. Aborts on missing trials or mismatched estimates."""
import json
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation
from scipy.stats import spearmanr
from PIL import Image
from paths import HERE,WORK,ids
from evaluate import METHODS,MODEL,SOURCES,PRIVATE,derivative,change,rot,tilt
import vimu

def unit_checks():
    t=np.arange(100)/50
    r=Rotation.from_rotvec(np.outer(t,[0,0,1]))
    np.testing.assert_allclose(derivative(r),np.tile([0,0,1],(98,1)),atol=1.e-8)
    np.testing.assert_allclose(tilt(r),0.,atol=2.e-6)
    np.testing.assert_allclose(change(r),np.rad2deg(.5),atol=1.e-8)
    a=Rotation.from_rotvec([.2,.4,.1])
    b=Rotation.from_rotvec([-.6,.2,.5])
    np.testing.assert_allclose(change(a*r*b),change(r),atol=1.e-8)
    np.testing.assert_allclose(derivative(a*r*b),b.inv().apply(derivative(r)),atol=1.e-8)
    x=np.random.default_rng(12).normal(size=(200,3))
    y=a.apply(x)
    np.testing.assert_allclose(vimu.cross_half(x,y),y,atol=1.e-8)

def audit():
    unit_checks()
    def read(name):return pd.read_pickle(PRIVATE/(name+'.pkl'))
    s,q,w,t,h,m=[read(k) for k in ['signal_summary','feature_summary','waveforms','trials','eligibility','measurements']]
    assert t['clip'].tolist()==ids() and len(t)==208 and t.groupby('subject').task.nunique().eq(13).all()
    assert len(t[(t.replaced>0)&(t.views!=1)])==0 and (t.replaced<=t.gated+1e-8).all()
    assert not w.duplicated(['clip','method','site','band','period']).any()
    assert set(w.method)==set(METHODS)
    assert w.query('period=="all"').groupby(['clip','method']).size().eq(20).all()
    assert (s.loc[s.metric.isin(['r','speed_r','turn_r','tilt_r']) & (s.method!= 'delta'),'estimate'].abs()<=1+1e-8).all()
    assert np.isfinite(s.estimate).all()
    assert np.isfinite(q.estimate).all()
    assert h.loc[h.included,'n'].min()>=10
    # Independently check rank and absolute agreement via a two-way ANOVA on each complete key.
    for row in h[h.included].itertuples():
        sel=(m.task==row.task)&(m.group==row.group)&(m.feature==row.feature)&(m.site==row.site)
        matched=m[sel].pivot(index='subject',columns='source',values='value')[SOURCES].dropna()
        n=len(matched)
        assert n==row.n
        for method in METHODS:
            X=matched[['worn',method]].to_numpy()
            rho=spearmanr(X[:,0],X[:,1]).statistic
            center=X-X.mean()
            subject=center.mean(axis=1,keepdims=True)
            method_bias=center.mean(axis=0,keepdims=True)
            msr=2*np.sum(subject**2)/(n-1)
            msc=n*np.sum(method_bias**2)
            mse=np.sum((center-subject-method_bias)**2)/(n-1)
            icc=(msr-mse)/(msr+mse+2*(msc-mse)/n)
            np.testing.assert_allclose([rho,icc],[getattr(row,method+'_rho'),getattr(row,method+'_icc')],atol=1e-8)
    total=0
    gated=0
    for c in ids():
        n=int((WORK/'htd'/c/'done').read_text())
        with np.load(WORK/'pose'/(c+'.npz')) as pose:
            assert pose['xy'].shape==(n,133,2)
        assert (WORK/'gvhmr'/c/'hmr4d_results.pt').stat().st_size
        for method in METHODS:
            with np.load(WORK/'signals'/method/(c+'.npz')) as f:
                assert list(f['sites'])==vimu.NAMES and int(f['fs'])==50
                T=len(f['t'])
                assert T==int(np.floor((n-1)*50/30+1e-6))+1
                for key in ['acc','gyr','quat','pos']:
                    a=f[key]
                    assert a.shape==(15,T,4 if key=='quat' else 3) and np.isfinite(a).all()
                np.testing.assert_allclose(np.linalg.norm(f['quat'],axis=-1),1.,atol=1e-5)
                if method==MODEL:
                    total+=T
                    if f['stretches']>0:
                        gated+=1
                        assert (WORK/'cache/results/tracks'/(c+'__ch1.npz')).exists()
    paper=list((HERE/'figures/revised/paper').glob('*.png'))
    assert len(paper)==7
    for path in (HERE/'figures').rglob('*.png'):
        with Image.open(path) as fig:
            assert fig.format=='PNG' and fig.width>=2200
            fig.verify()
    report=dict(trials=208,subjects=16,frames=int(t.frames.sum()),virtual_samples_per_site=total,
                sites_per_clip=15,matched_site_pairs=1040,paired_seconds=round(t.paired_s.sum(),3),
                gated=gated,gate_replaced=int((t.replaced>0).sum()),gap_over_half_second=int((t.duration_gap_s.abs()>.5).sum()),
                independent_feature_checks=int(h.included.sum())*2,paper_pngs=len(paper))
    print(report)
    (PRIVATE/'checks.json').write_text(json.dumps(report,indent=2)+'\n')

if __name__=='__main__':audit()
