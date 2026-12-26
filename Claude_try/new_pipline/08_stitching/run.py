"""T8. Visibility proxy, events detected in the complete worn recording. Restrict complete
cycles to straight stretches and visibility. No strides constructed across gaps."""
from pathlib import Path
import os,vimu
from preprocessing.imu.movement_phase.data import read_trial
from preprocessing.imu.movement_phase.algorithms import extract
from imu_feature_math import temporal_features
from concurrent.futures import ProcessPoolExecutor
import numpy as np,pandas as pd
from scipy.stats import rankdata
from common import ROOT,save,plt,colors
import feature_status as fs
H=Path(__file__).resolve().parent
SOURCE=ROOT/'01_coverage/private'
def clinical():
    t=pd.read_csv(fs.CLINICAL,low_memory=False)
    c=t[t.feature.eq('Clinical Frailty Scale score')].copy()
    c['value']=pd.to_numeric(c.value,errors='coerce')
    assert c.groupby('subject').value.nunique().max()==1
    return c.groupby('subject').value.median().rename('cfs')
def original(job):
    subject,path=job
    w=read_trial(path)
    raw=read_trial(w['clean_path'])
    np.testing.assert_array_equal(w['time_us'],raw['time_us'][w['source_index']])
    events=[x for x in temporal_features(raw,extract(raw)) if x['feature']=='stride_time']
    with np.load(SOURCE/f'{subject}.npz') as d:
        anchor=raw['t'][w['source_index']]
        assert len(anchor)==len(d['t']) and np.all(np.diff(anchor)>0)
        def time(t): return np.interp(t,anchor,d['t'],left=-np.inf,right=np.inf)
        data=np.array([(time(x['start_s']),time(x['end_s']),x['value'],x['side']) for x in events],dtype=d['cycles'].dtype)
        return subject,data

def stats(subject,extra,cycles):
    with np.load(SOURCE/f'{subject}.npz') as d:
        straight=d['straight']
        assert np.isfinite(cycles['value']).all() and np.all(cycles['value']>0)
        for side in ['left','right']:
            x=cycles[cycles['side']==side]
            spans={'full':[d['t'][[0,-1]]],'union':d['union'],'eroded':d['eroded'],**extra}
            for name,views in spans.items():
                values=[]
                stable=[]
                ns=[]
                used=np.zeros(len(x),bool)
                for u,v in views:
                    for a,b in straight:
                        if b<=u or a>=v: continue
                        ok=(x['a']>=max(a,u))&(x['b']<=min(b,v))
                        assert not (used&ok).any()
                        if ok.any(): ns.append(ok.sum())
                        used|=ok
                        if ok.sum()>=5: stable.append(x['value'][ok].std(ddof=1))
                        if ok.sum()>=2: values.append(x['value'][ok].std(ddof=1))
                # Median of window estimates and pooled eligible cycles have different estimands.
                if name in ('full','union','eroded'):
                    yield subject,side,name+'_five',len(stable),sum(n for n in ns if n>=5),np.median(stable) if stable else np.nan
                    yield subject,side,name+'_windows',len(values),sum(n for n in ns if n>=2),np.median(values) if values else np.nan
                # Whole-recording event eligibility from the original extractor, including
                # full-recording cycles beyond the ends of the aligned sample grid.
                mask=np.ones(len(x),bool) if name=='full' else np.zeros(len(x),bool)
                if name!='full': mask=used
                yield subject,side,name,len(ns) if name!='full' else np.nan,int(mask.sum()),x['value'][mask].std(ddof=1) if mask.sum()>=2 else np.nan
def rho(x,y):
    a,b=rankdata(x,axis=1),rankdata(y,axis=1)
    return ((a-a.mean(1,keepdims=True))*(b-b.mean(1,keepdims=True))).mean(1)/(a.std(1)*b.std(1))
if __name__=='__main__':
    jobs=vimu.catalog().query("task=='walk'").groupby('subject').real_aligned_imu.first()
    assert vimu.catalog().query("task=='walk'").groupby('subject').real_aligned_imu.nunique().eq(1).all()
    with ProcessPoolExecutor(8) as pool: events=dict(pool.map(original,jobs.items()))
    stretches=pd.read_csv(SOURCE/'stretches.csv')
    assert {'with OCR','bridged'}<=set(stretches.camera)
    def extra(subject):
        g=stretches[stretches.subject==subject]
        return {name:g[g.camera==name][['start','end']].to_numpy() for name in ['with OCR','bridged']}
    t=pd.DataFrame([r for subject in pd.read_csv(SOURCE/'coverage.csv').subject.unique() for r in stats(subject,extra(subject),events[subject])],
                   columns='subject side method windows cycles sd'.split()).join(clinical(),on='subject')
    (H/'private').mkdir(exist_ok=True)
    t.to_csv(H/'private/windows.csv',index=False)
    a=t.pivot(index='subject',columns=['method','side'],values='sd').join(clinical().to_frame().rename(columns={'cfs':('cfs','ref')}).set_axis(pd.MultiIndex.from_tuples([('cfs','ref')]),axis=1))
    full=pd.read_csv(Path(os.environ['VIRTUAL_IMU_PAPER_OUTPUT'])/'full_recording_worn_features.csv.gz',low_memory=False)
    ref=full[full.task.eq('walk')&full.feature.eq('stride_time_sd')].pivot(index='subject',columns='side',values='worn_full').astype(float)
    print('Full check',ref.shape,(a['full']-ref).abs().max())
    np.testing.assert_allclose(a['full'].loc[ref.index],ref.loc[:,a['full'].columns],atol=1.e-7)
    assert len(ref)==35 and len(a)==40 and set(ref.index)==set(vimu.catalog('evaluation').subject)
    print('All 40 complete bilateral, rank composite vs CFS',a['full'].rank().mean(axis=1).corr(clinical(),method='spearman'))
    rows=[]
    for name in ['full','union','union_windows','eroded','eroded_windows','full_windows','with OCR','bridged','full_five','union_five','eroded_five']:
        x=a[[*dict.fromkeys([name,'full','cfs'])]].dropna()
        if len(x)<10:
            rows.append([name,len(x),*([np.nan]*11)])
            continue
        def arr(k): return x[k].to_numpy()
        ix=np.vstack([np.arange(len(x)),np.random.default_rng(19).integers(len(x),size=(5000,len(x)))])
        f=arr('cfs')[ix]
        # Same composite as the study's feature_status.py, with ranks recomputed for each draw.
        def assoc(k): return rho(rankdata(arr(k)[ix],axis=1).mean(2,keepdims=True),f)[:,0]
        r=assoc(name)
        ref=assoc('full')
        rs=rho(arr(name)[ix],arr('full')[ix]).mean(1)
        g=t[t.subject.isin(x.index)&t.method.eq(name)]
        rows.append([name,len(x),g.cycles.median(),g.windows.median(),np.median(arr(name)),(arr(name)/arr('full')).mean(),
            r[0],*np.nanquantile(r[1:],[.025,.975]),ref[0],*(np.nanquantile((r-ref)[1:],[.025,.975])),rs[0]])
    tab=pd.DataFrame(rows,columns='method n cycles windows sd_s mean_ratio rho lo hi paired_full delta_lo delta_hi vs_full'.split()).set_index('method')
    print(tab.to_string(), 'T8 pooled',tab.loc['union','rho']>=.5 if np.isfinite(tab.loc['union','rho']) else 'undetermined')
    tab.to_csv(H/'stitching.csv')
    fig,axes=plt.subplots(1,2,figsize=(10,3.6),layout='constrained')
    tab=tab.iloc[:5]
    labels=['Full','Visible, pooled','Visible, windows','Eroded, pooled','Eroded, windows']
    i=np.arange(len(tab))
    axes[0].barh(i,tab.cycles,color=colors[0])
    axes[0].set(yticks=i,yticklabels=labels,xlabel='Median complete strides per side')
    axes[1].hlines(i,tab.lo,tab.hi,color=colors[0])
    axes[1].scatter(tab.rho,i,c=colors[0])
    axes[1].axvline(.5,color=colors[1],ls=':')
    axes[1].set(yticks=i,yticklabels=[],xlabel='Rank correlation of stride-time SD with CFS',xlim=(-.65,1))
    save(fig,H/'stitching.png')
