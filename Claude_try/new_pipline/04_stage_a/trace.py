"""T4 inputs, position updates, attribution and an example waveform."""
from pathlib import Path
import numpy as np,pandas as pd
import vimu,sync
from common import ROOT,save,plt,colors
from concurrent.futures import ProcessPoolExecutor
H=Path(__file__).resolve().parent
S=ROOT/'05_simulation'
P=H/'recorder/private'
def check(job):
    cid,task,who=job
    with np.load(P/f'{cid}.npz') as d:
        x=d['flags']
        update=d['correction_m']
        w=d['track_fraction']
        assert set(np.unique(x))<={0,1,2} and x.shape==(3,*update.shape)
        assert np.isfinite(update).all() and np.all((w>=0)&(w<=1)) and d['gyro_flag']==0
        source=ROOT/'03_measurements/recorder/private'/f'{cid}.npz'
        if not source.exists():assert np.all(update==0) and np.all(x==0)
        valid=vimu.load(cid)['body_valid'].astype(bool)
        rows=[]
        for j in range(3):
            for k in ('trunk','arm','leg','foot'):
                ix=np.where(np.array(vimu.GROUP)==k)[0]
                if not valid[ix].any():continue
                index=x[j,ix][valid[ix]].ravel()
                shares=np.bincount(index,minlength=3)/len(index)
                assert np.allclose(shares.sum(),1)
                rows.append([task,who,j,k,*shares,np.mean(w[j].T[ix][valid[ix]]),1000*np.sqrt(np.mean(update[ix][valid[ix]]**2)) if j==0 else np.nan])
        return rows
def example(cid):
    # Fixed by catalog order, development clip, no visible participant identifiers.
    c=vimu.load(cid)
    fs=float(c['fs'])
    lag=sync.lag_samples(cid,fs)
    base=ROOT/'03_measurements/recorder/private'/f'{cid}.npz'
    with np.load(base) as f:obs=f['support'][:,0]
    with np.load(P/f'{cid}.npz') as d:
        weight=d['track_fraction'][:,:,0]
        correction=d['correction_m'][0]
    methods={'Worn':np.roll(c['real_acc'][0],-lag,axis=0)}
    for k,n in [('cal','Calibrated body'),('stage','Recorder Stage A')]:
        with np.load(S/'recorder/private'/k/f'{cid}.npz') as f:methods[n]=f['acc'][0]
    mask=c['body_valid'][0]&np.roll(c['real_valid'][0],-lag)&np.isfinite(methods['Worn']).all(1)
    if lag>0:mask[-lag:]=False
    if lag<0:mask[:-lag]=False
    sl=vimu.longest(mask)
    assert sl.stop-sl.start>fs*3
    t=c['t'][sl]-c['t'][sl.start]
    fig,ax=plt.subplots(3,1,figsize=(11,6.8),sharex=True,layout='constrained')
    ax[0].plot(t,obs[sl],color='gray',lw=1.1,label='Support')
    for j,label in enumerate(['0.1–1 Hz','1–3 Hz','3–6 Hz']):
        ax[0].plot(t,weight[j,sl],color=colors[j],label=label)
        ax[1].plot(t,1000*correction[sl,j],color=colors[j],label='XYZ'[j])
    for j,(name,a) in enumerate(methods.items()):
        ax[2].plot(t,np.linalg.norm(vimu.band(a[sl],fs,1.,3.),axis=1),color=colors[[5,1,0][j]],label=name,lw=1.25)
    for a in ax:a.legend(ncol=4,fontsize=10,loc='upper right')
    ax[0].set(ylabel='Track fraction',ylim=(-.04,1.3))
    ax[1].set_ylabel('Correction (mm)')
    ax[2].set(xlabel='Time (s)',ylabel='1–3 Hz norm (m/s²)')
    fig.suptitle('Lumbar sensor during repeated chair rises   ·   development example')
    save(fig,H/'example.png')
if __name__=='__main__':
    cat=vimu.catalog('evaluation')
    with ProcessPoolExecutor(4) as pool: rows=[x for part in pool.map(check,zip(cat.clip_id,cat.task,cat.subject)) for x in part]
    df=pd.DataFrame(rows,columns='task subject band region body track atten weight rms_mm'.split())
    data=df.groupby(['task','subject','region','band'])[['body','track','atten','weight','rms_mm']].median().groupby(['task','region','band']).mean()
    data.rms_mm.dropna().droplevel('band').rename('full_correction_component_rms_mm').to_csv(H/'displacements.csv')
    data=data.drop(columns='rms_mm')
    data.to_csv(H/'flags.csv')
    fig,axes=plt.subplots(1,3,figsize=(12,4.8),layout='constrained',sharey=True)
    for i,a in enumerate(axes):
        m=data.xs(i,level='band').track.unstack('task').loc[['trunk','arm','leg','foot'],vimu.TASKS]
        im=a.imshow(m,vmin=0,vmax=1,cmap='Blues',aspect='auto')
        a.set_title(['0.1–1 Hz','1–3 Hz','3–6 Hz'][i])
        for j,k in np.ndindex(m.shape):
            a.text(k,j,f'{100*m.iloc[j,k]:.0f}',ha='center',va='center',color='white' if m.iloc[j,k]>.6 else 'black')
        a.set_xticks(range(5),['Walk','TUG','Turn','Rise','Sway'],rotation=35)
        a.set_yticks(range(4),['Trunk','Arms','Legs','Feet'])
    fig.suptitle('Sensor-axis displacement updates dominated by tracks (%)')
    save(fig,H/'flags.png')
    example(vimu.catalog('development').query("task=='sit_to_stand'").clip_id.iloc[0])
