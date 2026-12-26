"""GVHMR motion completeness and body frame checks. No claims on HTD from these checks."""
from pathlib import Path
import pandas as pd
import numpy as np
import vimu, resim
from common import plt,save,colors
from concurrent.futures import ProcessPoolExecutor
H=Path(__file__).resolve().parent
def check(j):
    c=vimu.load(j['clip_id'])
    assert c['body_pos'].shape==(15,len(c['t']),3)
    assert np.isfinite(c['body_pos']).all()
    assert np.max(abs(np.linalg.norm(c['body_quat'],axis=-1)-1))<1e-4
    d=dict(task=j['task'],raw=int(resim.has_motion(c)),seconds=c['t'][-1]-c['t'][0],
           raw_hmr=int((Path(j['clip'])/'gvhmr/hmr4d_results.pt').exists()))
    if d['raw']:
        assert np.all(np.diff(c['mot_times'])>0)
        d['overrun']=max(c['mot_times'][0]-c['video_t'][0],c['video_t'][-1]-c['mot_times'][-1],0)
        d['cid']=j['clip_id']
        m=c['mot_rotations']
        assert m.shape==(len(c['mot_times']),22,3) and np.isfinite(m).all()
        d.update(fps=1/np.median(np.diff(c['mot_times'])),lumbar_z=np.median(c['body_pos'][0,:,2]),
                 median_site_speed=np.median(np.linalg.norm(np.diff(c['body_pos'],axis=1)*c['fs'],axis=2)))
    return d
if __name__=='__main__':
    with ProcessPoolExecutor(12) as p: data=pd.DataFrame(p.map(check,vimu.catalog().to_dict('records')))
    out=data.groupby('task').agg(n=('raw','size'),lumbar_z=('lumbar_z','median'),motion=('raw','sum'),hmr=('raw_hmr','sum'),fps=('fps','median'),duration=('seconds','median'),speed=('median_site_speed','median'))
    print(out)
    print(data.groupby('task').overrun.describe(),data.nlargest(5,'overrun')[['cid','overrun']]); data.to_csv(H/'private'/'audit.csv',index=False)
    out.to_csv(H/'body.csv')
    fig,ax=plt.subplots(1,2,figsize=(9,3.6),layout='constrained')
    for a,y,label in zip(ax,['seconds','median_site_speed'],['Clip duration (s)','Median site speed (m/s)']):
        a.boxplot([data[data.task==t][y].dropna() for t in out.index],vert=False,labels=['Chair rise','Standing','TUG','Turn','Walk'])
        a.set_xlabel(label)
    save(fig,H/'body.png')
