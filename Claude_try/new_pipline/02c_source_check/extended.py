"""Separate sensitivity analysis for newly proven sources. Same sensor mount, no refitting.
No effect on any gate. The parent directory of recorder tracks is changed for this pass only."""
from pathlib import Path
import sys
from types import SimpleNamespace
from concurrent.futures import ProcessPoolExecutor
import numpy as np,pandas as pd,torch
from common import ROOT,save,plt,colors
import vimu,observe
from test import score
import track
import build
from fit import read
H=Path(__file__).resolve().parent
P=H/'private'
assert observe.BRANCH=='recorder'
def init_extra():
    track.init()
    track.P=P
def one(job):
    cid,cam,subject=job
    c=vimu.load(cid)
    obs=observe.observation(cid,c,cam)
    if obs is None:return []
    np.savez(P/f'{cid}.npz',**obs)
    from fit import P as old
    import fit
    fit.P=P
    try:
        np.testing.assert_array_equal(build.read(cid)['plane'],obs['plane'])
        results=build.run(c,cid,'all')
    finally:
        fit.P=old
    np.savez(P/'signals'/f'{cid}.npz',**results['stage'])
    return [[subject,cid,*x] for x in score(c,cid,{n:d['acc'] for n,d in results.items()})]
if __name__=='__main__':
    torch.set_num_threads(1)
    observe.SOURCE=P/'tracks'
    (P/'tracks').mkdir(exist_ok=True); (P/'signals').mkdir(exist_ok=True)
    d=pd.read_csv(P/'checked.csv').query("exists==True")
    if not len(d):sys.exit()
    assert np.isfinite(d[['offset','body_offset','origin','first']]).all().all() and 'subject' not in d
    with ProcessPoolExecutor(5,initializer=init_extra) as pool:
        d['result']=list(pool.map(track.worker,[SimpleNamespace(**r) for r in d.to_dict('records')]))
    d.to_csv(P/'outcomes.csv',index=False)
    print(d.result.value_counts())
    d=d[d.main&d.result.isin(['tracked','cached'])].merge(vimu.catalog('evaluation')[['clip_id','subject']],on='clip_id')
    rows=[r for x in d.itertuples() for r in one((x.clip_id,x.camera,x.subject))]
    if not rows:sys.exit()
    frame=pd.DataFrame(rows,columns='subject clip_id site region band method r ratio rmse fixed'.split())
    x=frame.groupby(['subject','region','band','method'])[['r','ratio']].median()
    x.groupby(['region','band','method']).agg(['mean','count']).to_csv(H/'extra.csv')
