"""Reproduce historical mean aggregation only for T0. Independently re-extract nominal body signals."""
import sys, multiprocessing as mp
from pathlib import Path
import numpy as np
import pandas as pd
import features, vimu
from common import ROOT,save,plt,colors
HERE=Path(__file__).resolve().parent
LIT=ROOT.parent/'literature_features'
sys.path.insert(0,str(LIT))
import feature_status_same_clips as ref
import feature_status as fs
def score(method):
    table=features.agreement(list(dict.fromkeys(['body',method,'rout'])),roles=('development','explore','confirm'))
    rows=[]
    for task,entries in fs.MAIN.items():
        t=table[table.task.isin(ref.TASK[task])]
        if task.startswith('sway'):
            t=t[t.condition.str.contains('close' if task.endswith('closed') else 'open')]
        for feat,_ in entries:
            g=t[t.feature.eq(feat)]
            row=dict(task=task,feature=feat,people=int(g.people.median()) if len(g) else np.nan)
            for name,label in [(method,'body_model'),('rout','report_pipeline')]:
                for key,col in [('agreement','spearman'),('icc','icc'),('amplitude','ratio')]:
                    row[f'{key}_same_clips_{label}']=g.loc[g.method.eq(name),col].mean()
            rows.append(row)
    return pd.DataFrame(rows)
def counts(x):
    x=x.dropna()
    return [int((x>=.75).sum()),int(((x>=.5)&(x<.75)).sum()),int((x<.5).sum())]
if __name__=='__main__':
    mp.set_start_method('fork')
    orig=pd.read_csv(LIT/'feature_status_same_clips.csv')
    t=score('body')
    t.to_csv(HERE/'replication.csv',index=False)
    assert t[['task','feature']].equals(orig[['task','feature']])
    for k in t.columns[2:]:
        if k in orig: np.testing.assert_allclose(t[k],orig[k],atol=.000501,equal_nan=True)
    for name,expected in [('body_model',[19,14,15]),('report_pipeline',[25,15,8])]:
        assert counts(t['agreement_same_clips_'+name])==expected
    print('Stored replication passed',flush=True)
    features.PRED=HERE/'private'
    features.FEATURES=HERE/'private'
    folder=features.PRED/'check'
    folder.mkdir(parents=True,exist_ok=True)
    cat=vimu.catalog()
    for cid in cat.clip_id:
        c=vimu.load(cid)
        np.savez(folder/f'{cid}.npz',acc=c['body_acc'],gyr=c['body_gyr'],quat=c['body_quat'])
    name='check@nominal'
    raw=features.extract(name,workers=18)
    assert set(raw.clip_id)==set(cat.clip_id)
    new=score(name)
    new.to_csv(HERE/'extracted.csv',index=False)
    fig,ax=plt.subplots(1,2,figsize=(9,3.6),layout='constrained')
    for a,metric in zip(ax,['agreement','icc']):
        k=metric+'_same_clips_body_model'
        a.plot([-.3,1],[-.3,1],lw=1,c='gray')
        a.scatter(t[k],new[k],color=colors[0],s=20)
        a.set(xlabel='Stored',ylabel='Re-extracted',title='Spearman ρ' if metric=='agreement' else 'ICC(A,1)')
    save(fig,HERE/'replication.png')
    for k in new.columns[2:]: print(k,'max difference',(new[k]-t[k]).abs().max())
    for k in new.columns[2:]:
        np.testing.assert_allclose(t[k],new[k],atol=0 if k=='people' else .001,rtol=0,equal_nan=True)
    assert counts(new.agreement_same_clips_body_model)==[19,14,15]
