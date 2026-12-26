"""Participant-level feature comparisons with pointwise uncertainty, including missing rows."""
from pathlib import Path
import pandas as pd,numpy as np
from common import ROOT,save,colors,plt
from clinical import ENTRIES,CAND
H=Path(__file__).resolve().parent
LABELS={
'walking':['Speed','Cadence','Step time','Stride time','Step time SD','Step time CV','Stride time SD','Stride time CV','Double support (%)','Stride length','Harmonic ratio','Acceleration RMS','Step regularity','Stride regularity'],
'tug':['Total duration','Chair rise','Outward walk','180° turn','Return walk','Turn and sit','Peak turn speed','Mean turn speed','Turn step count'],
'sit_to_stand':['Five rises','Rising duration','Lowering duration','Peak vertical speed','Power','Relative power','Peak trunk angular speed'],
'turn_360':['Duration','Peak angular speed','Mean angular speed','Step count']}
SWAY=['RMS ML','RMS AP','RMS horizontal','Path length','Range ML','Range AP','Centroid frequency ML','Centroid frequency AP','Jerk cost','Ellipse area']
LABELS.update(sway_eyes_closed=SWAY,sway_eyes_open=SWAY)
GROUPS={'walking':'Walk','tug':'TUG','turn_360':'360° turn','sit_to_stand':'Chair rise','sway_eyes_closed':'Eyes closed','sway_eyes_open':'Eyes open'}
keys=['group','feature']
def table(file):
    df=pd.read_csv(H/file)
    assert df.groupby('method').size().eq(54).all()
    return df
def plot(same,whole,groups,file):
    index=[]; labels=[]; gaps=[]
    for group in groups:
        a=[(g,f) for g,f in ENTRIES if g==group]
        assert len(a)==len(LABELS[group])
        gaps.append(len(index))
        index+=a
        labels+=LABELS[group]
    n=len(index)
    def get(tab,method):
        return tab[tab.method.eq(method)].set_index(keys).loc[index]
    x=get(same,CAND)
    w=get(whole,CAND)
    b=get(same,'body')
    r=get(same,'rout')
    s=get(same,'round2')
    y=np.arange(n)+np.searchsorted(gaps,np.arange(n),side='right')*.85
    fig,axes=plt.subplots(1,3,figsize=(13,n*.34+2.3),sharey=True,layout='constrained')
    for j,(ax,name) in enumerate(zip(axes,['Same-clip Spearman ρ','Same-clip ICC(A,1)','Association with frailty (ρ)'])):
        ax.set_title(name,pad=11)
        ax.set(xlim=(-1.05,1.05),ylim=(y[-1]+.55,-.75),xticks=[-1,-.5,0,.5,1])
        ax.axvline(0,color='gray',lw=.6)
        for ix,at in enumerate(gaps):
            ax.axhline(y[at]-.92,color='0.8',lw=.8)
            if j==0:ax.text(-1.09,y[at]-.92,GROUPS[groups[ix]],ha='right',va='center',fontweight='bold',fontsize=12)
        if j<2:
            metric=['rho','icc'][j]
            ax.axvline(.75,c='0.65',ls=':',lw=.9)
            for i,(src,label) in enumerate([(b,'Body'),(r,'Report'),(s,'Round two')]):
                ax.scatter(src[metric],y-.17+i*.17,s=14,c=colors[[5,2,3][i]],marker=['x','+','^'][i],label=label)
            ax.hlines(y+.22,x[metric+'_lo'],x[metric+'_hi'],color=colors[0],lw=1.15)
            ax.scatter(x[metric],y+.22,s=19,color=colors[0],label='Recorder A')
            if j==0:
                ax.set_yticks(y,[label+'   '+(str(int(count)) if count else '—') for label,count in zip(labels,x.n)],fontsize=11)
                ax.legend(fontsize=10,ncol=2,loc='upper center',bbox_to_anchor=(.45,-.04))
        else:
            ax.scatter(x.worn_cfs,y-.18,s=23,marker='+',color=colors[1],label='Worn clips')
            ax.scatter(w.worn_cfs,y,s=16,marker='s',facecolor='none',edgecolor=colors[5],label='Worn full')
            ax.hlines(y+.2,x.cfs_lo,x.cfs_hi,color=colors[0],lw=1.1)
            ax.scatter(x.cfs,y+.2,s=19,color=colors[0],label='Recorder A')
            ax.legend(fontsize=10,ncol=2,loc='upper center',bbox_to_anchor=(.5,-.04))
    fig.suptitle('Non-development participants   ·   minimum paired n beside each feature   ·   pointwise 95% intervals')
    save(fig,H/file)
if __name__=='__main__':
    t=table('same.csv')
    w=table('whole.csv')
    plot(t,w,['walking','turn_360','tug','sit_to_stand'],'movement.png')
    plot(t,w,['sway_eyes_closed','sway_eyes_open'],'standing.png')
    df=t[t.method==CAND].copy()
    for method,label in [('body','body'),('rout','report'),('round2','round2'),('recorder_atten','atten_only'),('recorder_uniform','uniform')]:
        x=t[t.method==method][keys+['rho','icc']].rename(columns={'rho':label+'_rho','icc':label+'_icc'})
        df=df.merge(x,on=keys,validate='one_to_one')
    x=w[w.method==CAND][keys+['n','rho','icc','worn_cfs']].rename(columns=lambda k:'whole_'+k if k not in keys else k)
    df=df.merge(x,on=keys,validate='one_to_one')
    assert len(df)==54
    df.to_csv(H/'scorecard.csv',index=False)
    print(df[['group','feature','n','rho','icc','strong']].query('strong').round(3).to_string(index=False))
