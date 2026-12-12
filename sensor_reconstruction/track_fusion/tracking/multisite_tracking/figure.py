"""Render the pooled, common-participant ranked feature atlas for all evaluated main methods."""

import argparse
from pathlib import Path
import subprocess

import matplotlib
matplotlib.use('Agg')
from matplotlib import font_manager
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from multisite_tracking.evaluate import KEYS, METHODS, OUT, STAGE7
from s4_atlas import COARSE

DEST = STAGE7/'figures/ranked_feature_agreement_all_subjects.png'
PANELS = [('walk','6min','Walking'),('turn_360','1x','360° turn'),('sit_to_stand','5x','Chair rise'),('tug','3m_walkway','TUG'),('sway','eyes_open','Standing, eyes open'),('sway','eyes_closed','Standing, eyes closed')]
NAMES = {'baseline':'Frozen baseline\ncommon samples','stage7':'Stage 7','lk':'Lucas–Kanade','cotracker':'CoTracker3','alltracker':'AllTracker'}
COLORS = {'Event timing & counts':'#2566a0','Movement speed, range & posture':'#16836a','Variability & standing sway':'#bc552c'}


def render(data, target=DEST):
    family = 'Times New Roman'
    for style in ['Regular','Bold','Italic']:
        path = subprocess.check_output(['fc-match','-f','%{file}',family+':style='+style],text=True)
        assert font_manager.FontProperties(fname=path).get_name()==family,path
        font_manager.fontManager.addfont(path)
    plt.rcParams.update({'font.family':family,'font.size':12,'axes.unicode_minus':True,'axes.spines.right':False,'axes.spines.top':False})
    frame = data.query("cohort=='all' and support=='common' and atlas_eligible").copy()
    cohort = pd.read_csv(STAGE7/'stage7_exports.csv').subject.nunique()
    total = frame[KEYS].drop_duplicates().shape[0]
    fig,axes = plt.subplots(6,6,figsize=(18.5,10.5),sharey='row',gridspec_kw={'width_ratios':[1.15,.94,.91,.94,1.58,1.58],'height_ratios':[1,1,1,1,1,.48]})
    fig.subplots_adjust(left=.106,right=.99,bottom=.105,top=.864,wspace=.10,hspace=.15)
    fig.suptitle(f'Ranked movement-feature agreement across {cohort} participants',fontsize=23,fontweight='bold',y=.976)
    fig.text(.55,.929,'Ranked by Stage 7. All five methods use the same participants and valid samples; the baseline is re-extracted on that common support.',ha='center',fontsize=14)
    low=-.5
    count=0
    for col,(task,cond,label) in enumerate(PANELS):
        section = frame[frame.task.eq(task)&frame.condition.eq(cond)]
        pivot = section.pivot(index=KEYS,columns='method',values='icc').reindex(columns=METHODS).dropna().sort_values('stage7',ascending=False,kind='stable')
        ids = pivot.index
        count+=len(ids)
        x=np.arange(len(ids))
        if not len(x):
            raise ValueError(f'No commonly estimable features for {label}')
        base = section[section.method.eq('stage7')].set_index(KEYS).loc[ids]
        colors = base.feature_type.map(COARSE).map(COLORS).to_numpy()
        if pd.isna(colors).any():
            raise ValueError('Missing atlas feature category')
        axes[0,col].set_title(f'{label}\n{len(ids)} features',fontsize=15,fontweight='bold',pad=7)
        for i,m in enumerate(METHODS):
            ax=axes[i,col]
            part=section[section.method.eq(m)].set_index(KEYS).loc[ids]
            np.testing.assert_array_equal(part.n,base.n)
            y=part.icc.to_numpy()
            ax.axhspan(.75,1.02,color='#eaece8',lw=0)
            ax.axhline(0,color='#b7b8b7',lw=.55)
            ax.vlines(x,part.lower.clip(lower=low),part.upper.clip(lower=low),colors=colors,lw=.65,alpha=.42)
            ok=y>=low
            ax.scatter(x[ok],y[ok],c=colors[ok],s=(8 if len(y)>75 else 13),edgecolors='none',zorder=3)
            ax.scatter(x[~ok],np.full((~ok).sum(),low+.018),c=colors[~ok],s=16,marker='v',edgecolors='none',zorder=3)
            ax.text(.977,.97,f'{100*np.mean(y>=.75):.0f}%',transform=ax.transAxes,ha='right',va='top',fontsize=12.5,weight='bold',bbox=dict(facecolor='white',edgecolor='none',alpha=.89,pad=.6))
            ax.set(ylim=(low,1.03),yticks=[-.5,0,.75,1],xticks=[],xlim=(-max(1,len(x)*.012),len(x)-1+max(1,len(x)*.012)))
            ax.spines['bottom'].set_color('#c0c0bc')
            ax.spines['left'].set_visible(col==0)
            ax.tick_params(left=col==0,length=2.4,labelsize=11,pad=3)
        n_ax=axes[-1,col]
        n_ax.axhline(10,color='#777',ls='--',lw=.75)
        n_ax.vlines(x,0,base.n,colors=colors,alpha=.4,lw=.7)
        n_ax.scatter(x,base.n,c=colors,s=7,lw=0)
        n_ax.set(xlim=axes[0,col].get_xlim(),ylim=(0,cohort+4),yticks=[0,cohort//2,cohort],xticks=[])
        n_ax.spines['left'].set_visible(col==0)
        n_ax.spines['bottom'].set_color('#c0c0bc')
        n_ax.tick_params(left=col==0,length=2.4,labelsize=11,pad=3)
    for i,m in enumerate(METHODS):
        y=(axes[i,0].get_position().y0+axes[i,0].get_position().y1)/2
        fig.text(.009,y,NAMES[m]+'\nICC(A,1)',va='center',fontsize=13.5,fontweight='bold')
    y=(axes[-1,0].get_position().y0+axes[-1,0].get_position().y1)/2
    fig.text(.009,y,'Paired n',va='center',fontsize=13.5,fontweight='bold')
    markers=[Line2D([],[],marker='o',ls='',color=v,label=k,markersize=7) for k,v in COLORS.items()]
    fig.legend(handles=markers,loc='lower center',bbox_to_anchor=(.55,.049),ncol=3,frameon=False,fontsize=13)
    fig.text(.55,.040,f'{count:,} of {total:,} feature definitions have an estimable ICC in every row on ≥3 common participants. Percentages show ICC ≥ 0.75.',ha='center',fontsize=12.5)
    fig.text(.55,.019,'Bars show 95% participant-bootstrap intervals, clipped at −0.50. Triangles mark lower point estimates. The dashed line marks 10 participants.',ha='center',fontsize=12.5)
    target=Path(target)
    target.parent.mkdir(parents=True,exist_ok=True)
    tmp=target.with_name(target.stem+'.tmp.png')
    fig.savefig(tmp,dpi=240,facecolor='white')
    plt.close(fig)
    tmp.replace(target)
    return count,total


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=DEST)
    args=p.parse_args()
    df=pd.read_csv(OUT/'feature_agreement.csv',dtype={k:str for k in KEYS},keep_default_na=False)
    for col in ['icc','lower','upper','n']:
        df[col]=pd.to_numeric(df[col],errors='coerce')
    print(render(df,args.output),args.output)
