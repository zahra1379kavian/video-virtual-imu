"""Show exact paired feature ICCs for the frozen baseline and each point tracker."""

from study_paths import TRACKING_CACHE

from pathlib import Path
import subprocess

import matplotlib
matplotlib.use('Agg')
from matplotlib import font_manager
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
SOURCE = HERE/'results/feature_agreement.csv'
DEST = TRACKING_CACHE / 'stage_6_7/results/figures'
KEYS = ['task','condition','feature','measure','side','axis','unit','sensors','signal_source','sway_feature_id']
PANELS = [('walk','6min','Walking'),('turn_360','1x','360° turn'),('sit_to_stand','5x','Chair rise'),('tug','3m_walkway','TUG'),('sway','eyes_open','Standing, eyes open'),('sway','eyes_closed','Standing, eyes closed')]
METHODS = ['baseline','stage7','lk','cotracker','alltracker']
NAMES = {'cotracker':'CoTracker3','alltracker':'AllTracker'}
BASE_COLOR = '#285b96'
TRACKER_COLOR = '#b75a2b'
PLOT_LEFT = .51
PLOT_RIGHT = .66


def feature_label(row):
    name = row.feature.removeprefix('sway_extended_').removeprefix('sway_').replace('_',' ')
    detail = [part.replace('_',' ') for part in [row.measure,row.side,row.axis] if part and part.replace('_',' ') not in name]
    return name+(' · '+', '.join(detail) if detail else '')


def plot_x(icc):
    return PLOT_LEFT+(icc+1.5)*(PLOT_RIGHT-PLOT_LEFT)/2.5


def draw_section(ax, rows, title, method, start):
    ax.text(.012,start,title,ha='left',va='center',fontsize=15,fontweight='bold')
    ax.text(.985,start,f'{len(rows)} features',ha='right',va='center',fontsize=12)
    ax.text(.012,start+2,'Feature',ha='left',va='center',fontsize=11,fontweight='bold')
    ax.text(.625,start+2,'ICC(A,1)',ha='center',va='center',fontsize=11,fontweight='bold')
    for x,label in [(.755,'Baseline'),(.865,NAMES[method]),(.985,'Δ')]:
        ax.text(x,start+2,label,ha='right',va='center',fontsize=11,fontweight='bold')
    ax.hlines(start+3,.01,.99,color='#a6aaa8',lw=.7)
    first = start+4
    for tick in [0,.75]:
        ax.vlines(plot_x(tick),first-.5,first+len(rows)-.5,color='#dadfdd',lw=.6,zorder=0)
    for i,row in enumerate(rows.itertuples(index=False)):
        y = first+i
        if i%2:
            ax.axhspan(y-.5,y+.5,xmin=.005,xmax=.995,color='#f5f6f4',lw=0,zorder=-1)
        name = row.label
        ax.text(.012,y,name,ha='left',va='center',fontsize=10.5 if len(name)>53 else 11.5)
        base = row.baseline
        tracker = getattr(row,method)
        delta = tracker-base
        x0,x1 = plot_x(base),plot_x(tracker)
        ax.plot([x0,x1],[y,y],color='#858b8a',lw=1.2,zorder=2)
        ax.plot(x0,y,marker='o',ms=5.6,mfc='white',mec=BASE_COLOR,mew=1.4,zorder=3)
        ax.plot(x1,y,marker='D',ms=3.8,color=TRACKER_COLOR,zorder=4)
        color = '#277360' if delta>0.000005 else '#a3493d' if delta<-.000005 else '#626967'
        for x,value in [(.755,f'{base:.6f}'),(.865,f'{tracker:.6f}'),(.985,f'{delta:+.6f}')]:
            ax.text(x,y,value,ha='right',va='center',fontsize=11,color=color if x==.985 else '#242827',family='Times New Roman')
    return first+len(rows)+2


def render(frame, method):
    fig = plt.figure(figsize=(29,44),facecolor='white')
    fig.suptitle(f'Frozen baseline vs {NAMES[method]}',x=.5,y=.99,fontsize=23,fontweight='bold')
    fig.text(.5,.972,'Feature-level absolute-agreement ICC(A,1) on the same participants and valid samples',ha='center',fontsize=14)
    fig.text(.5,.954,'Open blue circle: baseline     Filled orange diamond: '+NAMES[method]+'     Δ = tracker − baseline; positive favors the tracker',ha='center',fontsize=12)
    axes = [fig.add_axes([.018+i*.327,.04,.313,.895]) for i in range(3)]
    for ax in axes:
        ax.set_xlim(0,1)
        ax.set_ylim(216,0)
        ax.axis('off')
    groups = [PANELS[:4],PANELS[4:5],PANELS[5:]]
    total = 0
    for ax,panels in zip(axes,groups):
        start = 2
        for task,condition,title in panels:
            section = frame[frame.task.eq(task)&frame.condition.eq(condition)]
            pivot = section.pivot(index=KEYS,columns='method',values='icc').reindex(columns=METHODS).dropna().sort_values('stage7',ascending=False,kind='stable')
            rows = section[section.method.eq('baseline')].set_index(KEYS).loc[pivot.index].reset_index().copy()
            rows['baseline'] = pivot.baseline.to_numpy()
            rows[method] = pivot[method].to_numpy()
            rows['label'] = rows.apply(feature_label,axis=1)
            assert rows.label.is_unique,(task,condition)
            start = draw_section(ax,rows,title,method,start)
            total += len(rows)
    assert total==578,total
    fig.text(.5,.022,'Same 578 paired feature definitions and Stage 7 ordering as the ranked atlas. Numbers are rounded to six decimal places.',ha='center',fontsize=11.5)
    target = DEST/f'paired_feature_icc_baseline_vs_{method}.png'
    target.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(target,dpi=180,facecolor='white')
    plt.close(fig)
    return target


if __name__=='__main__':
    font = 'Times New Roman'
    path = subprocess.check_output(['fc-match','-f','%{file}',font+':style=Regular'],text=True)
    assert font_manager.FontProperties(fname=path).get_name()==font,path
    font_manager.fontManager.addfont(path)
    plt.rcParams.update({'font.family':font,'axes.unicode_minus':True})
    data = pd.read_csv(SOURCE,dtype={key:str for key in KEYS},keep_default_na=False)
    data['icc'] = pd.to_numeric(data.icc,errors='coerce')
    data = data.query("cohort=='all' and support=='common' and atlas_eligible")
    for method in ['cotracker','alltracker']:
        print(render(data,method))
