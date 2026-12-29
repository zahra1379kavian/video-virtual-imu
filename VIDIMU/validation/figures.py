"""Draw only PNGs from the stored, matched VIDIMU analyses."""
import numpy as np
import pandas as pd
from paper_figures import layout as L
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, FuncFormatter
from paths import HERE
from evaluate import METHODS,MODEL,GROUPS,REGIONS,TASKS,PRIVATE,SOURCES

OUT=HERE/'figures/revised'
PAPER=OUT/'paper'
SUPP=OUT/'supplement'
DTYPE=['slow','mid','high']
LABEL=['0.1–1 Hz','1–3 Hz','3–6 Hz']
COLORS=[L.BLUE,L.TEAL,L.RUST]
NAMES=['GVHMR','HTD-Refine + sway correction']
GROUP=['All entries',*GROUPS]

def save(fig,name,folder=PAPER):
    folder.mkdir(exist_ok=True,parents=True)
    fig.savefig(folder/(name+'.png'),dpi=360,bbox_inches='tight',pad_inches=.07,facecolor='white')
    plt.close(fig)

def handles():
    return [Line2D([],[],marker=s,color=k,ls='none',mfc=fc,ms=8,mew=1.5,label=name)
            for k,s,fc,name in zip(COLORS,'so',['white',L.TEAL],NAMES)]

def axes(ax,labels,show=True):
    ax.set_yticks(range(len(labels)),labels if show else ['']*len(labels))
    ax.set_ylim(len(labels)-.5,-.5)
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis='x',color=L.GRID,lw=.8)
    ax.tick_params(length=0,pad=6)
    ax.tick_params(axis='y',colors=L.INK,labelsize=14)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x,_:f'{x:.3g}'.replace('-','−')))

def legend(fig,y):
    fig.legend(handles=handles(),loc='lower center',bbox_to_anchor=(.5,y),ncol=2,
               handletextpad=.35,borderaxespad=0)

def dots(ax,y,pair):
    ax.plot(pair,[y,y],color=L.RULE,lw=2,zorder=2)
    for i,x in enumerate(pair):
        ax.plot(x,y,marker='so'[i],mfc=['white',L.TEAL][i],ms=[7,8][i],
                mec=[L.BLUE,'white'][i],mew=[1.65,.85][i],zorder=3,clip_on=False)

def task_plot(s):
    d=s.query('scope=="trunk" and metric=="r"')
    fig,axs=plt.subplots(1,3,figsize=(10.1,5.65))
    fig.subplots_adjust(left=.215,right=.985,wspace=.21,bottom=.16,top=.89)
    left=min(0.,np.floor(d.estimate.min()*4)/4)
    for k,(ax,b) in enumerate(zip(axs,DTYPE)):
        axes(ax,list(TASKS.values()),k==0)
        ax.set_title(LABEL[k],fontsize=15,weight='bold',pad=5)
        ax.set_xticks(np.arange(left,1.01,.25) if left>=-.25 else np.arange(-.5,1.01,.5))
        ax.set_xlim(left-.03,1.03)
        ax.axhline(3.5,color=L.RULE,lw=1)
        for j,a in enumerate(TASKS):
            pair=d[(d.label==a)&(d.band==b)].set_index('method').loc[METHODS,'estimate']
            dots(ax,j,pair.to_numpy())
    legend(fig,.952)
    fig.text(.57,.033,'Trunk angular velocity vs. IMU orientation derivative (r)',ha='center',fontsize=15)
    save(fig,'02_trunk_angular_velocity_by_task')

def orientation(s):
    fig,axs=plt.subplots(1,2,figsize=(9.75,3.5))
    fig.subplots_adjust(left=.19,right=.97,wspace=.12,bottom=.13,top=.81)
    for k,(ax,metric,title) in enumerate(zip(axs,['tilt_mae','turn_mae'],
                      ['Inclination error (°)','Rotation change error over 0.5 s (°)'])):
        d=s[(s.scope=='region')&(s.metric==metric)].set_index(['label','method'])
        axes(ax,REGIONS,k==0)
        ax.set_title(title,fontsize=15,weight='bold',pad=7)
        ax.set_xlim(0,d.high.max()*1.04)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6))
        for j,region in enumerate(REGIONS):
            for i,method in enumerate(METHODS):
                item=d.loc[(region,method)]
                ci(ax,item,j+[-.135,.135][i],i,open_square=True)
            if j<5:ax.axhline(j+.5,color=L.GRID,lw=.65)
    legend(fig,.918)
    save(fig,'03_orientation_mae_by_region')

def ci(ax,row,y,i=1,open_square=False):
    x=row.estimate
    if np.isfinite(row.low):
        ax.hlines(y,row.low,row.high,lw=1.6,color=COLORS[i])
        ax.vlines([row.low,row.high],y-.06,y+.06,lw=1,color=COLORS[i])
    fill=open_square and i==0
    ax.plot(x,y,marker='soD'[i],ms=7.5,mec=COLORS[i] if fill else 'white',
            mfc='white' if fill else COLORS[i],mew=1.4 if fill else .95,ls='none')

def delta_plot(s):
    d=s.query('scope=="region" and metric=="r" and method=="delta"').set_index(['label','band'])
    fig,ax=plt.subplots(figsize=(9,4.6))
    axes(ax,REGIONS)
    ax.axvline(0,color=L.MUTED,lw=1)
    for j,region in enumerate(REGIONS):
        for k,b in enumerate(DTYPE):
            ci(ax,d.loc[(region,b)],j+(k-1)*.245,k)
        if j<len(REGIONS)-1:ax.axhline(j+.5,color=L.GRID,lw=.7)
    for k in range(3):
        ax.errorbar([],[],xerr=.01,fmt='soD'[k],color=COLORS[k],mec='white',ms=8,
                    capsize=3,label=LABEL[k])
    ax.legend(loc='lower center',bbox_to_anchor=(.5,1),ncol=3,borderaxespad=0)
    ax.set_xlabel('Angular velocity Δr (95% CI), HTD-Refine + sway correction − GVHMR',labelpad=10)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=7))
    save(fig,'04_angular_velocity_by_region')

def number(v,d=3):
    return f'{v:.{d}f}'.replace('-','−') if np.isfinite(v) else '—'

def score(row,sign=False):
    v=('+' if sign and row.estimate>0 else '')+number(row.estimate)
    return f'{v}  [{number(row.low)}, {number(row.high)}]' if np.isfinite(row.low) else v+'  [—]'

def text(ax,x,y,msg,weight='normal',align='center',size=13):
    ax.text(x,y,msg,ha=align,va='center',fontsize=size,weight=weight,linespacing=.97,clip_on=False)

def rule(ax,y,weight=1,color=L.INK,left=0,right=1):
    ax.plot([left,right],[y,y],color=color,lw=weight,clip_on=False)

def rank_table(q):
    data=q[(q.metric=='rho')&q.group.isin(GROUP)].set_index(['group','method'])
    items=[g for g in GROUP if g in data.index.get_level_values(0)]
    fig,ax=plt.subplots(figsize=(10.4,2.85))
    fig.subplots_adjust(0,.13,1,.99)
    ax.axis('off')
    n=len(items)
    ax.set(xlim=(0,1),ylim=(n-.5,-2.52))
    rule(ax,-2.5);rule(ax,-.5,.85);rule(ax,n-.5)
    text(ax,.01,-1.5,'Task group','bold','left')
    text(ax,.187,-1.5,'Entries','bold')
    text(ax,.368,-2.15,'Mean Spearman ρ','bold')
    rule(ax,-1.78,.7,L.RULE,.24,.50)
    text(ax,.289,-1.14,'GVHMR','bold')
    text(ax,.43,-1.14,'HTD-Refine +\nsway correction','bold')
    text(ax,.758,-1.5,'Change from GVHMR [95% CI]','bold')
    changes=data.xs('delta',level=1)
    start,end=.53,.768
    lo=min(0.,changes.low.min(),changes.estimate.min())
    hi=max(0.,changes.high.max(),changes.estimate.max())
    loc=MaxNLocator(nbins=4,steps=[1,2,2.5,5,10])
    ticks=loc.tick_values(lo,hi)
    def tx(x):return start+(x-ticks[0])/(ticks[-1]-ticks[0])*(end-start)
    for x in ticks:
        ax.vlines(tx(x),-.5,n-.5,color=L.GRID if x else L.MUTED,lw=.8,zorder=0)
        text(ax,tx(x),n-.17,f'{x:.2g}'.replace('-','−'),size=12)
    for j,g in enumerate(items):
        item=data.loc[(g,'delta')]
        text(ax,.01,j,g,align='left')
        text(ax,.187,j,str(int(item.entries)))
        for x,method in zip([.289,.43],METHODS):text(ax,x,j,number(data.loc[(g,method),'estimate']))
        if np.isfinite(item.low):
            ax.hlines(j,tx(item.low),tx(item.high),color=L.TEAL,lw=1.6)
            ax.vlines([tx(item.low),tx(item.high)],j-.10,j+.10,color=L.TEAL,lw=1)
        ax.plot(tx(item.estimate),j,'o',ms=7,color=L.TEAL,mec='white')
        text(ax,.883,j,score(item,True))
    save(fig,'01_feature_rank_agreement')

def summary_table(q,metric,clips):
    d=q[(q.metric==metric)&q.group.isin(GROUP)].set_index(['group','method'])
    cols=[g for g in GROUP if g in d.index.get_level_values(0)]
    n=int(d.loc[('All entries','gv'),'entries'])
    fig,ax=plt.subplots(figsize=(12.4,1.84))
    ax.set(xlim=(0,1),ylim=(1.5,-2.5))
    ax.axis('off')
    rule(ax,-2.5);rule(ax,-.5,.85);rule(ax,1.5)
    text(ax,.01,-1.5,'Method','bold','left')
    label='Spearman ρ' if metric=='rho' else 'ICC(A,1)'
    text(ax,.625,-2.02,'Mean '+label+' [95% CI]','bold')
    rule(ax,-1.55,.7,L.RULE,.25,1)
    for x,g in zip(np.linspace(.25,1,len(cols),endpoint=False)+.375/len(cols),cols):
        text(ax,x,-1.025,f'{g} ({int(d.loc[(g,"gv"),"entries"])})','bold',size=12.5)
        for j,m in enumerate(METHODS):
            text(ax,x,j,score(d.loc[(g,m)]),size=12.3)
    for j,m in enumerate(NAMES):
        text(ax,.01,j,m,align='left',size=12.6)
    save(fig,f'table_{metric}_{clips}_clips_{n}_entries')

def strides(measures):
    m=measures[(measures.group=='Mid-swing')&(measures.feature=='Stride time (s)')]
    pairs=m.pivot(index=['task','subject','site'],columns='source',values='value')[SOURCES].dropna()
    people=pairs.groupby(level=['task','subject']).mean()
    lo=np.floor(people.min().min()*10)/10-.015
    hi=np.ceil(people.max().max()*10)/10+.015
    fig,axs=plt.subplots(1,3,figsize=(10,3.75))
    fig.subplots_adjust(wspace=.10,bottom=.18,top=.82,left=.09,right=.985)
    for k,(a,ax) in enumerate(zip(list(TASKS)[:3],axs)):
        d=people.loc[a]
        ax.plot([lo,hi],[lo,hi],ls='--',color=L.RULE,lw=1.1)
        for j,method in enumerate(METHODS):
            ax.scatter(d.worn,d[method],s=45,marker='so'[j],ec=[L.BLUE,'white'][j],lw=[1.4,.65][j],
                       facecolor=['none',L.TEAL][j],zorder=3)
        ax.set(xlim=(lo,hi),ylim=(lo,hi),aspect='equal')
        ax.set_title(f'{TASKS[a]} (n = {len(d)})',weight='bold',fontsize=14,pad=6)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.grid(color=L.GRID,lw=.6)
        ax.tick_params(length=0,labelleft=(k==0))
    axs[0].set_ylabel('Virtual stride time (s)')
    fig.text(.54,.015,'Stride time from IMU orientations (s)',fontsize=15,ha='center')
    legend(fig,.91)
    save(fig,'05_mid_swing_stride_time')

def details(f,audit,group):
    d=f[f.group==group].set_index(['task','feature','metric','method'])
    keys=audit[audit.group==group][['task','feature']].drop_duplicates().sort_values(['task','feature'])
    h=1.05+.315*len(keys)
    fig,ax=plt.subplots(figsize=(10.2,h))
    fig.subplots_adjust(0,0,1,1)
    ax.set(xlim=(0,1),ylim=(len(keys)-.5,-2.65))
    ax.axis('off')
    rule(ax,-2.65);rule(ax,-.5);rule(ax,len(keys)-.5)
    for x,name in zip([.01,.201,.474],['Task','Feature','Paired n']):
        text(ax,x,-1.5,name,'bold','left' if x<.4 else 'center')
    for x,title in zip([.655,.885],['Spearman ρ','ICC(A,1)']):
        text(ax,x,-2.12,title,'bold')
        rule(ax,-1.65,.7,L.RULE,x-.105,x+.105)
        text(ax,x-.055,-1.07,'GVHMR','bold',size=12.5)
        text(ax,x+.055,-1.07,'Refined','bold',size=12.5)
    prev=''
    for j,(task,feat) in enumerate(keys.itertuples(index=False,name=None)):
        if task!=prev:
            if j:rule(ax,j-.5,.7,L.RULE)
            text(ax,.01,j,TASKS[task],align='left')
            prev=task
        text(ax,.201,j,feat,align='left')
        rows=audit[(audit.task==task)&(audit.feature==feat)&(audit.group==group)]
        included=rows[rows.included]
        ns=included.n if len(included) else rows.n
        label=str(ns.min()) if ns.min()==ns.max() else f'{ns.min()}–{ns.max()}'
        text(ax,.474,j,label)
        for col,(metric,m) in enumerate([(v,k) for v in ['rho','icc'] for k in METHODS]):
            key=(task,feat,metric,m)
            val=number(d.loc[key,'estimate']) if key in d.index else '—'
            text(ax,[.60,.71,.83,.94][col],j,val)
    save(fig,'features_'+group.lower().replace(' ','_'),SUPP)

def main():
    def read(stem):return pd.read_pickle(PRIVATE/(stem+'.pkl'))
    s,q=read('signal_summary'),read('feature_summary')
    rank_table(q)
    task_plot(s)
    orientation(s)
    delta_plot(s)
    measurements,audit=read('measurements'),read('eligibility')
    strides(measurements)
    keys=['task','group','feature','site']
    matched=measurements.pivot(index=['clip',*keys],columns='source',values='value')[SOURCES].dropna().reset_index()
    eligible=audit[audit.included & audit.group.isin(GROUPS)]
    clips=matched.merge(eligible,on=keys,validate='many_to_one')['clip'].nunique()
    for metric in ['rho','icc']:summary_table(q,metric,clips)
    for group in [*GROUPS,'Mid-swing']:
        details(read('by_feature'),audit,group)

if __name__=='__main__':main()
