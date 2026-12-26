"""Participant-level feature comparisons with pointwise uncertainty, including missing rows."""
from pathlib import Path
import pandas as pd,numpy as np
from common import ROOT,save,colors,plt
from clinical import ENTRIES,CAND
H=Path(__file__).resolve().parent
WALK={'gait_speed':'Speed','cadence':'Cadence','step_time':'Step time','stride_time':'Stride time',
      'step_time_sd':'Step time SD','step_time_cv':'Step time CV','stride_time_sd':'Stride time SD',
      'stride_time_cv':'Stride time CV','double_support_percent':'Double support (%)','stride_length':'Stride length',
      'harmonic_ratio':'Harmonic ratio','gait_acceleration_rms':'Acceleration RMS',
      'step_regularity':'Step regularity','stride_regularity':'Stride regularity'}
TURN={'turn_peak_angular_speed':'Peak angular speed','turn_mean_angular_speed':'Mean angular speed','turn_step_count':'Step count'}
TUG={'tug_total_duration':'Total duration','tug_chair_rise_duration':'Chair rise',
     'tug_outward_walk_duration':'Outward walk','tug_180_turn_duration':'180° turn',
     'tug_return_walk_duration':'Return walk','tug_chair_turn_and_sit_duration':'Turn and sit',
     **{k:'Turn '+v.lower() for k,v in TURN.items()}}
CHAIR={'five_rise_duration':'Five rises','rising_duration':'Rising duration','lowering_duration':'Lowering duration',
       'sit_to_stand_peak_vertical_velocity':'Peak vertical speed','sit_to_stand_mean_concentric_power':'Power',
       'relative_sit_to_stand_mean_concentric_power':'Relative power','rising_peak_trunk_angular_speed':'Peak trunk angular speed'}
SWAY={'sway_acceleration_rms_ML':'RMS ML','sway_acceleration_rms_AP':'RMS AP',
      'sway_acceleration_rms_horizontal':'RMS horizontal','sway_acceleration_path_length':'Path length',
      'sway_acceleration_range_ML':'Range ML','sway_acceleration_range_AP':'Range AP',
      'sway_centroidal_frequency_ML':'Centroid frequency ML','sway_centroidal_frequency_AP':'Centroid frequency AP',
      'sway_extended_lumbar_acceleration_duration_normalized_jerk_cost':'Jerk cost','sway_acceleration_ellipse_95_area':'Ellipse area'}
LABELS=dict(walking=WALK,tug=TUG,sit_to_stand=CHAIR,turn_360={'turn_duration':'Duration',**TURN},
            sway_eyes_open=SWAY,sway_eyes_closed=SWAY)
assert {(g,k) for g,features in LABELS.items() for k in features}==set(ENTRIES)
def count_label(n):return str(int(n)) if pd.notna(n) and n>0 else '—'
GROUPS={'walking':'Walk','tug':'TUG','turn_360':'360° turn','sit_to_stand':'Chair rise','sway_eyes_closed':'Eyes closed','sway_eyes_open':'Eyes open'}
keys=['group','feature']
def table(file):
    df=pd.read_csv(H/file)
    assert df.groupby('method').size().eq(54).all()
    assert ((df['keys']==0)|(df['keys']==df.expected)).all()
    assert df[['icc','icc_lo','icc_hi']].abs().max().max()<=1.05
    if file=='same.csv':
        assert df.strong.dtype==bool and df.strong.notna().all()
        assert df.loc[df.strong,'n'].ge(20).all()
    return df
def plot(same,whole,groups,file):
    index=[]; labels=[]; gaps=[]
    for group in groups:
        a=[(g,f) for g,f in ENTRIES if g==group]
        assert len(a)==len(LABELS[group])
        gaps.append(len(index))
        index+=a
        labels+=[LABELS[g][f] for g,f in a]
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
                ax.set_yticks(y,[label+'   '+count_label(count) for label,count in zip(labels,x.n)],fontsize=11)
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
