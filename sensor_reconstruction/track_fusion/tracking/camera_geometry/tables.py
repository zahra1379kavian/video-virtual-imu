"""Render manuscript tables and participant bootstrap intervals for the saved classifiers."""

import numpy as np
import pandas as pd

from camera_geometry.geometry import OUT

CONDITIONS = [('sway','eyes_open','Standing open'),('sway','eyes_closed','Standing closed'),('sit_to_stand','5x','Chair rise'),('turn_360','1x','Turn'),('tug','3m_walkway','TUG'),('walk','6min','Walk')]
REGIONS = ['lumbar','sternum','forehead','upper arm','forearm','hand','thigh','shank','foot']


def markdown(columns, data):
    header = ['| '+' | '.join(columns)+' |','| '+' | '.join(['---']*len(columns))+' |']
    return '\n'.join(header+['| '+' | '.join(map(str,row))+' |' for row in data])


def fall_intervals():
    frame = pd.read_csv(OUT/'fall_predictions.csv')
    rng = np.random.default_rng(72026)
    output = []
    for condition,g in frame.groupby('condition'):
        p = g.pivot(index=['subject','faller'],columns='method',values='probability')
        pos,neg = [p[p.index.get_level_values('faller')==label] for label in [True,False]]
        pi = rng.integers(len(pos),size=(5000,len(pos)))
        ni = rng.integers(len(neg),size=(5000,len(neg)))
        boot,point = {},{}
        for method in ['real','baseline','final']:
            delta = pos[method].to_numpy()[:,None]-neg[method].to_numpy()
            scores = (delta>0)+.5*(delta==0)
            boot[method] = scores[pi[:,:,None],ni[:,None,:]].mean((1,2))
            point[method] = scores.mean()
        point['final_minus_baseline']=point['final']-point['baseline']
        boot['final_minus_baseline']=boot['final']-boot['baseline']
        for method in point:
            low,high = np.percentile(boot[method],[2.5,97.5])
            output.append(dict(condition=condition,method=method,participants=len(p),fallers=len(pos),estimate=point[method],lower=low,upper=high))
    pd.DataFrame(output).to_csv(OUT/'fall_intervals.csv',index=False)


def main():
    fall_intervals()
    x = pd.read_csv(OUT/'section6_region.csv').query("cohort=='evaluation' and signal=='Accelerometer'").set_index(['region','task','condition','band'])
    sections = ['# Stage 7 paper tables','Cells in the signal tables show the frozen virtual IMU followed by the locked final IMU. Region summaries use the median across repeated clips and both sides within a participant, then the median across participants. The evaluation cohort contributes up to 34 people. Coverage varies by task and sensor. A size ratio of 1 is ideal. A larger held-half waveform share indicates better prediction of the worn signal. [All 15 sensors and participant counts](results/section6_sensor.csv)']
    for band,metric,title in [('size','size_ratio','Accelerometer size ratio, 0.1–6 Hz'),('slow','waveform_share','Accelerometer waveform share, 0.1–1 Hz'),('mid','waveform_share','Accelerometer waveform share, 1–3 Hz'),('high','waveform_share','Accelerometer waveform share, 3–6 Hz')]:
        lines = []
        for region in REGIONS:
            row = [region.capitalize()]
            for task,c,_ in CONDITIONS:
                v = x.loc[(region,task,c,band)]
                row.append(f'{v[metric+"_baseline"]:.2f} → {v[metric+"_final"]:.2f}')
            lines.append(row)
        sections.extend(['## '+title,markdown(['Site',*[c[2] for c in CONDITIONS]],lines)])
    f = pd.read_csv(OUT/'features_by_type.csv').query("cohort=='evaluation'")
    names = ['feature_definitions','lower_error','equal_error','higher_error','beats_other_person']
    counts = f.groupby(['task','condition'])[names].sum()
    lines = [[label,*counts.loc[(task,cond)].astype(int)] for task,cond,label in CONDITIONS]
    sections.extend(['## Movement features on common participants','Each definition includes its axis, unit and sensor set. Features require at least three common participants. Changes count reductions or increases in mean absolute error compared with the frozen baseline. The final column compares the final virtual IMU with the leave-one-person-out worn-feature mean. [ICCs, rank correlations, error and denominators](results/paired_feature_agreement.csv) · [Breakdown by feature type](results/features_by_type.csv)',markdown(['Task','Definitions','Lower error','Equal error','Higher error','Better than peer mean'],lines)])
    m = pd.read_csv(OUT/'scoreboard/person_matching_summary.csv')
    lines = []
    for task,cond,label in CONDITIONS:
        block = m[(m.task==task)&(m.condition==cond)].set_index('method')
        lines.append([label,int(block.iloc[0].clips),f'{block.iloc[0].chance:.1%}',f'{block.loc["baseline","accuracy"]:.1%}',f'{block.loc["candidate","accuracy"]:.1%}'])
    sections.extend(['## Person matching','Matching uses the available clips from both cohorts, with a reference feature vector from the same task and condition. Walking chance accounts for the number of clips per person. [Clip-level matches](results/scoreboard/person_matching.csv)',markdown(['Task','Clips','Chance','Baseline','Final'],lines)])
    activity = pd.read_csv(OUT/'activity_accuracy.csv').set_index('method')
    falls = pd.read_csv(OUT/'fall_auc.csv').set_index(['condition','method'])
    lines = []
    for method,label in [('real','Worn'),('baseline','Frozen virtual'),('final','Stage 7 virtual')]:
        lines.append([label,f'{activity.loc[method].iloc[0]:.1%}',f'{falls.loc[("eyes_open",method),"auc"]:.3f}',f'{falls.loc[("eyes_closed",method),"auc"]:.3f}'])
    sections.extend(['## Downstream outcomes','Activity uses participant-balanced accuracy and five task classes. The fall-history classifier uses leave-one-participant-out predictions and a fixed five-feature panel, with six fallers in each eye condition. [Activity recall](results/activity_recall.csv) · [Participant bootstrap intervals for fall AUC](results/fall_intervals.csv)',markdown(['Input','Activity accuracy','Fall AUC, eyes open','Fall AUC, eyes closed'],lines)])
    (OUT.parent/'PAPER_TABLES.md').write_text('\n\n'.join(sections)+'\n')


if __name__=='__main__':
    main()
