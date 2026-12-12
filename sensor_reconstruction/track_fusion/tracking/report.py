"""Build the extension report from completed server-run tables."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from shared.inputs import RUN

SENSOR_NAMES = {'6360': 'Lumbar', '7490': 'Sternum', '7507': 'Forehead'}
TASK_NAMES = {'walk': 'Walking', 'sit_to_stand': 'Chair rise', 'turn_360': 'Turn', 'tug': 'TUG', 'sway': 'Standing'}


def fmt(value, decimals=2):
    return f'{value:.{decimals}f}' if pd.notna(value) else 'Unavailable'


def metric(summary, task, sensor, method, band, field, condition=None):
    data = summary.query("task == @task and sensor == @sensor and method == @method and band == @band and signal == 'Accelerometer' and cohort == 'evaluation'")
    if condition is not None:
        data = data[data.condition.eq(condition)]
    return data[field].iloc[0] if len(data) else np.nan


def chair_counts(features, audit, cohort):
    data = features.query("task == 'sit_to_stand' and cohort == @cohort and feature == 'complete_rise_count'")
    counted = data.groupby(['clip_id', 'method']).value.mean().unstack()
    rows = audit.query("task == 'sit_to_stand' and cohort == @cohort")
    return [int(counted[m].eq(5).sum()) for m in ['baseline', 'final']] + [int(rows.chair_track_rise_count.eq(5).sum()), int(rows.chair_track_rise_count.notna().sum()), len(rows)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=RUN)
    out = parser.parse_args().output
    data = pd.read_csv(out / 'final_signal_summary.csv', dtype={'sensor': str})
    feat = pd.read_csv(out / 'feature_agreement.csv', dtype={'sensors': str})
    clips = pd.read_csv(out / 'final_clip_status.csv')
    raw_features = pd.read_csv(out / 'all_features.csv')
    status = pd.read_csv(out / 'tracking_status.csv')
    gates = json.loads((out / 'gates.json').read_text())
    choices = gates['selected']
    manifest = pd.read_csv(out / 'manifest.csv')
    results = ['# Track-anchored virtual IMU results', '']
    holdout = clips.loc[clips.cohort.eq('evaluation'), 'subject'].nunique()
    results.extend([f"The lab-server run evaluated {len(clips)} paired clips from {clips.subject.nunique()} participants across all five tasks. The movement settings were chosen on five development participants. The movement comparisons below use the other {holdout} participants where paired trials were available. Standing is exploratory because prior standing tuning used the cohort.", ''])
    results.extend([f"Camera tracking completed for {status.tracking_status.isin(['cached', 'tracked']).sum()} of {len(status)} eligible views. The inventory includes {len(manifest)} clip–camera combinations, with {manifest.status.eq('unchecked_clock').sum()} lacking a checked camera offset.", ''])
    results.extend(['## Walking and chair rise', '', '| Outcome | Baseline | Extension | Plan target |', '| --- | ---: | ---: | --- |'])
    for sid, name in SENSOR_NAMES.items():
        values = [metric(data, 'walk', sid, m, 'size', 'size_ratio') for m in ['baseline', 'final']]
        results.append(f'| Walking {name.lower()} acceleration size ratio | {fmt(values[0])} | {fmt(values[1])} | 0.80–1.25 |')
    for task in ['walk', 'sit_to_stand']:
        values = [metric(data, task, '6360', m, 'mid', 'waveform_share') for m in ['baseline', 'final']]
        results.append(f'| {TASK_NAMES[task]} lumbar 1–3 Hz waveform share | {fmt(values[0])} | {fmt(values[1])} | Gain of 0.10 |')
    base, final, tracks, available, n = chair_counts(raw_features, clips, 'evaluation')
    results.append(f'| Five rises detected by the frozen extractor | {base}/{n} | {final}/{n} | At least 28 of 30 in the plan |')
    results.extend(['', f'The video task card detected five peaks in {tracks}/{n} held-out chair-rise clips. Pelvis tracks were usable in {available} clips.', ''])
    contact = gates['development_gates']['walking_contacts']
    results.extend([f"Development foot contacts had a median absolute error of {fmt(contact['median_error_ms'], 0)} ms among matched events and matched {fmt(100 * contact['match_fraction'], 0)}% of the recorded events. The gates were 25 ms and 90%. That decision left impact templates out of the final run.", ''])
    results.extend(['## Standing, turn and TUG', '', '| Outcome | Baseline | Track candidate | Final |', '| --- | ---: | ---: | ---: |'])
    for condition in ['eyes_open', 'eyes_closed']:
        part = feat.query("cohort == 'evaluation' and condition == @condition and feature == 'sway_acceleration_rms_horizontal'")
        values = [part.loc[part.method.eq(m), 'icc'].median() for m in ['baseline', 'lumbar', 'final']]
        results.append(f"| Lumbar horizontal RMS ICC, {condition.replace('_', ' ')} | {' | '.join(map(fmt, values))} |")
    part = feat.query("cohort == 'evaluation' and condition == 'eyes_closed' and feature == 'sway_power_AP'")
    values = [part.loc[part.method.eq(m), 'icc'].median() for m in ['baseline', 'lumbar', 'final']]
    results.append(f"| Lumbar forward–backward power ICC, eyes closed | {' | '.join(map(fmt, values))} |")
    for task in ['turn_360', 'tug']:
        values = [metric(data, task, '6360', m, 'slow', 'waveform_share') for m in ['baseline', 'tracks', 'final']]
        results.append(f"| {TASK_NAMES[task]} lumbar 0.1–1 Hz waveform share | {' | '.join(map(fmt, values))} |")
    results.extend(['', f"The locked routes were {choices['walk'].replace('_', ' ')} for walking, {choices['sit_to_stand'].replace('_', ' ')} for chair rise, {choices['turn_360'].replace('_', ' ')} for turn, {choices['tug'].replace('_', ' ')} for TUG, and {choices['sway'].replace('_', ' ')} for lumbar standing.", ''])
    for sid in choices['standing_sites']:
        site = gates['standing_sites'][sid]
        name = SENSOR_NAMES.get(sid, sid)
        open_eye, closed_eye = site['eyes_open'], site['eyes_closed']
        results.extend([f"{name} standing sway RMS ICC rose from {fmt(open_eye['baseline']['icc'])} to {fmt(open_eye['tracks']['icc'])} with eyes open and from {fmt(closed_eye['baseline']['icc'])} to {fmt(closed_eye['tracks']['icc'])} with eyes closed.", ''])
    bending = pd.read_csv(out / 'sway_bending_bootstrap.csv')
    c = bending[bending.relative_to.eq('B')].set_index('metric')
    error = c.loc['rmse', 'mean_change']
    rmse_change = 'less than 0.001' if abs(error) < .001 else fmt(error, 3)
    results.extend([f"The standing bend experiment compared its extra sensor-supervised model with lumbar-only training in {int(c.participants.min())} eyes-closed participants. Mean correlation changed by {fmt(c.loc['correlation', 'mean_change'], 3)} and the absolute difference in mean RMSE was {rmse_change} m/s². Paired intervals are in the bootstrap table.", ''])
    tug = pd.read_csv(out / 'final_tug_diagnostics.csv').query("cohort == 'evaluation'")
    results.extend([f"In held-out TUG clips, median selected-camera torso coverage was {fmt(tug.selected_camera_torso_fraction.median() * 100, 0)}% and median lumbar angular-speed correlation was {fmt(tug.angular_speed_correlation.median())}. These clip summaries leave the relative contributions of orientation error and camera coverage unresolved.", ''])
    activity = pd.read_csv(out / 'activity_accuracy.csv').set_index('method').person_balanced_accuracy
    falls = pd.read_csv(out / 'fall_auc.csv').pivot(index='condition', columns='method', values='auc')
    results.extend(['## Downstream checks', '', f"Person-balanced activity accuracy was {fmt(100 * activity.baseline, 1)}% for the baseline and {fmt(100 * activity.final, 1)}% for the extension. The recorded-signal reference was {fmt(100 * activity.real, 1)}%.", ''])
    results.extend([f"Exploratory held-participant fall-history AUC was {fmt(falls.loc['eyes_open', 'baseline'])} to {fmt(falls.loc['eyes_open', 'final'])} with eyes open and {fmt(falls.loc['eyes_closed', 'baseline'])} to {fmt(falls.loc['eyes_closed', 'final'])} with eyes closed. The classifier uses a fixed lumbar sway panel and six positive participants.", ''])
    results.extend(['## Measurement and coverage', '', 'Acceleration size is the 0.1–6 Hz three-axis RMS ratio. Waveform share uses a linear sensor-axis map fitted to the opposite half of each clip, at the existing clock alignment. Negative values mean the prediction has more squared error than using zero for the centered recorded signal. These values use the same definition for each method within this run. The plan’s historical waveform estimates used other comparisons.', '', 'Camera geometry uses per-clip weak-perspective fits where synchronized 2D/3D joint correspondences support them. The moving-task comparisons use Lucas–Kanade. The CoTracker3 and AllTracker comparisons use archived pelvis tracks in standing. The bend experiment uses a fixed Matérn smoother and pooled regression with lumbar and sternum pitch channels.', ''])
    (out / 'REPORT.md').write_text('\n'.join(results) + '\n')
    print('Wrote', out / 'REPORT.md', flush=True)


if __name__ == '__main__':
    main()
