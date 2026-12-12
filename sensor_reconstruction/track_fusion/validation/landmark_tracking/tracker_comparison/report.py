"""Write the human-readable Step 2 results and a reproducibility receipt."""
import json
import platform

import pandas as pd

from sweep import FEATURES, HERE, OUT, SHINS, step1

NAMES = dict(lk='Lucas–Kanade', cotracker='CoTracker', keypoints='Body keypoints', ch1='camera 1', ch2='camera 2', ch3='camera 3', average='average of usable cameras', pelvis='pelvis only', lean='trunk lean', both='pelvis plus trunk lean', pelvis_trunk_shin='pelvis plus upper trunk plus shin', pendulum='unfitted pendulum', scaled='one fitted scale', rescale='rescaled current waveform', rescale_tilt='rescaled tilt-only waveform')
LABELS = dict(ap='Forward–backward RMS', ml='Side-to-side RMS', horizontal='Horizontal RMS', power='Forward–backward power')


def setting(row):
    words = [NAMES[row.tracker], NAMES[row.camera], NAMES[row.motion], NAMES[row.conversion], f'0.1–{row.upper_hz:g} Hz']
    return ', '.join(words)


def main():
    best = pd.read_csv(OUT / 'best_settings.csv')
    ranks = pd.read_csv(OUT / 'ranking.csv')
    all_scores = pd.read_csv(OUT / 'all_settings.csv')
    direct = pd.read_csv(OUT / 'pelvis_vs_three_regions.csv')
    pred = pd.read_csv(OUT / 'best_predictions.csv')
    shins = [json.loads(p.read_text()) for p in SHINS.glob('*.json')]
    sides = pd.Series([r['side'] for r in shins if r['status'] == 'prepared']).value_counts()
    lines = ['# Step 2 standing results', '', 'The sweep attempted all 39 eyes-open and 37 eyes-closed standing clips. The main grid contains 384 settings per condition, including 96 tilt-only rescaling variants. The target is recorded lumbar acceleration. A separate 96-setting sensitivity per condition uses a tilt-only reference for both sensors.', '']
    lines += [f"Shin measurements used the left leg in {sides.get('left', 0)} camera views and the right leg in {sides.get('right', 0)}. Side selection used landmark visibility with left precedence for ties. Region-specific tracking and geometry checks further determine the usable sample in each comparison.", '']
    for cond in ['eyes_open', 'eyes_closed']:
        scores = best[best.condition == cond].set_index('feature')
        row = scores.loc['horizontal']
        lines += ['## ' + cond.replace('_', ' ').capitalize(), '', f'**{setting(row)}.** This setting beat both MAE controls on {row.features_beating_both:.0f} of 4 endpoints. Its horizontal RMS estimate came from the camera method for {row.n_camera:.0f} of {row.n_reference:.0f} participants.', '']
        lines += ['| Endpoint | Camera / scored | Spearman ρ | Current ρ | ICC(A,1) | Current ICC | MAE | Current MAE | Other-person mean MAE |', '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
        for f in FEATURES:
            r = scores.loc[f]
            lines.append(f'| {LABELS[f]} | {r.n_camera:.0f} / {r.n_reference:.0f} | {r.full_rho:.3f} | {r.full_current_rho:.3f} | {r.full_icc:.3f} | {r.full_current_icc:.3f} | {r.full_mae:.5f} | {r.full_current_mae:.5f} | {r.full_mean_mae:.5f} |')
        only = ranks[(ranks.condition == cond) & (ranks.available_position == 1)].iloc[0]
        options = ['condition', 'tracker', 'camera', 'motion', 'upper_hz', 'conversion']
        observed = all_scores[all_scores[options].eq(only[options]).all(axis=1) & all_scores.feature.eq('horizontal')].iloc[0]
        complete = int(((ranks.condition == cond) & (ranks.features_beating_both == 4)).sum())
        lines += ['', f'{complete} of 384 settings beat both MAE controls on all four endpoints. When scored only on the people each method could measure, the top-ranked setting was {setting(only)}. It supplied horizontal RMS for {observed.n_camera} of {observed.n_reference} people.', '']
        camera_missing = pred[(pred.condition == cond) & pred.horizontal.isna()].subject.tolist()
        if camera_missing:
            lines += ['The fixed-cohort horizontal RMS comparison used the current IMU for ' + ', '.join(camera_missing) + '.', '']
    lines += ['RMS errors are in m/s². Power errors are in m²/s⁴. The current IMU and the other-person mean are scored on the same people as the selected setting. Sub013’s short eyes-closed recording supports RMS. Its standing interval falls below the 10 s minimum for power.', '']
    lines += ['## Does adding the upper trunk and shin help?', '', 'Each contrast holds the tracker, camera, filter and conversion fixed. Only people with an estimate from both region choices enter the contrast. The counts describe 96 related settings per condition.', '', '| Condition | Endpoint | Three regions lower MAE | Equal MAE | Three regions higher MAE | Median MAE change (three minus pelvis) |', '| --- | --- | ---: | ---: | ---: | ---: |']
    for cond in ['eyes_open', 'eyes_closed']:
        for f in FEATURES:
            g = direct[(direct.condition == cond) & (direct.feature == f)].change_mae.dropna()
            lines.append(f"| {cond.replace('_', ' ').capitalize()} | {LABELS[f]} | {(g < -1e-12).sum()} | {(g.abs() <= 1e-12).sum()} | {(g > 1e-12).sum()} | {g.median():+.5f} |")
    lines += ['', 'With the other choices fixed at each full-cohort winner, the matched horizontal RMS comparisons were as follows.', '', '| Condition | Paired people | Pelvis ρ / ICC / MAE | Three regions ρ / ICC / MAE |', '| --- | ---: | --- | --- |']
    for cond in ['eyes_open', 'eyes_closed']:
        row = best[(best.condition == cond) & (best.feature == 'horizontal')].iloc[0]
        mask = (direct.condition == cond) & (direct.feature == 'horizontal')
        for key in ['tracker', 'camera', 'upper_hz', 'conversion']:
            mask &= direct[key] == row[key]
        r = direct[mask].iloc[0]
        lines.append(f"| {cond.replace('_', ' ').capitalize()} | {r.n_paired} | {r.pelvis_rho:.3f} / {r.pelvis_icc:.3f} / {r.pelvis_mae:.5f} | {r.three_rho:.3f} / {r.three_icc:.3f} / {r.three_mae:.5f} |")
    lines += ['', '## Interpretation and files', '', 'The gains and mean controls leave out the person being scored. The choice among settings uses this same cohort, so the winning metrics are exploratory. The three-region estimate assumes the measured sites sway together around the ankle. Camera geometry and landmark scale remain approximate.', '', '[All settings and metrics](all_settings.csv) · [Rankings](ranking.csv) · [Selected settings](best_settings.csv) · [Participant predictions](best_predictions.csv) · [Matched region comparisons](pelvis_vs_three_regions.csv) · [Same-rule tilt sensitivity](tilt_matched_sensitivity.csv) · [Code and methods](../../../step1/step2/README.md)', '', '![Recorded and virtual horizontal sway RMS](horizontal_sway.png)']
    (OUT / 'RESULTS.md').write_text('\n'.join(lines) + '\n')
    sources = list(sorted(HERE.glob('*.py'))) + [HERE.parent / 'run_standing.py', HERE.parent / 'standing.py', step1.MANIFEST, step1.TRACKS.parent / 'scaled_offline.pth']
    files = ['all_settings.csv', 'ranking.csv', 'best_settings.csv', 'references.csv', 'best_predictions.csv', 'pelvis_vs_three_regions.csv', 'tilt_matched_sensitivity.csv']
    receipt = dict(main_settings_per_condition=384, symmetric_tilt_settings_per_condition=96, subjects_by_condition=pred.groupby('condition').subject.nunique().to_dict(), available_shin_views=sum(r['status'] == 'prepared' for r in shins), cotracker_shin_views=len(list(SHINS.glob('*_co.npz'))), host=platform.node(), python=platform.python_version(), devices='Linux CPUs for LK, pose and feature scoring; TITAN RTX cuda:0 for CoTracker', sha256={str(p): step1.sha256(p) for p in sources}, result_sha256={k: step1.sha256(OUT / k) for k in files})
    step1.write_json(OUT / 'run.json', receipt)


if __name__ == '__main__':
    main()
