"""Publish the expanded Step 3 comparison and account for every participant in every row."""

import json

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from inputs import CACHE, OUT, inventory
from compare import METHODS, PRIMARY, SECONDARY, SWAY, format_table, score
from plot_step3 import main as plot_agreement

ROOT = OUT.parent
KEY = ['subject', 'task', 'condition', 'feature']
VALUES = ['real', *METHODS]


def predictions():
    strict = pd.read_csv(ROOT / 'strict/participant_predictions.csv')
    people = inventory()[['subject', 'cohort']].drop_duplicates()
    assert len(people) == people.subject.nunique() == 40
    template = strict[['task', 'condition', 'feature', 'unit']].drop_duplicates()
    grid = people.merge(template, how='cross')
    parts = []
    for name in ['walking', 'turns', 'standing_added']:
        parts.append(pd.read_csv(OUT / f'{name}.csv').assign(source=name))
    parts.append(strict.query("task=='sway'").assign(rule='original_step2_setting', source='strict'))
    # Keep rise counts from the primary view even when fewer than five are detected.
    chair_sources = ['chair', 'chair_alternate', 'chair_crop']
    if (OUT / 'chair_recorder.csv').exists():
        chair_sources.append('chair_recorder')
    chair = []
    for rank, source in enumerate(chair_sources):
        d = pd.read_csv(OUT / f'{source}.csv').assign(source=source, rank=rank)
        if source in ['chair', 'chair_alternate']:
            tag = '_alternate' if source == 'chair_alternate' else ''
            for (s, task), group in d.groupby(['subject', 'task']):
                selections = json.loads((CACHE / f'{s}_{task}{tag}_selection.json').read_text())
                d.loc[group.index, 'camera'] = selections[0]['camera']
        chair.append(d)
    old_chair = strict[strict.feature.isin(SECONDARY)].copy()
    chair.append(old_chair.assign(source='strict', rank=len(chair), rule='original_clip_endpoints', camera='archived'))
    d = pd.concat(chair, ignore_index=True)
    # A longer original recording supersedes its truncated task cut for counting, for any count.
    d.loc[d.source.eq('chair_recorder') & d.feature.eq('complete_rise_count'), 'rank'] = -1
    d['valid'] = np.isfinite(d[VALUES]).all(axis=1)
    d = d.sort_values(['valid', 'rank'], ascending=[False, True], kind='stable')
    parts.append(d.drop_duplicates(KEY))
    methods = pd.concat(parts, ignore_index=True)
    provenance = ['rule', 'source', 'camera', 'reference_rule', 'real_start', 'real_end', 'virtual_start', 'virtual_end']
    pairs = grid.merge(methods[KEY + VALUES + provenance], on=KEY, how='left', validate='one_to_one')
    pairs['in_comparison'] = np.isfinite(pairs[VALUES]).all(axis=1)
    pairs['status'] = 'paired'
    filmed = set(inventory()[['subject', 'task', 'condition']].itertuples(index=False, name=None))
    for row in pairs[~pairs.in_comparison].itertuples():
        if (row.subject, row.task, row.condition) not in filmed:
            reason = 'no_task_video'
        elif row.feature == 'sway_power_AP':
            reason = 'standing_interval_under_10_seconds'
        elif row.feature == 'five_rise_duration':
            reason = 'five_complete_rises_unavailable'
        elif row.feature == 'tug_total_duration':
            reason = 'rise_and_final_seat_unavailable'
        else:
            reason = 'usable_paired_signal_unavailable'
        pairs.loc[row.Index, 'status'] = reason
    assert len(pairs) == 640 and not pairs.duplicated(KEY).any()
    original_pairs = pd.MultiIndex.from_frame(strict.loc[strict.in_comparison, KEY])
    expanded_pairs = pd.MultiIndex.from_frame(pairs.loc[pairs.in_comparison, KEY])
    assert original_pairs.difference(expanded_pairs).empty
    assert (pairs.current == pairs.height)[pairs.in_comparison & ~pairs.feature.eq('gait_speed')].all()
    assert (pairs.height == pairs.height_standing)[pairs.in_comparison & ~pairs.task.eq('sway')].all()
    return pairs


def plot_coverage(table):
    labels = ['Gait speed', 'Cadence', 'Stride time CV', 'Turn duration', 'Turn peak speed', 'Complete rises', 'Five-rise duration', 'Timed Up and Go', 'Eyes open, RMS and power', 'Eyes closed, RMS', 'Eyes closed, power']
    shown = table.iloc[[0, 1, 2, 3, 4, 5, 6, 7, 8, 12, 15]].reset_index(drop=True)
    assert table.strict.iloc[8:12].nunique() == table.expanded.iloc[8:12].nunique() == 1
    assert table.strict.iloc[12:15].nunique() == table.expanded.iloc[12:15].nunique() == 1
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    y = np.arange(len(shown))
    ax.hlines(y, shown.strict, shown.expanded, color='#c2c8ca', lw=2)
    ax.scatter(shown.strict, y, s=31, facecolors='white', edgecolors='#666d70', label='Original')
    ax.scatter(shown.expanded, y, s=30, color='#006c85', label='Expanded')
    for i, row in shown.iterrows():
        ax.text(41.2, i, f'{row.strict} → {row.expanded}', va='center', fontsize=11)
    ax.set(yticks=y, yticklabels=labels, xlabel='Participants with paired measurements', xlim=(-0.9, 48.2), xticks=[0, 10, 20, 30, 40], ylim=(len(shown) - 0.5, -0.65))
    ax.grid(axis='x', color='#e3e5e5', linewidth=0.7)
    ax.spines['left'].set_visible(False)
    ax.tick_params(axis='y', length=0)
    ax.legend(loc='lower center', bbox_to_anchor=(0.49, 1.0), ncol=2, frameon=False)
    fig.tight_layout()
    fig.savefig(ROOT / 'subject_coverage.png', dpi=220, bbox_inches='tight', pad_inches=0.08)
    plt.close(fig)


def markdown_table(table):
    lines = ['| ' + ' | '.join(table.columns) + ' |', '| ' + ' | '.join(['---'] * len(table.columns)) + ' |']
    lines.extend('| ' + ' | '.join(map(str, row)) + ' |' for row in table.itertuples(index=False, name=None))
    return '\n'.join(lines)


def main():
    pairs = predictions()
    metrics = score(pairs)
    order = [*PRIMARY, *SECONDARY, *SWAY.values()]
    metrics['order'] = metrics.feature.map(order.index) + metrics.condition.map({'eyes_open': 0, 'eyes_closed': 4}).fillna(0)
    metrics = metrics.sort_values(['cohort', 'order']).drop(columns='order')
    pooled = metrics.query("cohort=='all'").copy()
    table = format_table(pooled)
    old = pd.read_csv(ROOT / 'strict/agreement.csv').query("cohort=='all'")
    keys = ['task', 'condition', 'feature']
    coverage = pooled[keys + ['n']].merge(old[keys + ['n']], on=keys, validate='one_to_one', suffixes=('_new', '_old'))
    coverage = coverage.rename(columns={'n_new': 'expanded', 'n_old': 'strict'})
    missing = pairs[~pairs.in_comparison]
    missing_ids = missing.groupby(keys).subject.agg(', '.join).rename('missing_subjects')
    coverage = coverage.join(missing_ids, on=keys).fillna({'missing_subjects': ''})
    coverage['cohort_total'] = pairs.subject.nunique()
    assert (coverage.expanded >= coverage.strict).all() and metrics.shape[0] == 48
    pairs.to_csv(ROOT / 'participant_predictions.csv', index=False)
    metrics.to_csv(ROOT / 'agreement.csv', index=False)
    table.to_csv(ROOT / 'feature_table.csv', index=False)
    coverage.to_csv(OUT / 'coverage_by_feature.csv', index=False)
    missing[KEY + ['status']].to_csv(OUT / 'missing_by_subject.csv', index=False)
    plot_agreement(ROOT)
    plot_coverage(coverage)
    g = pooled[pooled.feature.eq('gait_speed')].iloc[0]
    walk = pd.read_csv(OUT / 'walking.csv')
    speeds = walk[walk.feature.eq('gait_speed')]
    original_speed = pd.read_csv(ROOT / 'strict/participant_predictions.csv').query("feature=='gait_speed' and in_comparison").set_index('subject')
    np.testing.assert_allclose(speeds.set_index('subject').loc[original_speed.index, VALUES], original_speed[VALUES], atol=1e-8, rtol=0)
    strides = pd.read_csv(ROOT / 'height_gait_strides.csv')
    speed_counts = []
    for r in speeds.itertuples():
        selected = strides[(strides.subject == r.subject) & (strides.kind == ('relaxed' if r.rule.startswith('relaxed') else 'standard'))]
        selected = selected[selected.no_turn if r.rule.endswith('nonturn') else selected.straight]
        side_means = selected.groupby(['source', 'side']).speed.mean().groupby('source').mean()
        np.testing.assert_allclose([side_means[k] for k in ['real', 'current', 'height']], [r.real, r.current, r.height], atol=1e-8)
        counts = selected.groupby('source').size()
        sides = selected.groupby('source').side.agg(lambda x: '+'.join(sorted(set(x))))
        speed_counts.append(dict(subject=r.subject, real_strides=counts.real, current_strides=counts.current, height_strides=counts.height, real_sides=sides.real, current_sides=sides.current, height_sides=sides.height))
    speeds.merge(pd.DataFrame(speed_counts), on='subject', validate='one_to_one').to_csv(ROOT / 'height_gait_by_participant.csv', index=False)
    spans = [r | dict(subject=s) for s in sorted(speeds.subject) for r in json.loads((CACHE / f'{s}_walking_intervals.json').read_text())]
    pd.DataFrame(spans).to_csv(OUT / 'walking_intervals.csv', index=False)
    added = speeds[~speeds.subject.isin(original_speed.index)]
    added_errors = [(added.real - added[k]).abs().mean() for k in ['current', 'height']]
    horizontal = pooled[pooled.feature.eq(SWAY['horizontal'])].set_index('condition')
    combined = table[['Feature', 'Unit', 'Paired n', *METHODS.values()]].copy()
    combined.insert(2, 'Original n', coverage.strict.to_numpy())
    report = f"""# Step 3. Comparison with the recorded IMU

All three walking features now include {int(g.n)} of 40 participants. Among these people height correction reduced gait-speed mean absolute error from {g.current_mae:.3f} to {g.height_mae:.3f} m/s and raised absolute-agreement ICC from {g.current_icc:.3f} to {g.height_icc:.3f}. The original bilateral-stride comparison included 19 people. Within the {len(added)} newly included people, the corresponding errors were {added_errors[0]:.3f} and {added_errors[1]:.3f} m/s.

Each cell gives mean absolute error (MAE) in the listed unit followed by ICC(A,1). Each participant contributes one recorded value and one estimate per method, per feature and condition. All three methods use the same participants and camera data within a row. The pooled analysis includes 5 development and 35 evaluation participants.

{markdown_table(combined)}

## Horizontal sway

The original Step 2 scatterplot labels the selected method's horizontal RMS ICC(A,1), 0.695 eyes open and 0.645 eyes closed. These are the horizontal RMS rows of its table. The 39 in the eyes-open participant-count column is the number of people. The original 0.396 ICC is a different measurement, eyes-closed forward–backward power with the current method. In the expanded analysis, horizontal sway ICC is {horizontal.loc['eyes_open','height_standing_icc']:.3f} eyes open and {horizontal.loc['eyes_closed','height_standing_icc']:.3f} eyes closed, each with {int(horizontal.loc['eyes_closed','n'])} people.

## How participants were recovered

- Walking uses recorded heights and common observed intervals. The original extractor required accepted strides on both sides and a height in its lookup table. We used the source participant metadata to fill missing height records, recovered camera offsets from the recorder clocks, and reconstructed additional walking bouts. For Sub021 the shared session clock separated a short walking attempt from the six-minute attempt within the same recording. The two newly reconstructed walking participants had visually checked moving-person tracks. Gait speed first uses both feet and then a valid single side or relaxed stance detection on non-turning strides. Cadence uses step times. Stride variability can use as few as two same-side cycle observations and is correspondingly sensitive to individual strides. The rule and observed seconds for each participant are in `coverage/walking.csv`. Gait speed describes the observed walking bouts. Available-side averages use the observed foot or feet in each sensor stream. The original 19 participants have exactly the same recorded and virtual gait speeds in both analyses. Across the full cohort, 21 people qualified under the bilateral rule, 15 used the available-side rule and four used the relaxed stance rule.
- Turning pairs overlapping turns in the same direction. An unmatched additional detection can be left out while the participant contributes the observed matched turns.
- Chair tasks use full trial recordings. Real and virtual thigh orientation separately determine the start and finish of each event. Alternate views and a chair-focused reconstruction recover additional observed endpoints. Camera choice follows availability and visible motion. For remaining truncated task clips we decoded the original recorder footage, verified the overlapping frames against the task video, and reconstructed the chair transitions in the extended footage. In these cases the comparison uses independently measured elapsed durations for the same trial. Rise count uses the extended original recording when reconstructed, then the first usable view, regardless of the number of detected rises. Five-rise duration requires five observed rises. Timed Up and Go requires both the initial rise and final sitting event in the same trial and camera, with elapsed time measured between them. The participant can be out of view during the intervening walk. Frame review identified a coat as the primary camera-2 track for both Sub006 chair tasks. Those reconstructions were excluded. The Sub006 TUG video and reference both show two attempts. Separate observed attempts are paired in order. Their endpoints and the paired durations used for the participant mean are in `coverage/tug_repetitions.csv`. Sub007 had opposing calibrated thigh axes during the TUG. The left thigh had a median angle of 160° from upright and the right had 25°. The reference uses the right thigh. For the additional Sub011 reference we verified the raw thigh calibration against the overlapping cleaned IMU samples. Recorded and virtual endpoints and their sources are in `participant_predictions.csv`.
- The two added eyes-closed trials use the selected Step 2 Lucas–Kanade pelvis setting and a gain fitted to the original 37 people. Sub009 uses a continuous interval on one side of a hardware timestamp gap. Sub022 uses a measured camera offset. Existing Step 2 standing predictions retain their original leave-one-participant-out fits. Standing setting selection used this dataset, so pooled agreement is exploratory.
- Sub012 has no available standing, turning or five-rise task video. Sub013 has no available turning or five-rise video and less than ten usable seconds for eyes-closed power. The exclusion file gives each missing participant and feature. Each reported clinical duration has observed endpoints in both modalities.

## Files and reproduction

`agreement.csv` contains numeric agreement for all participants, development participants and evaluation participants. `coverage/coverage_by_feature.csv` compares the old and new counts. `coverage/missing_by_subject.csv` lists every unavailable pair. `subject_coverage.png` shows counts and `method_comparison.png` shows agreement. `strict/` preserves the original comparison, including its stride-level data. The expanded stride observations are in `height_gait_strides.csv`. The expanded walking intervals and clock bounds are in `coverage/walking_intervals.csv`. Camera selections, chair endpoints and the per-feature walking rules are in `coverage/`.

Run `bash reconstruct_sensors_by_camera/Evaluation/step1/step3/coverage/run_coverage.sh` from the project root on the lab server. The run uses the frozen GVHMR, WIMUSim and IMU analysis code, previously computed Step 2 and strict results, and cached camera reconstructions under `{CACHE}`.
"""
    (ROOT / 'RESULTS.md').write_text(report)


if __name__ == '__main__':
    main()
