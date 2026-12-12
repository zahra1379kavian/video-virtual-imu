"""Phase 5: figures and REPORT.md from the result tables (no computation here).

Reads results/routes/<scope>/... written by `summarize`, `atlas`, `classify` and `signal_review`, and writes
  figures/<scope>_primary_feature_icc_by_route.png    ICC with 95 % CI per feature and route
  figures/<scope>_feature_error_relative_to_GVHMR_baseline.png          mean absolute error of each route relative to R0
  figures/<scope>_all_feature_icc_by_task.png         median ICC over all extractor features, per task and route
  figures/<scope>_person_vs_seed_variance_share.png         share of the virtual value that is the person, not the seed
  figures/eval_prior_fall_classification_auc.png          classifier AUCs per route (evaluation run only)
  results/REPORT_<scope>.md                      tables and reading guide (entry point; Markdown, no HTML)

Run:  $PY -m route_comparison.report --scope dev
"""
import argparse
import sys

import numpy as np
import pandas as pd

from . import paths

ROUTES = ['R0', 'A-camera', 'A-known', 'A', 'A-text', 'P1', 'B-camera', 'B-folds', 'B']
ROUTE_NOTE = {
    'R0': 'existing GVHMR → WIMUSim (camera only)',
    'A-camera': 'VSMP-IMU without its real-IMU steps (camera only)',
    'A-known': 'VSMP-IMU with real-IMU steps, known sensor axes (other participants\' IMU)',
    'A': 'VSMP-IMU as planned, sensor axes chosen from data (other participants\' IMU)',
    'A-text': 'VSMP-IMU from one fixed sentence per task, no video (diagnostic)',
    'P1': 'POSE2IMU pipeline 1: upstream pose straight to virtual IMU, no generator, fixed axis transform (camera only, diagnostic)',
    'B-camera': 'POSE2IMU pipeline 2, fixed axis transform, no calibration (camera only)',
    'B-folds': 'POSE2IMU pipeline 2, alignment and calibration from other participants',
    'B': 'POSE2IMU pipeline 2 as published (uses the clip\'s own recorded IMU)',
}
FEATURES = [('', '', 'gait_speed', 'Gait speed', 'm/s'), ('', '', 'cadence', 'Cadence', 'steps/min'), ('', '', 'stride_time_cv', 'Stride-time CV', '%'),
            ('', '', 'turn_duration', 'Turn duration', 's'), ('', '', 'turn_peak_angular_speed', 'Peak turn speed', '°/s'),
            ('sit_to_stand', '5x', 'five_rise_duration', 'Five-rise duration', 's'),
            ('sway', 'eyes_open', 'sway_acceleration_rms_horizontal', 'Sway RMS, eyes open', 'm/s²'),
            ('sway', 'eyes_closed', 'sway_acceleration_rms_horizontal', 'Sway RMS, eyes closed', 'm/s²')]
TASK_NAME = {('walk', '6min'): 'Walk', ('turn_360', '1x'): '360° turn', ('sit_to_stand', '5x'): 'Chair rise', ('tug', '3m_walkway'): 'TUG',
             ('sway', 'eyes_open'): 'Sway, open', ('sway', 'eyes_closed'): 'Sway, closed'}


def style():
    sys.path.insert(0, str(paths.PROJECT / 'reconstruct_sensors_by_camera/Evaluation/supplement_results'))
    import common_supp
    return common_supp, common_supp.style()


def colors(c):
    return {'R0': c.INK, 'A-camera': c.BLUE, 'A-known': c.BLUE_MID, 'A': c.BLUE_LIGHT, 'A-text': '#9a9891',
            'P1': '#8a5cc2', 'B-camera': c.ACCENT, 'B-folds': '#f29b74', 'B': '#f7c4ab'}


def load_agreement(scope):
    table = pd.read_csv(paths.RESULTS / 'routes' / scope / 'agreement_all_routes.csv')
    for column in ['task', 'condition']:
        table[column] = table[column].fillna('')
    return table


def pick(table, task, condition, feature, route):
    row = table[(table.task == task) & (table.condition == condition) & (table.feature == feature) & (table.route == route)]
    return row.iloc[0] if len(row) else None


def fmt(value, digits=2):
    return '–' if value is None or (isinstance(value, float) and not np.isfinite(value)) else f'{value:.{digits}f}'


def figure_agreement(table, scope, routes):
    c, plt = style()
    palette = colors(c)
    fig, axes = plt.subplots(2, 4, figsize=(13, 5.4), sharey=True, sharex=True)
    for axis, (task, condition, feature, label, unit) in zip(axes.flat, FEATURES):
        for position, route in enumerate(routes):
            row = pick(table, task, condition, feature, route)
            if row is None or not np.isfinite(row.icc):
                axis.text(position, -1.13, '×', ha='center', va='center', color=c.MUTED, fontsize=10)
                continue
            if np.isfinite(row.get('icc_ci_low', np.nan)):
                axis.plot([position, position], [max(row.icc_ci_low, -1), min(row.icc_ci_high, 1)], color=palette[route], linewidth=1.4, alpha=.9)
            axis.scatter(position, row.icc, s=46 if route == 'R0' else 34, color=palette[route], zorder=3, edgecolor='white', linewidth=.6)
            axis.text(position, -1.13, f'{int(row.n)}', ha='center', va='center', fontsize=8.5, color=c.INK2)
        axis.axhline(0, color=c.BASELINE, linewidth=.8)
        axis.axhline(.75, color=c.GRID, linewidth=.8, linestyle=(0, (4, 3)))
        axis.set_title(label)
        axis.set_xticks(range(len(routes)))
        axis.set_xticklabels(routes, rotation=55, ha='right', fontsize=9)
        axis.set(ylim=(-1.25, 1.08), xlim=(-.6, len(routes) - .4))
        axis.set_yticks([-1, -.5, 0, .5, 1])
    for axis in axes[:, 0]:
        axis.set_ylabel('ICC(A,1) with recorded IMU')
    fig.suptitle('Agreement of each route with the recorded IMU (dot = ICC, bar = 95 % CI; bottom row = paired participants, × = none)', fontsize=12, fontweight='bold', y=1.0)
    fig.tight_layout(pad=.5)
    c.save(fig, paths.figure(scope, 'feature_agreement'))
    plt.close(fig)


def figure_error(table, scope, routes):
    c, plt = style()
    palette = colors(c)
    fig, axis = plt.subplots(figsize=(10.5, 3.9))
    others = [r for r in routes if r != 'R0']
    width = .8 / max(len(others), 1)
    for i, route in enumerate(others):
        for j, (task, condition, feature, label, unit) in enumerate(FEATURES):
            row = pick(table, task, condition, feature, route)
            if row is None or not np.isfinite(row.get('mae_on_shared', np.nan)) or not row.r0_mae_on_shared > 0:
                continue
            ratio = row.mae_on_shared / row.r0_mae_on_shared
            axis.bar(j - .4 + (i + .5) * width, ratio, width * .9, color=palette[route], label=route if j == 0 else None)
    axis.axhline(1, color=c.INK, linewidth=1)
    axis.text(len(FEATURES) - .45, 1.0, ' R0', va='center', fontsize=10)
    axis.set_yscale('log')
    axis.set_xticks(range(len(FEATURES)))
    axis.set_xticklabels([f[3] for f in FEATURES], rotation=25, ha='right')
    axis.set_ylabel('Mean absolute error ÷ error of R0')
    handles, labels = axis.get_legend_handles_labels()
    seen = dict(zip(labels, handles))
    axis.legend(seen.values(), seen.keys(), ncol=len(seen), loc='upper center', bbox_to_anchor=(.5, 1.16), columnspacing=1.0, handlelength=1.0)
    fig.tight_layout(pad=.5)
    c.save(fig, paths.figure(scope, 'error_vs_r0'))
    plt.close(fig)


def grouped_bars(table, value, scope, routes, ylabel, name, title, reference=None):
    c, plt = style()
    palette = colors(c)
    tasks = [t for t in TASK_NAME if ((table.task == t[0]) & (table.condition == t[1])).any()]
    present = [r for r in routes if r in set(table.route)]
    fig, axis = plt.subplots(figsize=(10.5, 3.7))
    width = .8 / max(len(present), 1)
    for i, route in enumerate(present):
        heights = []
        for task, condition in tasks:
            row = table[(table.route == route) & (table.task == task) & (table.condition == condition)]
            heights.append(float(row[value].iloc[0]) if len(row) else np.nan)
        axis.bar(np.arange(len(tasks)) - .4 + (i + .5) * width, heights, width * .9, color=palette[route], label=route)
    axis.axhline(0, color=c.BASELINE, linewidth=.8)
    if reference is not None:
        axis.axhline(reference, color=c.GRID, linewidth=.8, linestyle=(0, (4, 3)))
    axis.set_xticks(range(len(tasks)))
    axis.set_xticklabels([TASK_NAME[t] for t in tasks])
    axis.set_ylabel(ylabel)
    axis.set_title(title)
    axis.legend(ncol=len(present), loc='upper center', bbox_to_anchor=(.5, -.12), columnspacing=1.0, handlelength=1.0)
    fig.tight_layout(pad=.5)
    c.save(fig, paths.figure(scope, name))
    plt.close(fig)


def figure_classification(routes):
    path = paths.RESULTS / 'routes/eval/classification_all_routes.csv'
    if not path.is_file():
        return None
    c, plt = style()
    palette = colors(c)
    table = pd.read_csv(path)
    present = [r for r in routes if r in set(table.route)]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.9), sharey=True)
    for axis, (arm, label) in zip(axes, [('B_real_to_virtual', 'Trained on recorded, tested on virtual'), ('C_virtual_to_virtual', 'Trained and tested on virtual')]):
        for position, route in enumerate(present):
            row = table[(table.route == route) & (table.arm == arm)].iloc[0]
            axis.plot([position - .12] * 2, [row.auc_ci_low, row.auc_ci_high], color=palette[route], linewidth=1.4)
            axis.scatter(position - .12, row.auc, s=40, color=palette[route], zorder=3, edgecolor='white', linewidth=.6)
            if np.isfinite(row.lpo_auc):
                axis.plot([position + .12] * 2, [row.lpo_ci_low, row.lpo_ci_high], color=palette[route], linewidth=1.4, alpha=.55)
                axis.scatter(position + .12, row.lpo_auc, s=40, color='white', zorder=3, edgecolor=palette[route], linewidth=1.4)
        reference = table[(table.route == 'R0') & (table.arm == 'A_real_to_real')]
        if len(reference):
            axis.axhline(float(reference.auc.iloc[0]), color=c.INK2, linewidth=.9, linestyle=(0, (1, 2)))
            axis.text(len(present) - .45, float(reference.auc.iloc[0]) + .012, 'recorded → recorded', ha='right', fontsize=9, color=c.INK2)
        axis.axhline(.5, color=c.BASELINE, linewidth=.8)
        axis.set_title(label)
        axis.set_xticks(range(len(present)))
        axis.set_xticklabels(present, rotation=45, ha='right')
        axis.set(ylim=(0, 1), xlim=(-.6, len(present) - .4))
    axes[0].set_ylabel('AUC, prior-year fall (filled: 5-fold, open: leave-pair-out)')
    fig.tight_layout(pad=.5)
    c.save(fig, paths.figure('eval', 'classification'))
    plt.close(fig)
    return table


def markdown_table(frame, digits=2):
    lines = ['| ' + ' | '.join(frame.columns) + ' |', '|' + '|'.join('---' if frame[col].dtype == object else '---:' for col in frame.columns) + '|']
    for row in frame.itertuples(index=False):
        lines.append('| ' + ' | '.join(fmt(v, digits) if isinstance(v, float) else str(v) for v in row) + ' |')
    return '\n'.join(lines)


def build(scope):
    agreement = load_agreement(scope)
    routes = [r for r in ROUTES if r in set(agreement.route)]
    figure_agreement(agreement, scope, routes)
    figure_error(agreement, scope, routes)
    base = paths.RESULTS / 'routes' / scope
    atlas = pd.read_csv(base / 'all_features_by_task.csv') if (base / 'all_features_by_task.csv').is_file() else None
    share = pd.read_csv(base / 'person_share_by_task.csv') if (base / 'person_share_by_task.csv').is_file() else None
    if atlas is not None:
        grouped_bars(atlas[atlas.feature_set == 'all of the route'], 'median', scope, routes, 'Median ICC over all features', 'all_features',
                     'All extractor features: median agreement with the recorded IMU', reference=.75)
    if share is not None and len(share):
        grouped_bars(share, 'median', scope, routes, 'Share of variance between participants', 'person_share',
                     'How much of a virtual value is the person (1) rather than the random seed (0)')
    classification = figure_classification(routes) if scope == 'eval' else None

    who = 'development participants (5; settings were fixed on them, numbers are indicative only)' if scope == 'dev' else 'evaluation participants (34)'
    text = [f'# Route comparison, {who}', '',
            'All numbers come from the same recorded intervals, the frozen extractor (`frozen_project_v3`) and the pooling rules of the',
            'main report. A route value is the mean over 5 seeds. Errors are virtual minus recorded.', '', '## Routes', '',
            markdown_table(pd.DataFrame(dict(Route=routes, What=[ROUTE_NOTE[r] for r in routes]))), '',
            '## 1. Feature agreement with the recorded IMU', '',
            f"![Agreement](../figures/{paths.figure(scope, 'feature_agreement').name}.png)", '']
    for task, condition, feature, label, unit in FEATURES:
        rows = []
        for route in routes:
            row = pick(agreement, task, condition, feature, route)
            if row is None:
                rows.append(dict(Route=route, n='0', Bias='–', MAE='–', ICC='–', CI='–', Seeds='–', Shared='–'))
                continue
            ci = f'{fmt(row.icc_ci_low)} to {fmt(row.icc_ci_high)}' if np.isfinite(row.get('icc_ci_low', np.nan)) else '–'
            seeds = f'{fmt(row.icc_seed_min)} to {fmt(row.icc_seed_max)}' if np.isfinite(row.get('icc_seed_min', np.nan)) else '–'
            shared = '–' if route == 'R0' or not np.isfinite(row.get('icc_minus_r0', np.nan)) else f'{fmt(row.icc_minus_r0)} ({fmt(row.icc_minus_r0_ci_low)} to {fmt(row.icc_minus_r0_ci_high)}), n {int(row.n_shared_with_r0)}'
            rows.append(dict(Route=route, n=str(int(row.n)), Bias=fmt(row.bias, 3), MAE=fmt(row.mae, 3), ICC=fmt(row.icc), CI=ci, Seeds=seeds, Shared=shared))
        frame = pd.DataFrame(rows).rename(columns=dict(n='Paired n', CI='95 % CI', Seeds='ICC range over seeds', Shared='ICC minus R0 (95 % CI), shared participants'))
        text += [f'**{label} ({unit})**', '', markdown_table(frame), '']
    counts = []
    for route in routes:
        path = base / route / 'summary.json'
        if path.is_file():
            summary = paths.read_json(path)
            counts.append(dict(Route=route, Clips=f'{summary["rise_count_pairs"]}', Match=fmt(100 * summary['rise_count_match_share'], 0) + ' %' if summary['rise_count_pairs'] else '–'))
    if counts:
        text += ['**Chair rise: clips (per seed) in which the number of detected rises equals the recorded number**', '', markdown_table(pd.DataFrame(counts)), '']
    text += [f"![Error relative to R0](../figures/{paths.figure(scope, 'error_vs_r0').name}.png)", '']
    if atlas is not None:
        wide = atlas[atlas.feature_set == 'all of the route'].pivot_table(index=['task', 'condition'], columns='route', values='median')
        wide = wide.reindex(columns=[r for r in routes if r in wide.columns]).reset_index()
        wide.insert(0, 'Task', [TASK_NAME.get((t, c), t) for t, c in zip(wide.task, wide.condition)])
        text += ['## 2. All extractor features', '', 'Median ICC(A,1) over every feature the extractor reports for the task.', '',
                 markdown_table(wide.drop(columns=['task', 'condition'])), '', f"![All features](../figures/{paths.figure(scope, 'all_features').name}.png)", '']
    if share is not None and len(share):
        wide = share.pivot_table(index=['task', 'condition'], columns='route', values='median')
        wide = wide.reindex(columns=[r for r in routes if r in wide.columns]).reset_index()
        wide.insert(0, 'Task', [TASK_NAME.get((t, c), t) for t, c in zip(wide.task, wide.condition)])
        text += ['## 3. Person versus random seed', '',
                 'Share of the variance of a virtual feature that lies between participants rather than between seeds (median over features).',
                 'Near 0 means the value mostly reflects the seed.', '', markdown_table(wide.drop(columns=['task', 'condition'])), '',
                 f"![Person share](../figures/{paths.figure(scope, 'person_share').name}.png)", '']
    if classification is not None:
        show = classification[['route', 'arm', 'auc', 'auc_ci_low', 'auc_ci_high', 'lpo_auc', 'lpo_ci_low', 'lpo_ci_high', 'same_decision_A_B']]
        text += ['## 4. Fall-history classification', '',
                 'Frozen classifier, R0\'s 32 participants and folds. Label: at least one fall in the year before recording.', '',
                 markdown_table(show.rename(columns=dict(route='Route', arm='Arm', auc='AUC 5-fold', lpo_auc='AUC leave-pair-out'))), '',
                 f"![Classification](../figures/{paths.figure('eval', 'classification').name}.png)", '']
    target = paths.RESULTS / f'REPORT_{scope}.md'
    target.write_text('\n'.join(text) + '\n')
    print('wrote', target)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--scope', choices=['dev', 'eval'], required=True)
    build(parser.parse_args().scope)


if __name__ == '__main__':
    main()
