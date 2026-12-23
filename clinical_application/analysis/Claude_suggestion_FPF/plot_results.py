"""Figures of the Frozen-Probe Fusion run: held-out performance by test and by use.

Written and checked on a shuffled-label dry run before the real results were read. A dry run
is stamped on every figure.

One thing was changed after the results were seen, at the author's request (22 December 2026):
a result is marked when its shuffled-label p-value is below 0.06. The protocol had fixed 0.05;
`--alpha 0.05` draws that version.
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
import numpy as np
import pandas as pd

from classification_predictio_task.algorithms.Claude_suggestion_FPF.evaluate import KEYS, TASKS, sha256
from classification_predictio_task.algorithms.Claude_suggestion_FPF.paths import FIGURES, RESULTS


TASK_NAMES = {'walking': '6-min walk', 'turn_360': '360° turn', 'sit_to_stand': '5× sit-to-stand', 'tug': 'TUG', 'sway_eyes_open': 'Sway, eyes open', 'sway_eyes_closed': 'Sway, eyes closed'}
USES = {'imu': 'IMU only', 'video': 'Video only', 'combined': 'IMU + video'}
TITLES = {'prior2': 'Recurrent falls in the previous year', 'recurrent': 'Recurrent falls across two years'}
SHORT = {'prior2': '≥2 falls in the previous year', 'recurrent': '≥2 falls across two years'}
MODELS = {'embedding': 'Encoder probe', 'features': 'Features only', 'embedding+features': 'FPF (encoder + features)'}
HEADLINE = 'embedding+features'
NAVY, BLUE, MUTED, RULE, PALE, PALER = '#13294b', '#1f5fa8', '#5b6b7f', '#b8c2cc', '#e9eef6', '#f2f5f9'
MARK_BLUE, MARK_ORANGE, MARK_GREY, GRID, BAND = '#257de0', '#f47230', '#8a8f98', '#deded9', '#e4e4e0'
ALPHA = .06   # marked results: p below this; the protocol value is .05 (see the note above)


def save(fig, output, name):
    fig.savefig(output / f'{name}.png', dpi=220, bbox_inches='tight', pad_inches=.06)
    fig.savefig(output / f'{name}.pdf', bbox_inches='tight', pad_inches=.06)
    plt.close(fig)


def stamp(fig, dry):
    if dry is not None:
        fig.text(.5, .5, 'SHUFFLED LABELS (dry run)', ha='center', va='center', fontsize=44, color='#c00000', alpha=.25, rotation=18)


def cohort_text(rows):
    """'6 of 40 participants' when every test has the same people, else the range."""
    n, cases = rows.n.astype(int), rows.cases.astype(int)
    people = f'{n.min()}' if n.min() == n.max() else f'{n.min()}–{n.max()}'
    fallers = f'{cases.min()}' if cases.min() == cases.max() else f'{cases.min()}–{cases.max()}'
    return fallers, people


def table_figure(summary, label, output, dry):
    """AUC, precision and recall of FPF by test (rows) and use (column groups)."""
    rows = summary.loc[(summary.label == label) & (summary.analysis == 'paired') & (summary.arm == HEADLINE)].set_index(['modality', 'task'])
    if rows.empty:
        return False
    fallers, people = cohort_text(rows)
    fig = plt.figure(figsize=(12.6, 5.75))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis('off')
    ax.text(.012, .955, TITLES[label], fontsize=25, fontweight='bold', color=NAVY, va='center')
    ax.text(.988, .955, 'Held-out performance', fontsize=20, fontweight='bold', color=BLUE, va='center', ha='right')
    ax.text(.012, .893, f'{fallers} of {people} participants reported ≥2 falls. Frozen encoder + movement features picked in each training set.', fontsize=15.5, color=MUTED, va='center')
    ax.plot([.012, .988], [.85, .85], color=NAVY, lw=1.6)
    left, gap = .235, .014
    width = (.988 - left - 2 * gap) / 3
    cell, top, height = width / 3, .705, .078
    colours = plt.get_cmap('Blues')
    ax.text(left - .02, .735, 'n (cases)', fontsize=13.5, color=MUTED, va='center', ha='right')
    for index, task in enumerate(TASKS + ['mean']):
        y = top - index * height - (.012 if task == 'mean' else 0)
        ax.text(.012, y - height / 2, TASK_NAMES.get(task, 'Mean'), fontsize=17, color=NAVY, va='center', fontweight='bold' if task == 'mean' else 'normal')
        if task != 'mean' and ('imu', task) in rows.index:
            first = rows.loc[('imu', task)]
            ax.text(left - .02, y - height / 2, f'{int(first.n)} ({int(first.cases)})', fontsize=14.5, color=MUTED, va='center', ha='right')
        for group, use in enumerate(USES):
            x0 = left + group * (width + gap)
            mine = rows.loc[use] if use in rows.index.get_level_values(0) else pd.DataFrame()
            for column, metric in enumerate(['auc', 'precision', 'recall']):
                if task == 'mean':
                    value = mine[metric].mean() if len(mine) else np.nan
                    star = ''
                else:
                    value = mine[metric].get(task, np.nan) if len(mine) else np.nan
                    star = '*' if metric == 'auc' and len(mine) and task in mine.index and mine.permutation_p.get(task, 1.) < ALPHA else ''
                shade = float(np.clip((value - .5) / .5, 0, 1)) if metric == 'auc' and np.isfinite(value) else None
                face = colours(.12 + .72 * shade) if shade is not None else (PALE if task == 'mean' else PALER)
                ax.add_patch(Rectangle((x0 + column * cell + .0012, y - height + .004), cell - .0024, height - .008, facecolor=face, edgecolor='none'))
                text = '–' if not np.isfinite(value) else (f'{value:.3f}' if metric == 'auc' else f'{100 * value:.1f}%')
                dark = shade is not None and shade > .52
                ax.text(x0 + (column + .5) * cell, y - height / 2, text, fontsize=16.5, ha='center', va='center', color='white' if dark else NAVY, fontweight='bold' if metric == 'auc' or task == 'mean' else 'normal')
                if star:
                    ax.text(x0 + (column + .5) * cell + .031, y - height / 2 + .012, '*', fontsize=17, ha='center', va='center', color='white' if dark else NAVY, fontweight='bold')
    for group, use in enumerate(USES):
        x0 = left + group * (width + gap)
        ax.text(x0 + width / 2, .812, USES[use], fontsize=18.5, fontweight='bold', color=NAVY, ha='center', va='center')
        ax.plot([x0, x0 + width], [.776, .776], color=RULE, lw=1.3)
        for column, name in enumerate(['AUC', 'Precision', 'Recall']):
            ax.text(x0 + (column + .5) * cell, .741, name, fontsize=15, fontweight='bold', color=BLUE if name == 'AUC' else MUTED, ha='center', va='center')
    ax.plot([.012, .988], [top - 6 * height - .006] * 2, color=RULE, lw=1.3)
    ax.text(.012, .083, 'Leave-pair-out AUC. Precision and recall: leave-one-out, with the flag rule fixed before the run.', fontsize=13.5, color=MUTED, va='center')
    ax.text(.012, .036, f'* above the shuffled labels (p < {ALPHA:g}, 500 shuffles, not corrected for the number of results). Darker blue: higher AUC. Mean: six tests, equal weight.', fontsize=13.5, color=MUTED, va='center')
    stamp(fig, dry)
    save(fig, output, f'{label}_performance')
    return True


def limit(shuffled):
    """The AUC a result must exceed to have p < ALPHA, where p = (1 + shuffles at or above it) / (shuffles + 1)."""
    allowed = int(np.ceil(ALPHA * (len(shuffled) + 1) - 1)) - 1      # most shuffles that may reach the result
    return float(np.sort(np.asarray(shuffled))[::-1][allowed]) if 0 <= allowed < len(shuffled) else float('nan')


def chance_range(null, label, analysis, task, use, arm):
    """Lowest shuffled-label AUC and the p = ALPHA limit: a result to the right of this range is marked."""
    mine = null.loc[(null.label == label) & (null.analysis == analysis) & (null.task == task) & (null.modality == use) & (null.arm == arm), 'auc']
    return (float(mine.min()), limit(mine)) if len(mine) else (np.nan, np.nan)


def panels(label, rows, note, dry, title=True):
    fig, axes = plt.subplots(1, 3, figsize=(13.4, 4.3), sharey=True, layout='constrained')
    for ax, use in zip(axes, USES):
        ax.axvline(.5, color='#aaa9a3', lw=1, linestyle='--', zorder=1)
        ax.set(xlim=(0, 1.01), ylim=(-.6, len(TASKS) - .3), xticks=[0, .25, .5, .75, 1])
        ax.set_title(USES[use], fontsize=15, pad=7)
        ax.set_xlabel('Held-out AUC', fontsize=13)
        ax.grid(axis='x', color=GRID, lw=.7)
        ax.set_axisbelow(True)
        ax.spines[['top', 'right', 'left']].set_visible(False)
        ax.tick_params(axis='y', length=0, labelsize=13)
        ax.tick_params(axis='x', labelsize=12)
    axes[0].set_yticks(range(len(TASKS)))
    axes[0].set_yticklabels([TASK_NAMES[task] for task in TASKS[::-1]])
    fallers, people = cohort_text(rows)
    heading = f'{SHORT[label]} ({fallers} of {people})'
    if title:
        fig.suptitle(heading, fontsize=16)
    fig.supxlabel(note, fontsize=11.5)
    stamp(fig, dry)
    return fig, axes, heading


def auc_figure(summary, null, label, output, dry):
    """FPF: held-out AUC of every test and use against what shuffled labels give."""
    rows = summary.loc[(summary.label == label) & (summary.analysis == 'paired') & (summary.arm == HEADLINE)]
    if rows.empty:
        return False
    fig, axes, _ = panels(label, rows, f'Diamond: held-out AUC of FPF (filled: p < {ALPHA:g}). Line: range when one faller is removed. Grey: shuffled labels, up to the p = {ALPHA:g} limit.', dry)
    for ax, use in zip(axes, USES):
        for index, task in enumerate(TASKS):
            y = len(TASKS) - 1 - index
            row = rows.loc[(rows.modality == use) & (rows.task == task)]
            if row.empty:
                continue
            row = row.iloc[0]
            low, high = chance_range(null, label, 'paired', task, use, HEADLINE)
            if np.isfinite(low):
                ax.add_patch(Rectangle((low, y - .3), high - low, .6, facecolor=BAND, edgecolor='none', zorder=0))
            ax.plot([row.auc_without_one_case_min, row.auc_without_one_case_max], [y, y], color=MARK_BLUE, lw=2, zorder=2)
            found = row.get('permutation_p', 1.) < ALPHA
            ax.scatter(row.auc, y, s=95, marker='D', facecolor=MARK_BLUE if found else 'white', edgecolor=MARK_BLUE, linewidth=1.6, zorder=4)
            ax.text(row.auc, y + .37, f'{row.auc:.2f}', fontsize=11.5, color=NAVY, ha='center', va='center', fontweight='bold' if found else 'normal')
    save(fig, output, f'{label}_auc_by_test')
    return True


def model_figure(summary, label, output, dry):
    """The three models side by side: encoder probe, features only, FPF."""
    rows = summary.loc[(summary.label == label) & (summary.analysis == 'paired')]
    if rows.empty:
        return False
    fig, axes, heading = panels(label, rows, f'Filled: above the shuffled labels (p < {ALPHA:g}). Line: range when one faller is removed.', dry, title=False)
    styles = {'embedding': ('o', MARK_BLUE, .24), 'features': ('^', MARK_GREY, 0.), 'embedding+features': ('s', MARK_ORANGE, -.24)}
    for ax, use in zip(axes, USES):
        for index, task in enumerate(TASKS):
            for arm, (marker, colour, shift) in styles.items():
                y = len(TASKS) - 1 - index + shift
                row = rows.loc[(rows.modality == use) & (rows.task == task) & (rows.arm == arm)]
                if row.empty:
                    continue
                row = row.iloc[0]
                ax.plot([row.auc_without_one_case_min, row.auc_without_one_case_max], [y, y], color=colour, lw=1.3, alpha=.75, zorder=2)
                found = row.get('permutation_p', 1.) < ALPHA
                ax.scatter(row.auc, y, s=62, marker=marker, facecolor=colour if found else 'white', edgecolor=colour, linewidth=1.5, zorder=4)
    handles = [Line2D([], [], marker=marker, color=colour, markerfacecolor=colour, markersize=8, lw=0, label=MODELS[arm]) for arm, (marker, colour, _) in styles.items()]
    fig.legend(handles=handles, loc='outside upper center', ncols=3, frameon=False, fontsize=12.5, handletextpad=.3, columnspacing=1.6, title=heading, title_fontsize=16)
    save(fig, output, f'{label}_models_by_test')
    return True


def best_figure(summary, null, label, output, dry):
    """The best of the main results against the best that shuffled labels reach."""
    column = next((name for name in summary if name.startswith('permutation_p_best_of_')), None)
    main = summary.loc[(summary.label == label) & (summary.analysis == 'paired') & summary.arm.isin(['embedding', HEADLINE])]
    family = null.loc[(null.label == label) & (null.analysis == 'paired') & null.arm.isin(['embedding', HEADLINE])]
    if column is None or main.empty or family.empty:
        return False
    maxima = family.groupby('permutation').auc.max()
    fig, ax = plt.subplots(figsize=(6.4, 3.3), layout='constrained')
    ax.hist(maxima, bins=np.arange(.5, 1.0001, .025), color=BAND, edgecolor='white', linewidth=.8)
    ax.axvline(limit(maxima), color=MARK_GREY, lw=1.3, linestyle='--')
    ax.axvline(main.auc.max(), color=MARK_BLUE, lw=2.4)
    ax.set(xlim=(.5, 1.0), xlabel=f'Best AUC among the {len(main)} main results', ylabel='Shuffles')
    ax.spines[['top', 'right']].set_visible(False)
    ax.set_title(f'{SHORT[label]}: best result against chance', fontsize=13.5)
    ax.legend(handles=[Patch(facecolor=BAND, label='Shuffled labels'), Line2D([], [], color=MARK_GREY, lw=1.3, linestyle='--', label=f'p = {ALPHA:g} limit'), Line2D([], [], color=MARK_BLUE, lw=2.4, label=f'Real labels (p = {main[column].min():.3f})')], frameon=False, fontsize=11, loc='upper left')
    stamp(fig, dry)
    save(fig, output, f'{label}_best_result')
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=RESULTS / 'main_run')
    parser.add_argument('--output', type=Path, default=FIGURES)
    parser.add_argument('--alpha', type=float, default=ALPHA, help='A result is marked when its p-value is below this.')
    args = parser.parse_args()
    globals()['ALPHA'] = args.alpha
    completion = json.loads((args.results / 'completion.json').read_text())
    assert completion['status'] == 'complete'
    assert all(sha256(args.results / name) == digest for name, digest in completion['reports'].items()), 'The result files are not the ones the run wrote.'
    summary = pd.read_csv(args.results / 'summary.csv')
    null = pd.read_csv(args.results / 'permutation.csv')
    assert not summary.duplicated(KEYS).any()
    font = font_manager.findfont(font_manager.FontProperties(family='Times New Roman'), fallback_to_default=False)
    assert font_manager.FontProperties(fname=font).get_name() == 'Times New Roman'
    plt.rcParams.update({'font.family': 'Times New Roman', 'figure.facecolor': 'white', 'axes.facecolor': 'white', 'pdf.fonttype': 42})
    args.output.mkdir(parents=True, exist_ok=True)
    dry, made = completion.get('dry_run_shuffled_labels'), []
    for label in summary.label.unique():
        for name, done in [('performance', table_figure(summary, label, args.output, dry)), ('auc_by_test', auc_figure(summary, null, label, args.output, dry)), ('models_by_test', model_figure(summary, label, args.output, dry)), ('best_result', best_figure(summary, null, label, args.output, dry))]:
            if done:
                made.append(f'{label}_{name}')
    print(json.dumps(dict(figures=made, output=str(args.output), font=font, alpha=ALPHA, dry_run_shuffled_labels=dry)))


if __name__ == '__main__':
    main()
