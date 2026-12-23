"""PNG versions of the FPF figures with the virtual source clearly identified."""

import argparse
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd

from classification_predictio_task.algorithms.Claude_suggestion_FPF.virtual_IMU.inputs import check_source
from classification_predictio_task.algorithms.Claude_suggestion_FPF.virtual_IMU.paths import MAIN, METHOD, OUTPUT, SOURCE
from .. import plot_results as results
from ..plot_pipeline import BLUE, GREEN, ORANGE, GREY, PALE_BLUE, PALE_GREEN, arrow, band, box
from ..plot_smoke import MODELS, tidy


FIGURES = OUTPUT / 'figures'
USES = {'imu': 'Virtual IMU only', 'video': 'Video only', 'combined': 'Virtual IMU + video'}
SIMULATION = SOURCE == 'gvhmr_wimusim'


def save_png(fig, output, name):
    fig.savefig(output / f'{name}.png', dpi=220, bbox_inches='tight', pad_inches=.06)
    plt.close(fig)


def lane(ax, y, colour, pale, first, encoder, features, result):
    xs = [.4, 3.6, 6.8]
    upper = y + .98
    box(ax, xs[0], upper, 2.75, .82, *first, colour)
    box(ax, xs[1], upper, 2.75, .82, *encoder, colour)
    box(ax, xs[2], upper, 2.75, .82, 'Ridge model', 'all 512 values', colour)
    box(ax, xs[0], y, 2.75, .82, *features, pale)
    box(ax, xs[1], y, 2.75, .82, 'Up to 20 features', 'ranked in each training set', pale)
    box(ax, xs[2], y, 2.75, .82, 'Ridge model', 'selected features', pale)
    middle = y + .9
    box(ax, 10.05, middle - .62, 2.75, 1.24, result, '1  Encoder alone\n2  Encoder + features (mean)', colour)
    for row, offset in [(upper, .3), (y, -.3)]:
        for left, right in zip(xs[:2], xs[1:]):
            arrow(ax, [(left + 2.75, row + .41), (right, row + .41)], colour[1])
        arrow(ax, [(9.55, row + .41), (9.85, row + .41), (9.85, middle + offset), (10.05, middle + offset)], colour[1])
    return middle


def pipeline():
    fig, ax = plt.subplots(figsize=(15.6, 7.9))
    ax.set(xlim=(0, 16), ylim=(.5, 8.65))
    ax.axis('off')
    band(ax, 2.75, 5.8, '01  ONE MOVEMENT TEST AT A TIME')
    ax.text(.5, 7.85, 'Walk  ·  360° turn  ·  Five sit-to-stands  ·  Timed Up and Go  ·  Sway with eyes open  ·  Sway with eyes closed', fontsize=12.5, color='#33415a', va='center')
    signal = METHOD if SIMULATION else 'Virtual IMU'
    upper = lane(ax, 5.68, BLUE, PALE_BLUE, (signal, '15 sites in 3 groups of 5'), ('UniMTS, frozen', '10 s windows → 512 values'), ('Virtual IMU features', 'from the generated signals'), USES['imu'])
    lower = lane(ax, 3.12, GREEN, PALE_GREEN, ('Video of the test', '2D body keypoints'), ('MotionBERT, frozen', '≤ 8.1 s windows → 512 values'), ('Video features', 'original movement measures'), USES['video'])
    middle = (upper + lower) / 2
    box(ax, 13.15, middle - .62, 2.55, 1.24, 'Virtual IMU + video', 'mean of the two\nprobabilities', ORANGE, size=13)
    for y, offset in [(upper, .62), (lower, -.62)]:
        arrow(ax, [(12.8, y), (14.42, y), (14.42, middle + offset)], ORANGE[1])
    band(ax, .62, 1.95, '02  VALIDATION FOR EACH TEST')
    checks = [('Leave-pair-out AUC', '1 case and 1 control held out'), ('Chance level', '500 label shuffles'), ('Smoke test', 'random and planted labels'), ('One test per model', 'no data from other tests')]
    for x, (title, sub) in zip([.4, 4.3, 8.2, 12.1], checks):
        box(ax, x, .78, 3.55, .95, title, sub, GREY)
    save_png(fig, FIGURES, 'pipeline')


def smoke():
    table = pd.read_csv(OUTPUT / 'smoke/smoke_classification.csv')
    table = table[table.C.eq(1.) & table.arm.isin(MODELS)]
    random, planted = table[table.kind.eq('random')], table[table.kind.eq('planted')]
    strength = planted.groupby('noise').planted_auc.mean()
    limit = random.auc.quantile(.95)
    fig, axes = plt.subplots(1, 4, figsize=(15, 4.6), sharey=True, gridspec_kw=dict(wspace=.08))
    for ax in axes:
        tidy(ax)
        ax.set_ylim(.39, 1.035)
        ax.axhline(.5, color='#9a9a9a', lw=1, ls='--')
    axes[0].set_title('Random labels', fontweight='bold', fontsize=15)
    axes[0].set_ylabel('AUC', fontsize=14)
    axes[0].set(xlim=(-.55, 2.55), xticks=[0, 1, 2], xticklabels=['Virtual\nIMU', 'Video', 'Virtual IMU\n+ video'])
    for i, (use, name) in enumerate(USES.items()):
        ax = axes[i + 1]
        ax.axhline(limit, color='#9a9a9a', lw=1, ls=':')
        ax.set_title(name, fontsize=15, fontweight='bold')
        for shift, (arm, (label, colour, marker)) in zip([-.12, .12], MODELS.items()):
            rows = random[random.modality.eq(use) & random.arm.eq(arm)]
            x = i + shift
            axes[0].plot([x, x], [rows.auc.mean(), rows.in_sample_auc.mean()], color=colour, alpha=.5)
            axes[0].plot(x, rows.in_sample_auc.mean(), marker, ms=8, mfc='white', mec=colour, mew=1.7)
            axes[0].plot(x, rows.auc.mean(), marker, ms=8, color=colour, mec='white')
            rows = planted[planted.modality.eq(use) & planted.arm.eq(arm)]
            by_task = rows.groupby(['noise', 'task']).auc.mean().reset_index()
            ax.plot(by_task.noise.map(strength), by_task.auc, marker, color=colour, alpha=.35, ms=5, mew=0)
            ax.plot(strength, by_task.groupby('noise').auc.mean(), color=colour, marker=marker, lw=2, ms=8, mec='white', label=label, zorder=3)
        ax.set_xticks(strength, [f'{v:.2f}' for v in strength])
        ax.set_xlim(strength.min() - .035, 1.03)
    axes[0].text(1, .435, 'Open = training   ·   Filled = held out', ha='center', fontsize=11, color=results.MUTED)
    source = METHOD if SIMULATION else 'virtual IMU'
    fig.text(.61, .95, f'Planted labels from {source} measurements', ha='center', fontsize=16, fontweight='bold')
    fig.text(.61, .016, 'AUC of the planted measure', ha='center', fontsize=13)
    axes[3].legend(frameon=False, loc='lower right', fontsize=11)
    limit_line, = axes[1].plot([], [], color='#9a9a9a', ls=':', label='95th percentile of random AUCs')
    axes[1].legend(handles=[limit_line], frameon=False, loc='lower center', borderaxespad=1.0, fontsize=10.5, labelcolor=results.MUTED, handlelength=1.4)
    axes[2].text(.5, .073, 'Pale marks show individual tests', transform=axes[2].transAxes, ha='center', color=results.MUTED, fontsize=11)
    save_png(fig, FIGURES, 'smoke')


def result_writer(table, alpha):
    def save(fig, output, name):
        if name.endswith('_performance'):
            if SIMULATION:
                title = next(t for t in fig.axes[0].texts if t.get_text() == 'Held-out performance')
                title.set_text(METHOD)
            notes = [t for t in fig.axes[0].texts if t.get_position()[1] < .1]
            notes[0].set_text('AUC uses leave-pair-out validation. Precision and recall use leave-one-out predictions. The mean gives each test equal weight.')
            notes[1].set_text(f'* Unadjusted p < {alpha:g} across 500 label shuffles. Darker blue indicates higher AUC.')
        elif name.endswith('_auc_by_test'):
            fig.supxlabel(f'Filled diamonds mark unadjusted p < {alpha:g}. Grey shows the shuffled range up to that cutoff. Lines show the range after omitting one case.', fontsize=11.5)
        elif name.endswith('_models_by_test'):
            fig.set_size_inches(13.4, 5.65)
            fig.supxlabel(f'Filled marks indicate unadjusted p < {alpha:g}. Lines show the range after omitting one case.', fontsize=11.5)
        elif name.endswith('_best_result'):
            label = name.split('_')[0]
            rows = table[table.label.eq(label) & table.analysis.eq('paired') & table.arm.isin(['embedding', results.HEADLINE])]
            best = rows.loc[rows.auc.idxmax()]
            encoder = 'encoders' if best.modality == 'combined' else 'encoder'
            model = encoder + (' only' if best.arm == 'embedding' else ' + features')
            ax = fig.axes[0]
            fig.set_size_inches(7.6, 3.95)
            fig.suptitle(results.SHORT[label], fontsize=16, fontweight='bold')
            ax.set_title(f'{results.TASK_NAMES[best.task]}  ·  {USES[best.modality]}  ·  {model}', fontsize=14)
            ax.get_legend().texts[-1].set_text(f'Observed AUC {best.auc:.3f}\nAdjusted p = {best.permutation_p_best_of_36:.3f}')
        save_png(fig, output, name)

    return save


def performance(alpha):
    completion = json.loads((MAIN / 'completion.json').read_text())
    protocol = json.loads((MAIN / 'protocol.json').read_text())
    check_source(protocol['virtual_inputs'])
    if completion['status'] != 'complete' or protocol['signature'] != completion['signature']:
        raise ValueError('The results do not match the current evaluation protocol.')
    assert all(results.sha256(MAIN / name) == digest for name, digest in completion['reports'].items())
    table = pd.read_csv(MAIN / 'summary.csv')
    null = pd.read_csv(MAIN / 'permutation.csv')
    # Use the same four plotting functions, with per-run labels and a PNG-only writer.
    original = results.USES, results.save, results.ALPHA, results.SHORT
    try:
        results.USES, results.save, results.ALPHA = USES, result_writer(table, alpha), alpha
        if SIMULATION:
            results.SHORT = {label: f'{METHOD}  ·  {text}' for label, text in results.SHORT.items()}
        for label in table.label.unique():
            results.table_figure(table, label, FIGURES, None)
            results.auc_figure(table, null, label, FIGURES, None)
            results.model_figure(table, label, FIGURES, None)
            results.best_figure(table, null, label, FIGURES, None)
    finally:
        results.USES, results.save, results.ALPHA, results.SHORT = original


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--steps', nargs='+', default=['pipeline', 'performance', 'smoke'], choices=['pipeline', 'performance', 'smoke'])
    parser.add_argument('--alpha', type=float, default=.06)
    args = parser.parse_args()
    FIGURES.mkdir(parents=True, exist_ok=True)
    for weight in ['normal', 'bold']:
        path = font_manager.findfont(font_manager.FontProperties(family='Times New Roman', weight=weight), fallback_to_default=False)
        assert font_manager.FontProperties(fname=path).get_name() == 'Times New Roman'
    plt.rcParams.update({'font.family': 'Times New Roman', 'font.size': 12})
    for step in args.steps:
        if step == 'performance':
            performance(args.alpha)
        else:
            {'pipeline': pipeline, 'smoke': smoke}[step]()


if __name__ == '__main__':
    main()
