"""Figure of the smoke run (no real fall label): random labels and planted signals, for the three uses."""

from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

from classification_predictio_task.algorithms.Claude_suggestion_FPF.paths import FIGURES, RESULTS

plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman', 'Times', 'DejaVu Serif'], 'pdf.fonttype': 42, 'font.size': 12})
MODELS = {'embedding': ('Encoder only', '#257de0', 'o'), 'embedding+features': ('Encoder + features', '#f47230', 's')}
USES = {'imu': 'IMU only', 'video': 'Video only', 'combined': 'IMU + video'}
INK, SOFT, GRID = '#1f1f1f', '#6b6b6b', '#e7e7e7'


def tidy(ax):
    for side in ['top', 'right']:
        ax.spines[side].set_visible(False)
    for side in ['left', 'bottom']:
        ax.spines[side].set_color('#bdbdbd')
    ax.tick_params(colors=SOFT, length=3)
    ax.grid(axis='y', color=GRID, lw=.8)
    ax.set_axisbelow(True)


def main(run=RESULTS / 'smoke'):
    table = pd.read_csv(run / 'smoke_classification.csv')
    table = table.loc[table.C.eq(1.) & table.arm.isin(MODELS)]
    random, planted = table.loc[table.kind.eq('random')], table.loc[table.kind.eq('planted')]
    limit = random.auc.quantile(.95)
    fig, axes = plt.subplots(1, 4, figsize=(14.2, 4.3), sharey=True, gridspec_kw=dict(wspace=.07, width_ratios=[1.05, 1, 1, 1]))

    ax = axes[0]
    tidy(ax)
    ax.axhline(.5, color='#9a9a9a', lw=1, ls=(0, (4, 3)))
    for index, use in enumerate(USES):
        for shift, (arm, (name, colour, marker)) in zip([-.13, .13], MODELS.items()):
            rows = random.loc[random.modality.eq(use) & random.arm.eq(arm)]
            ax.plot([index + shift] * 2, [rows.auc.mean(), rows.in_sample_auc.mean()], color=colour, lw=1.2, alpha=.45)
            ax.plot(index + shift, rows.in_sample_auc.mean(), marker=marker, ms=8, mfc='white', mec=colour, mew=1.8, ls='none')
            ax.plot(index + shift, rows.auc.mean(), marker=marker, ms=8, color=colour, mec='white', mew=1, ls='none')
    ax.set_xticks(range(3), [name.replace(' ', '\n', 1) if name != 'IMU + video' else 'IMU +\nvideo' for name in USES.values()])
    ax.set_xlim(-.5, 2.5)
    ax.set_ylim(.4, 1.03)
    ax.set_ylabel('AUC', color=INK)
    ax.set_title('Random labels: no false signal', fontsize=13, fontweight='bold', color=INK, loc='left')
    ax.text(-.44, 1.0, 'open: people the model was fitted to', ha='left', va='center', fontsize=10.5, color=SOFT)
    ax.text(-.44, .445, 'filled: held-out people', ha='left', va='center', fontsize=10.5, color=SOFT)

    strength = planted.groupby('noise').planted_auc.mean()
    for ax, (use, title) in zip(axes[1:], USES.items()):
        tidy(ax)
        ax.plot([.72, 1.02], [.72, 1.02], color='#9a9a9a', lw=1, ls=(0, (1, 2)))
        ax.axhline(limit, color='#9a9a9a', lw=1, ls=(0, (4, 3)))
        for arm, (name, colour, marker) in MODELS.items():
            rows = planted.loc[planted.modality.eq(use) & planted.arm.eq(arm)]
            by_task = rows.groupby(['noise', 'task']).auc.mean().reset_index()
            ax.plot(by_task.noise.map(strength), by_task.auc, marker=marker, ms=4, color=colour, alpha=.28, ls='none', mew=0)
            mean = by_task.groupby('noise').auc.mean()
            ax.plot(strength.loc[mean.index], mean, marker=marker, ms=8, color=colour, lw=2, mec='white', mew=1)
        ax.set_xlim(.72, 1.03)
        ax.set_xticks(strength.round(2).tolist())
        ax.set_title(f'Planted signal: {title}', fontsize=13, fontweight='bold', color=INK, loc='left')
        ax.tick_params(axis='y', length=0)
    axes[1].text(1.025, limit - .012, '95 % of random labels', fontsize=10.5, color=SOFT, va='top', ha='right')
    axes[1].text(.80, .838, 'fully recovered', fontsize=10.5, color=SOFT, rotation=29, ha='center', va='center', rotation_mode='anchor')
    fig.text(.615, -.025, 'Planted strength: AUC of the planted movement measure itself', ha='center', va='center', fontsize=12, color=INK)
    handles = [plt.Line2D([], [], marker=marker, ms=8, color=colour, lw=2, mec='white', mew=1, label=name) for name, colour, marker in MODELS.values()]
    handles.append(plt.Line2D([], [], marker='o', ms=4, color='#8a8a8a', alpha=.5, ls='none', mew=0, label='one movement test'))
    axes[3].legend(handles=handles, loc='lower right', frameon=False, fontsize=11, labelcolor=INK, handlelength=1.6, borderaxespad=.2)
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / 'smoke.png', dpi=200, bbox_inches='tight', pad_inches=.05)
    fig.savefig(FIGURES / 'smoke.pdf', bbox_inches='tight', pad_inches=.05)


if __name__ == '__main__':
    main()
