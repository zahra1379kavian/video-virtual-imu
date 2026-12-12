"""Plot the changes in gait speed and standing agreement from the Step 3 table."""

from matplotlib import font_manager
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from compare import METHODS, OUTPUT, SWAY, SWAY_LABELS


def main(output=OUTPUT.parent):
    scores = pd.read_csv(output / 'agreement.csv').query("cohort == 'all'").set_index(['condition', 'feature'])
    keys = [('6min', 'gait_speed')] + [(c, f) for c in ['eyes_open', 'eyes_closed'] for f in SWAY.values()]
    data = scores.loc[keys]
    labels = ['Gait speed'] + list(SWAY_LABELS.values()) * 2
    labels = [f'{label} ({n})' for label, n in zip(labels, data.n)]
    y = np.array([0, 2, 3, 4, 5, 7, 8, 9, 10])
    font_manager.findfont('Times New Roman', fallback_to_default=False)
    plt.rcParams.update({'font.family': 'Times New Roman', 'font.size': 13, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.axisbelow': True})
    fig, (errors, icc) = plt.subplots(1, 2, figsize=(9.6, 5.6), sharey=True)
    for ax in [errors, icc]:
        ax.set_ylim(10.55, -.6)
        ax.spines['left'].set_visible(False)
        ax.grid(axis='x', color='#e2e3e3', linewidth=.7)
        ax.tick_params(axis='y', length=0)
    errors.axvline(100, color='#999999', lw=.9, ls='--')
    colors = ['#585e64', '#b56a16', '#006c85']
    for (method, label), marker, color, offset in zip(METHODS.items(), ['o', 's', 'D'], colors, [-.18, 0, .18]):
        relative = 100 * data[method + '_mae'] / data.current_mae
        errors.scatter(relative, y + offset, s=31, marker=marker, color=color, label=label, zorder=3)
        icc.scatter(data[method + '_icc'], y + offset, s=31, marker=marker, color=color, zorder=3)
    errors.set_yticks(y, labels)
    errors.set(xlabel='MAE (% of current method)', xlim=(32, 239), xticks=[50, 100, 150, 200])
    icc.set(xlabel='Absolute agreement, ICC(A,1)', xlim=(0, 1), xticks=np.arange(0, 1.01, .2))
    for pos, label in [(1, 'Standing, eyes open'), (6, 'Standing, eyes closed')]:
        errors.text(-.055, pos, label, transform=errors.get_yaxis_transform(), ha='right', va='center', fontweight='bold')
    handles, names = errors.get_legend_handles_labels()
    fig.legend(handles, names, loc='upper center', ncol=3, frameon=False, handlelength=.9, columnspacing=1.8)
    fig.subplots_adjust(left=.29, bottom=.12, right=.97, top=.90, wspace=.14)
    fig.savefig(output / 'method_comparison.png', dpi=220, bbox_inches='tight', pad_inches=.08)
    plt.close(fig)


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--strict', action='store_true')
    main(OUTPUT if parser.parse_args().strict else OUTPUT.parent)
