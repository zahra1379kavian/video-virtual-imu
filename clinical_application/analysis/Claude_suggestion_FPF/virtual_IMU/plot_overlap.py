"""Show the shared source of the accelerometer inputs alongside the IMU-only results."""

import matplotlib
matplotlib.use('Agg')
from matplotlib import font_manager
import matplotlib.pyplot as plt
import pandas as pd

from ..plot_results import TASK_NAMES, NAVY, MUTED, MARK_BLUE
from .audit_sources import REPORTS


def main():
    root = REPORTS / 'source_audit'
    rows = pd.read_csv(root / 'prior2.csv').query("modality == 'imu'").set_index('task')
    for weight in ['normal', 'bold']:
        font = font_manager.FontProperties(family='Times New Roman', weight=weight)
        path = font_manager.findfont(font, fallback_to_default=False)
        assert font_manager.FontProperties(fname=path).get_name() == 'Times New Roman'
    plt.rcParams.update({'font.family': 'Times New Roman', 'font.size': 15, 'text.color': NAVY})
    fig, ax = plt.subplots(figsize=(12.8, 4.7))
    ax.set(xlim=(0, 1), ylim=(-.95, 8.55))
    ax.axis('off')
    ax.text(0, 8.05, 'Shared acceleration signals and held-out AUC', fontsize=22, weight='bold')
    ax.text(0, 7.36, 'Virtual IMU only   ·   ≥2 falls in the previous year   ·   6 cases per test', color=MUTED, fontsize=15)
    ax.text(0, 6.22, 'Movement test', weight='bold')
    ax.text(.355, 6.22, 'Router chose the body simulation', weight='bold', ha='center')
    for x, title in zip([.606, .772, .935], ['Figure 1\nRouter AUC', 'Figure 2\nSimulation AUC', 'Pair rankings\nchanged']):
        ax.text(x, 6.22, title, ha='center', weight='bold', linespacing=1.05)
    ax.axhline(6.0, color=NAVY, lw=1)
    for y, task in enumerate(reversed(TASK_NAMES)):
        row = rows.loc[task]
        y += .5
        if int(y) % 2 == 0:
            ax.axhspan(y - .5, y + .5, color='#f3f6fa', linewidth=0)
        ax.text(0, y, TASK_NAMES[task], va='center')
        share = row.body / row.encoder_traces
        ax.barh(y, .205, left=.205, height=.35, color='#dfe5eb')
        ax.barh(y, .205 * share, left=.205, height=.35, color=MARK_BLUE)
        ax.text(.497, y, '100%' if share == 1 else f'{share:.1%}', va='center', ha='right')
        ax.text(.606, y, f'{row.routed_auc:.3f}', va='center', ha='center')
        ax.text(.772, y, f'{row.simulated_auc:.3f}', va='center', ha='center')
        ax.text(.935, y, f'{row.changed_pairs} of {row.pairs}', va='center', ha='center')
    ax.axhline(0, color='#a5b4c4', lw=1)
    ax.text(0, -.65, 'Bars count one accelerometer trace per clip and site used by UniMTS. The body simulation is GVHMR + WIMUSim.', color=MUTED, fontsize=13.5)
    fig.savefig(root / 'prior2_overlap.png', dpi=220, bbox_inches='tight', pad_inches=.09)
    plt.close(fig)


if __name__ == '__main__':
    main()
