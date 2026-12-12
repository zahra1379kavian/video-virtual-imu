"""Horizontal lumbar sway for the selected settings and current virtual IMU."""
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use('Agg')
from matplotlib import font_manager, pyplot as plt

from shin_tracks import OUT


def main():
    data = pd.read_csv(OUT / 'best_predictions.csv')
    scores = pd.read_csv(OUT / 'best_settings.csv').query("feature == 'horizontal'").set_index('condition')
    font_manager.findfont('Times New Roman', fallback_to_default=False)
    plt.rcParams.update({'font.family': 'Times New Roman', 'font.size': 12, 'axes.labelsize': 14, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, panels = plt.subplots(1, 2, figsize=(8.4, 4.4), sharex=True, sharey=True, layout='constrained')
    limit = 1.05 * np.nanmax(data[['real_horizontal', 'current_horizontal', 'horizontal']])
    for ax, condition in zip(panels, ['eyes_open', 'eyes_closed']):
        g = data[data.condition == condition]
        available = g.horizontal.notna()
        ax.plot([0, limit], [0, limit], color='.65', linestyle='--', lw=1)
        ax.scatter(g.real_horizontal, g.current_horizontal, color='.64', s=22, label='Current IMU')
        ax.scatter(g.real_horizontal[available], g.horizontal[available], color='#195d87', s=24, label='Selected setting')
        if (~available).any():
            ax.scatter(g.real_horizontal[~available], g.current_horizontal[~available], marker='s', s=47, facecolors='none', edgecolors='#985327', label='Current used as fallback')
        ax.set(xlim=(0, limit), ylim=(0, limit), xlabel='Recorded RMS (m/s²)', aspect='equal')
        r = scores.loc[condition]
        ax.set_title(f"{condition.replace('_', ' ').capitalize()}\nρ = {r.full_rho:.2f}    ICC = {r.full_icc:.2f}", fontsize=14)
    panels[0].set_ylabel('Virtual RMS (m/s²)')
    handles, labels = panels[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside lower center', ncol=3, frameon=False)
    fig.savefig(OUT / 'horizontal_sway.png', dpi=200, bbox_inches='tight', pad_inches=.07)
    plt.close(fig)


if __name__ == '__main__':
    main()
