"""Plot the camera displacement and saved virtual accelerometer for both standing trials."""

import argparse
from pathlib import Path

import h5py
import matplotlib
import numpy as np

matplotlib.use('Agg')
from matplotlib import font_manager, pyplot as plt


def plot(run, subject):
    font_manager.findfont('Times New Roman', fallback_to_default=False)
    plt.rcParams.update({'font.family': 'Times New Roman', 'font.size': 13, 'axes.labelsize': 14, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, panels = plt.subplots(2, 2, figsize=(10, 5.2), sharex='col', sharey='row', layout='constrained')
    for column, condition in enumerate(['eyes_open', 'eyes_closed']):
        folder = run / 'clips' / subject / condition
        with np.load(folder / 'trunk_motion.npz') as motion, h5py.File(folder / 'simulation/simulated_imu.h5') as sensor:
            valid = motion['valid']
            times = motion['timestamps'] - motion['timestamps'][valid][0]
            xy = sensor['Native/Sensors/6360/Accelerometer'][:, :2]
            for axis, values in zip(panels[:, column], [motion['displacement_mm'], xy]):
                for index, (name, color) in enumerate([('Forward–backward', '#205785'), ('Side-to-side', '#ac512e')]):
                    axis.plot(times, np.where(valid, values[:, index], np.nan), lw=.9, color=color, label=name)
                axis.margins(x=.006, y=.12)
                axis.grid(axis='y', alpha=.17)
        panels[0, column].set_title(condition.replace('_', ' ').capitalize())
        panels[1, column].set_xlabel('Time (s)')
    panels[0, 0].set_ylabel('Displacement (mm)')
    panels[1, 0].set_ylabel('Acceleration (m/s²)')
    handles, labels = panels[0, 0].get_legend_handles_labels()
    panels[0, 0].legend(handles, labels, loc='lower left', bbox_to_anchor=(0, 1.18), ncol=2, frameon=False)
    target = run / f'{subject}_standing.png'
    fig.savefig(target, dpi=180, bbox_inches='tight', pad_inches=.06)
    plt.close(fig)
    return target


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--subject', default='Sub029')
    args = parser.parse_args()
    print(plot(args.run, args.subject))
