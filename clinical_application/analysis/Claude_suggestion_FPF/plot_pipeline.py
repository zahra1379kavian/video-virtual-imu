"""Schematic of the pipeline: one test at a time, used three times (IMU only, video only, IMU + video)."""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from classification_predictio_task.algorithms.Claude_suggestion_FPF.paths import FIGURES as OUT

plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman', 'Times', 'DejaVu Serif'], 'pdf.fonttype': 42})
BLUE, GREEN, ORANGE, GREY = ('#e6eef7', '#3d6f9e'), ('#e7f3ec', '#3c8a6b'), ('#fbf0df', '#b0752c'), ('#eef0f4', '#6b7a90')
PALE_BLUE, PALE_GREEN = ('#f3f7fb', '#3d6f9e'), ('#f2f9f5', '#3c8a6b')


def box(ax, x, y, w, h, title, sub, colour, size=13.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.02,rounding_size=0.1', fc=colour[0], ec=colour[1], lw=1.5))
    ax.text(x + w / 2, y + h * .64, title, ha='center', va='center', fontsize=size, fontweight='bold', color='#1f2a3a')
    ax.text(x + w / 2, y + h * .27, sub, ha='center', va='center', fontsize=10.5, color='#33415a')


def arrow(ax, points, colour):
    xs, ys = zip(*points)
    ax.plot(xs[:-1], ys[:-1], color=colour, lw=1.6, solid_capstyle='round', solid_joinstyle='round')
    ax.add_patch(FancyArrowPatch(points[-2], points[-1], arrowstyle='-|>', mutation_scale=15, lw=1.6, color=colour, shrinkA=0, shrinkB=1))


def band(ax, y, h, label):
    ax.add_patch(FancyBboxPatch((.1, y), 15.8, h, boxstyle='round,pad=0.02,rounding_size=0.15', fc='#f6f7f9', ec='none'))
    ax.text(.5, y + h - .28, label, fontsize=12, fontweight='bold', color='#6b7a90', va='center')


def lane(ax, y, colour, pale, first, encoder, features, result):
    """Two rows of one source: the frozen encoder row and the movement-feature row."""
    w, h, gap = 2.75, .82, .98
    xs = [.4, 3.6, 6.8]
    upper, lower = y + gap, y
    box(ax, xs[0], upper, w, h, *first, colour)
    box(ax, xs[1], upper, w, h, *encoder, colour)
    box(ax, xs[2], upper, w, h, 'Ridge model', 'on all 512 values', colour)
    box(ax, xs[0], lower, w, h, *features, pale)
    box(ax, xs[1], lower, w, h, 'Top 20 features', 'picked in each training set', pale)
    box(ax, xs[2], lower, w, h, 'Ridge model', 'on the 20 features', pale)
    for row in (upper, lower):
        for a, b in zip(xs[:2], xs[1:]):
            arrow(ax, [(a + w, row + h / 2), (b, row + h / 2)], colour[1])
    x, middle = 10.05, y + (gap + h) / 2
    box(ax, x, middle - .62, 2.75, 1.24, result, '1  encoder\n2  encoder + features (mean)', colour, size=14)
    arrow(ax, [(xs[2] + w, upper + h / 2), (x - .2, upper + h / 2), (x - .2, middle + .3), (x, middle + .3)], colour[1])
    arrow(ax, [(xs[2] + w, lower + h / 2), (x - .2, lower + h / 2), (x - .2, middle - .3), (x, middle - .3)], colour[1])
    return x + 2.75, middle


def main():
    fig, ax = plt.subplots(figsize=(14.2, 7.9))
    ax.set_xlim(0, 16)
    ax.set_ylim(.5, 9.35)
    ax.axis('off')

    band(ax, 2.75, 6.5, '01  ONE TEST AT A TIME: THE SAME PIPELINE, USED THREE TIMES')
    ax.text(.5, 8.55, 'repeated for: walk · turn · sit-to-stand · TUG · sway eyes open · sway eyes closed.   Encoders are published and frozen; nothing is trained on the participants except the ridge models.', fontsize=10.5, color='#33415a', va='center')
    right_a, middle_a = lane(ax, 6.2, BLUE, PALE_BLUE, ('Real IMU of the test', 'lumbar, sternum, both feet'), ('UniMTS, frozen', '10 s windows → 512 values'), ('IMU features', 'movement measures of the test'), 'IMU only')
    right_b, middle_b = lane(ax, 3.1, GREEN, PALE_GREEN, ('Video of the test', '2D body keypoints'), ('MotionBERT, frozen', '≤ 8 s windows → 512 values'), ('Video features', 'movement measures of the test'), 'Video only')
    fuse = (middle_a + middle_b) / 2
    box(ax, 13.15, fuse - .62, 2.55, 1.24, 'IMU + video', 'mean of the\nprobabilities', ORANGE, size=14)
    arrow(ax, [(right_a, middle_a), (14.42, middle_a), (14.42, fuse + .62)], ORANGE[1])
    arrow(ax, [(right_b, middle_b), (14.42, middle_b), (14.42, fuse - .62)], ORANGE[1])

    band(ax, .62, 1.95, '02  EVERY RESULT IS CHECKED THE SAME WAY')
    for x, (title, sub) in zip([.4, 4.3, 8.2, 12.1], [('Leave-pair-out AUC', '1 case + 1 control held out'), ('Chance level', '500 shuffles of the labels'), ('Smoke run', 'random and planted labels'), ('One test per model', 'nothing from another test')]):
        box(ax, x, .78, 3.55, .95, title, sub, GREY)
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / 'pipeline.png', dpi=200, bbox_inches='tight', pad_inches=.05)
    fig.savefig(OUT / 'pipeline.pdf', bbox_inches='tight', pad_inches=.05)


if __name__ == '__main__':
    main()
