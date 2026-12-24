"""Shared figure style: one palette (validated categorical order), thin marks, recessive axes, direct labels."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
BLUES = ["#b9d6f7", "#6aa6ec", "#257de0", "#174f95"]          # one hue, light to dark, for ordered bands
INK, MUTED, GRID, NEUTRAL = "#191919", "#666666", "#e4e4e4", "#b5b5b5"
TASK_LABEL = {"walk": "Walking", "tug": "Timed Up and Go", "turn_360": "360° turn", "sit_to_stand": "Sit-to-stand", "sway": "Standing sway"}
TASK_ORDER = ["walk", "tug", "turn_360", "sit_to_stand", "sway"]


def setup():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "text.color": INK,
        "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True, "axes.titlesize": 10,
        "axes.titleweight": "bold", "axes.titlelocation": "left", "legend.frameon": False, "figure.dpi": 150,
        "savefig.dpi": 200, "savefig.bbox": "tight", "figure.facecolor": "white", "axes.facecolor": "white"})


def bar_labels(ax, bars, fmt="{:.2f}", dy=0.012, size=7):
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + dy if h >= 0 else h - dy, fmt.format(h), ha="center",
                va="bottom" if h >= 0 else "top", fontsize=size, color=INK)


def save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    print("wrote", path)
