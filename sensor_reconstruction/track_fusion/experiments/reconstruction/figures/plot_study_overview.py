"""Compose the report overview from the current run's rendered icons and signals."""

import json

import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Circle, Rectangle
import numpy as np

from draw_method_overview_components import DATA, ICONS, SENSOR, COLOURS
from study_paths import FIGURE_OUTPUT

INK = "#122c40"
TEAL = "#075c61"


def draw():
    font_manager.findfont("Times New Roman", fallback_to_default=False)
    plt.rcParams.update({"font.family": "Times New Roman", "text.color": INK})
    fig = plt.figure(figsize=(12, 4.05))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 1200), ylim=(405, 0))
    ax.axis("off")

    def label(x, y, text, size=15, color=INK, weight="bold", align="center"):
        ax.text(x, y, text, ha=align, va="center", fontsize=size,
                color=color, weight=weight, linespacing=1.1)

    def icon(name, x, y, width, height):
        pixels = plt.imread(ICONS / (name + ".png"))
        scale = min(width / pixels.shape[1], height / pixels.shape[0])
        h, w = np.array(pixels.shape[:2]) * scale / 2
        ax.imshow(pixels, extent=(x-w, x+w, y+h, y-h), aspect="auto", zorder=2)

    def arrow(x, y, end, color=INK):
        ax.annotate("", (end, y), (x, y), arrowprops=dict(
            arrowstyle="-|>", lw=1.4, color=color, shrinkA=0, shrinkB=0))

    for a, b, title in [(4, 263, "Motion from video"), (282, 664, "Four reconstructions"),
                        (1003, 1196, "Virtual IMUs")]:
        label((a+b)/2, 25, title, 18)
        ax.plot([a,b], [49,49], color=INK, lw=1.3)
    label(60, 73, "Views")
    for i, suffix in enumerate("abc"):
        y = 141 + 103*i
        ax.add_patch(Rectangle((12, y-46), 94, 92, ec="#547187", fc="white"))
        icon("1_video_view_" + suffix, 59, y, 86, 84)
    for y, name, title, caption in [(143, "2_body_mesh", "GVHMR", "3D body"),
                                     (315, "3_point_tracking", "AllTracker", "Point tracks")]:
        arrow(110, y, 136)
        label(197, y-70, title)
        icon(name, 197, y, 115, 114)
        label(197, y+68, caption, 14, weight="normal")
        arrow(255, y, 282)
    labels = ["3D body motion", "3D body motion\ncorrected by tracks",
              "Point tracks on\na fixed pose", "Tracked tilt and\ntranslation"]
    for i, (title, color) in enumerate(zip(labels, COLOURS)):
        y = 94 + 88*i
        if i:
            ax.plot([285, 617], [y-44]*2, color="#b6c6cd", lw=0.8)
        ax.add_patch(Circle((308,y), 15, color=color))
        label(308,y,str(i+1),14,"white")
        icon(f"4_candidate{i+1}_mechanism", 357,y,55,77)
        label(398,y,title,15,align="left")
        arrow(605,y,627)
    ax.add_patch(Rectangle((629,58), 35,338,fc="#e7eef2",ec="#acc2ce"))
    ax.text(646,227,"WIMUSim",rotation=90,ha="center",va="center",size=17,weight="bold")
    arrow(666,228,685)
    ax.add_patch(Rectangle((688,4),295,393,fc="#e7f5f3",ec="none"))
    ax.add_patch(Rectangle((688,4),295,45,fc=TEAL,ec="none"))
    label(835,26,"Expected-loss router",17,"white")
    label(835,72,"Minimum predicted error",14,TEAL)
    icon("6_virtual_imu_map",1097,139,149,167)
    with np.load(DATA) as data:
        site = json.loads(str(data["meta"]))["sites"].index(SENSOR)
        for j, (signal, suffix, title) in enumerate([
            ("Accelerometer","acc","Acceleration"), ("Gyroscope","gyro","Angular velocity")
        ]):
            winner = int(data["choice_" + signal][site])
            top = 106 + 154*j
            label(829, top, signal)
            for i, color in enumerate(COLOURS):
                y = top+30+31*i
                if i == winner:
                    ax.add_patch(Rectangle((698,y-15),270,30,fc="white",ec=color,lw=1))
                ax.add_patch(Circle((718,y),11,color=color))
                label(718,y,str(i+1),11,"white")
                icon(f"4_candidate{i+1}_{suffix}",838,y,205,28)
            out = 251 + 84*j
            y = top+30+31*winner
            color = COLOURS[winner]
            ax.plot([941,995,995],[y,y,out],lw=1.6,color=color)
            arrow(995,out,1017,color)
            icon(f"4_candidate{winner+1}_{suffix}",1105,out,164,44)
            label(1105,out+33,title,14,weight="normal")
    fig.savefig(FIGURE_OUTPUT / "method_overview.png", dpi=360)
    plt.close(fig)


if __name__ == "__main__":
    draw()
