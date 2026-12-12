"""Assemble the method overview figure (Layout A) from the separate components of prepare_method_overview_components.py.

The SVG is written element by element, not by a plotting library, so it stays editable:
  label       one <text> element in Times New Roman (words, symbols, numbers)
  arrow       one <g> holding a line <path> and a head <path> (no SVG markers: several editors drop them)
  box         one <rect>
  component   one <g id="..."> holding the component's own SVG, its ids made unique, placed by a transform (never redrawn)
Formulas and the graphs stay outlined shapes, as the components were drawn (the font has no combining accents).

Every connection follows the paper run (paper/model.py) and Section 3 of the paper:
  video -> human mesh recovery      only the reference view (meta['reference_camera'])
  video -> dense point tracking     every view
  body -> candidate 1               body-model position and orientation alone
  body + tracks -> candidates 2-4   the tracks join the line below the branch to candidate 1
  candidates -> switch              four signals per sensor and signal type, the switch position is the stored route
  body + tracks -> routing inputs   the same line continues to the fitted expected-loss functions (no candidate signal is read)
  fitted functions -> switch        arg min
  worn IMU, dashed                  the gain of candidate 4 and the candidate losses that fit the functions: training only

Run from method1_fixed/:
    /home/zkavian/fall_project/.venv/bin/python -B main_figures/draw_method_overview.py
Output: DL_project_report/figures/fig1_method_overview.svg, .pdf, and a 600 dpi .png preview. Size 5.5 in wide.
"""

from study_paths import configured_path

from study_paths import FIGURE_OUTPUT

from pathlib import Path
from xml.sax.saxutils import escape
import json
import re
import shutil
import subprocess

import numpy as np
from PIL import ImageFont

HERE = Path(__file__).resolve().parent
WORK = FIGURE_OUTPUT / "overview_components"
ICONS = WORK / "icons"
OUT = FIGURE_OUTPUT / "method_overview"
FONT_DIR = configured_path(
    "VIRTUAL_IMU_FONT_DIR", Path.home() / ".local/share/fonts/times-new-roman"
)
RSVG = shutil.which("rsvg-convert")

COLOURS = [
    "#8c8c8c",
    "#257de0",
    "#f47230",
    "#00b894",
]  # candidates 1-4, as in the components and the result figures
INK, MUTED, HAIR, WHITE = "#191919", "#666666", "#d3d8de", "#ffffff"
TINT = "#f1f4f8"  # the proposed block
FAMILY = "'Times New Roman', Times, serif"
NAMES = [
    "Body-model kinematics",
    "Residual-corrected kinematics",
    "Track-driven kinematics",
    "Inverted-pendulum tilt",
]
SENSOR = "6360"
IN = 72.0


def n(v):
    return f"{float(v):.2f}".rstrip("0").rstrip(".")


_fonts = {}


def width(string, size, bold=False, italic=False):
    """Width of a string in points (Times New Roman)."""
    key = (
        "Timesbi.TTF"
        if bold and italic
        else "Timesbd.TTF"
        if bold
        else "Timesi.TTF"
        if italic
        else "Times.TTF"
    )
    if key not in _fonts:
        _fonts[key] = ImageFont.truetype(str(FONT_DIR / key), 200)
    return _fonts[key].getlength(string) * size / 200


class Component:
    """One component SVG, ready to be placed as a group."""

    used = {}

    def __init__(self, name, restyle=None):
        s = (ICONS / f"{name}.svg").read_text()
        m = re.search(r'<svg[^>]*?width="([\d.]+)pt" height="([\d.]+)pt"', s)
        self.name, self.w, self.h = name, float(m[1]), float(m[2])
        body = s[s.index(">", s.index("<svg")) + 1 : s.rindex("</svg>")]
        body = re.sub(r"<metadata>.*?</metadata>", "", body, flags=re.S)
        body = re.sub(
            r"<defs>\s*<style[^>]*>.*?</style>\s*</defs>", "", body, flags=re.S
        )
        body = re.sub(
            r'<g id="patch_1">\s*<path d="[^"]*" style="fill: none"/>\s*</g>', "", body
        )  # the empty page rectangle
        for old, new in (restyle or {}).items():
            assert old in body, (name, old)
            body = body.replace(old, new)
        self.body = body.strip()

    def group(self, x, y, scale=1.0):
        k = Component.used[self.name] = Component.used.get(self.name, 0) + 1
        key = "c" + self.name + ("" if k == 1 else f"_{k}")
        p = key + "--"
        b = re.sub(r'\bid="', f'id="{p}', self.body)
        b = re.sub(r"url\(#", f"url(#{p}", b)
        b = re.sub(r'xlink:href="#', f'xlink:href="#{p}', b)
        t = f"translate({n(x)} {n(y)})" + ("" if scale == 1 else f" scale({n(scale)})")
        return f'<g id="{key}" transform="{t}" stroke-linejoin="round">\n{b}\n</g>'


class Figure:
    def __init__(self, w, h):
        self.w, self.h, self.groups, self.order = w, h, {}, []

    def add(self, group, element):
        if group not in self.groups:
            self.groups[group] = []
            self.order.append(group)
        self.groups[group].append(element)

    # ---- boxes and dots
    def rect(self, g, x, y, w, h, fill="none", stroke="none", lw=0.6, r=0, name=None):
        a = f' id="{name}"' if name else ""
        s = "" if stroke == "none" else f' stroke="{stroke}" stroke-width="{n(lw)}"'
        self.add(
            g,
            f'<rect{a} x="{n(x)}" y="{n(y)}" width="{n(w)}" height="{n(h)}" rx="{n(r)}" fill="{fill}"{s}/>',
        )

    def circle(self, g, x, y, r, fill=INK, stroke="none", lw=0.9):
        s = "" if stroke == "none" else f' stroke="{stroke}" stroke-width="{n(lw)}"'
        self.add(g, f'<circle cx="{n(x)}" cy="{n(y)}" r="{n(r)}" fill="{fill}"{s}/>')

    # ---- lines and arrows
    @staticmethod
    def trace(points, radius):
        """Path through the points with rounded corners."""
        p = np.asarray(points, float)
        d = f"M {n(p[0, 0])} {n(p[0, 1])}"
        for i in range(1, len(p) - 1):
            a, b = p[i] - p[i - 1], p[i + 1] - p[i]
            la, lb = np.linalg.norm(a), np.linalg.norm(b)
            r = min(radius, la / 2, lb / 2)
            q0, q1 = p[i] - a / la * r, p[i] + b / lb * r
            d += f" L {n(q0[0])} {n(q0[1])} Q {n(p[i, 0])} {n(p[i, 1])} {n(q1[0])} {n(q1[1])}"
        return d + f" L {n(p[-1, 0])} {n(p[-1, 1])}"

    def line(
        self,
        g,
        points,
        colour=INK,
        lw=0.8,
        dash=None,
        radius=2.2,
        cap="round",
        name=None,
    ):
        a = f' id="{name}"' if name else ""
        k = f' stroke-dasharray="{dash}"' if dash else ""
        self.add(
            g,
            f'<path{a} d="{self.trace(points, radius)}" fill="none" stroke="{colour}" stroke-width="{n(lw)}" '
            f'stroke-linecap="{cap}" stroke-linejoin="round"{k}/>',
        )

    def arrow(
        self,
        g,
        points,
        colour=INK,
        lw=0.8,
        head=(4.0, 3.2),
        dash=None,
        radius=2.2,
        name=None,
    ):
        """A line that ends in a filled head. One group, so the arrow moves as one object."""
        p = np.asarray(points, float)
        u = p[-1] - p[-2]
        u /= np.linalg.norm(u)
        v = np.array([-u[1], u[0]])
        tip, base = p[-1], p[-1] - u * head[0]
        q = p.copy()
        q[-1] = tip - u * head[0] * 0.8
        a = f' id="{name}"' if name else ""
        k = f' stroke-dasharray="{dash}"' if dash else ""
        cap = "butt" if dash else "round"
        tri = " ".join(
            f"{n(c[0])} {n(c[1])}"
            for c in (tip, base + v * head[1] / 2, base - v * head[1] / 2)
        )
        self.add(
            g,
            f'<g{a}>\n <path d="{self.trace(q, radius)}" fill="none" stroke="{colour}" stroke-width="{n(lw)}" '
            f'stroke-linecap="{cap}" stroke-linejoin="round"{k}/>\n <path d="M {tri.replace(" ", " L ", 2).replace(" L ", " ", 1)} Z" fill="{colour}"/>\n</g>',
        )

    # ---- labels
    def text(
        self,
        g,
        x,
        y,
        content,
        size=7,
        anchor="start",
        fill=INK,
        bold=False,
        italic=False,
        name=None,
    ):
        """content: a string, or a list of (string, flags); flags hold 'b' bold, 'i' italic, 'r' upright, '_' subscript, '^' superscript."""
        a = f' id="{name}"' if name else ""
        style = (' font-weight="bold"' if bold else "") + (
            ' font-style="italic"' if italic else ""
        )
        if isinstance(content, str):
            inner = escape(content)
        else:
            inner, shift = "", 0.0
            for string, flags in content:
                t = ""
                if "b" in flags:
                    t += ' font-weight="bold"'
                if "i" in flags:
                    t += ' font-style="italic"'
                if "r" in flags:
                    t += ' font-style="normal" font-weight="normal"'
                want = (
                    0.26 * size
                    if "_" in flags
                    else -0.36 * size
                    if "^" in flags
                    else 0.0
                )
                if "_" in flags or "^" in flags:
                    t += f' font-size="{n(0.7 * size)}"'
                if abs(want - shift) > 1e-9:
                    t += f' dy="{n(want - shift)}"'
                shift = want
                inner += f"<tspan{t}>{escape(string)}</tspan>" if t else escape(string)
        self.add(
            g,
            f'<text{a} x="{n(x)}" y="{n(y)}" font-family="{FAMILY}" font-size="{n(size)}"{style} text-anchor="{anchor}" fill="{fill}">{inner}</text>',
        )

    def place(self, g, component, x, y, scale=1.0):
        self.add(g, component.group(x, y, scale))
        return x, y, component.w * scale, component.h * scale

    def svg(self, title, description):
        out = [
            '<?xml version="1.0" encoding="UTF-8"?>',
            f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" version="1.1" '
            f'width="{n(self.w)}pt" height="{n(self.h)}pt" viewBox="0 0 {n(self.w)} {n(self.h)}">',
            f"<title>{escape(title)}</title>",
            f"<desc>{escape(description)}</desc>",
        ]
        last = ["connections", "training-only"]
        for g in [g for g in self.order if g not in last] + [
            g for g in last if g in self.groups
        ]:
            out.append(f'<g id="{g}">')
            out.extend(self.groups[g])
            out.append("</g>")
        out.append("</svg>")
        return "\n".join(out) + "\n"


def build():
    d = np.load(WORK / "overview_icons_data.npz")
    meta = json.loads(str(d["meta"]))
    notes = json.loads((WORK / "draw_notes.json").read_text())
    lumbar = meta["sites"].index(SENSOR)
    chosen = {s: int(d[f"choice_{s}"][lumbar]) for s in ("Accelerometer", "Gyroscope")}
    assert chosen["Accelerometer"] == chosen["Gyroscope"], (
        "one switch is drawn: both signal types of the example sensor take the same candidate"
    )
    route = chosen["Accelerometer"]
    cameras = meta["cameras"]
    reference = cameras.index(meta["reference_camera"])
    views = [reference] + [
        i for i in range(len(cameras)) if i != reference
    ]  # the reference view on top: it alone feeds the mesh recovery
    tracked = cameras.index(notes["tracking_camera"])

    C = lambda name, **kw: Component(name, **kw)
    thick = {
        "stroke-width: 0.75": "stroke-width: 1.25"
    }  # small copies of the waveforms keep a visible line
    F = Figure(396.0, 244.0)
    T, S = 8.4, 15.4  # baselines of the stage titles and of the line under them

    AX, VW, VH = 2.0, 40.32, 30.24
    BX, BW = 52.0, 56.0
    BC = BX + BW / 2
    BUS = 119.5
    PX0, PX1, PY0, PY1 = 125.0, 343.0, 13.5, 232.0
    CX, TX, CX1 = 128.0, 154.0, 241.0
    DX0, DX1 = 259.5, 341.5
    EX0, EX1 = 349.0, 395.0
    EC = (EX0 + EX1) / 2
    ROW, RH = 42.0, 44.0
    rows = ROW + RH * np.arange(4)
    FEED = 226.5  # the routing-input line under the candidates
    TRAIN = 239.0  # the training-only line under the block

    F.rect(
        "panels", PX0, PY0, PX1 - PX0, PY1 - PY0, fill=TINT, r=4, name="panel-proposed"
    )
    F.rect(
        "panels",
        CX - 1,
        16,
        CX1 + 1.5 - (CX - 1),
        24,
        fill=WHITE,
        r=2,
        name="strip-sensor-model",
    )
    F.rect(
        "panels",
        DX0 - 0.5,
        16,
        DX1 - DX0 + 0.5,
        24,
        fill=WHITE,
        r=2,
        name="strip-routing-rule",
    )
    F.rect(
        "panels",
        DX0 - 0.5,
        94,
        DX1 - DX0 + 0.5,
        116,
        fill=WHITE,
        r=2,
        name="card-expected-loss",
    )

    g = "stage-1-video"
    F.text(g, AX, T, "Video", bold=True)
    F.place(
        g, C("1_camera_glyph"), AX + width("Video", 7, bold=True) + 2.5, T - 6.4, 0.5
    )
    F.text(g, AX, S, "multi-view", size=6, fill=MUTED)
    view_y = 19.0 + 33.0 * np.arange(len(views))
    for y, i in zip(view_y, views):
        F.place(g, C(f"1_video_view_{'abc'[i]}"), AX, y)

    g = "stage-2-human-mesh-recovery"
    frozen = C("0_frozen_mark")

    def sub(g, x, y, label):
        """A muted line naming the pretrained models, with the frozen mark."""
        w = width(label, 6)
        F.text(g, x - (w + 7.5) / 2, y, label, size=6, fill=MUTED)
        F.place(g, frozen, x - (w + 7.5) / 2 + w + 1.5, y - 5.2, 0.6)

    F.text(g, BC, T, "Human mesh recovery", anchor="middle", bold=True)
    sub(g, BC, S, "GVHMR")
    mesh = C("2_body_mesh")
    mx, my, mw, mh = F.place(g, mesh, BC - mesh.w / 2, 18.0)
    body_y = my + 0.42 * mh  # the body line leaves the mesh at the waist
    F.text(
        g,
        mx + mw + 3.4,
        body_y - 2.6,
        [("p", "b"), (", ", ""), ("R", "i"), ("s", "i_")],
        size=6.5,
        name="label-body-motion",
    )

    g = "stage-3-dense-point-tracking"
    F.text(g, BC, 97.4, "Dense point tracking", anchor="middle", bold=True)
    sub(g, BC, 104.6, "RTMW-L · AllTracker")
    crop = C("3_point_tracking")
    ks = BW / crop.w
    cx, cy, cw, ch = F.place(g, crop, BX, 108.0, ks)
    lens = C("3_site_trajectory")
    ls = 0.9
    lx, ly, lw_, lh = F.place(g, lens, 71.5, 161.0, ls)
    # leader from the tracked lumbar region to its magnified trajectory
    x0, y0, wd = d[f"view{tracked}_crop"]
    Sin = 0.92
    o = d[f"view{tracked}_origin"][lumbar]
    to_pt = lambda q: np.array(
        [
            cx + ((q[0] - x0) / wd * Sin + 0.008) / (Sin + 0.016) * cw,
            cy + (1 - ((1 - (q[1] - y0) / wd) * Sin + 0.008) / (Sin + 0.016)) * ch,
        ]
    )
    site = to_pt(o)
    radius = d[f"view{tracked}_radius"][lumbar] / wd * Sin / (Sin + 0.016) * cw
    half = d[f"view{tracked}_length"][lumbar] / wd * Sin / (Sin + 0.016) * cw
    centre = np.array([lx + lw_ / 2, ly + lh / 2])
    R_lens = (0.56 / 2 - 0.015) * IN * ls
    start = site + np.array([radius * 0.45, half + radius * 0.9])
    u = centre - start
    u /= np.linalg.norm(u)
    F.line(g, [start, centre - u * R_lens], lw=0.5, name="leader-trajectory")
    F.text(
        g,
        lx - 9.5,
        ly + lh / 2 + 2.2,
        [("u", "b")],
        size=7,
        name="label-track-displacement",
    )

    g = "stage-4-candidate-reconstructions"
    F.text(g, CX, T, "Candidate reconstructions", bold=True)
    F.place(g, C("4_sensor_model_glyph"), CX + 2.5, 19.8, 0.6)
    F.place(g, C("4_sensor_model_eq"), TX - 1.1, 17.3, 0.78)
    spark_y = rows + 34.0
    for k in range(4):
        y = rows[k]
        if k:
            F.line(g, [(CX, y), (CX1, y)], colour=HAIR, lw=0.5, name=f"rule-{k}")
        F.place(g, C(f"4_candidate{k + 1}_mechanism"), CX, y + 0.3)
        F.circle(g, CX + 3.1, y + 5.4, 3.3, fill=COLOURS[k])
        F.text(
            g,
            CX + 3.1,
            y + 7.3,
            str(k + 1),
            size=5.6,
            anchor="middle",
            fill=WHITE,
            bold=True,
        )
        F.text(g, TX, y + 10.6, NAMES[k], name=f"label-candidate-{k + 1}")
        F.place(g, C(f"4_candidate{k + 1}_eq"), TX - 1.1, y + 13.6, 0.78)
        F.text(g, TX, spark_y[k] + 2.1, [("a", "b")], size=6.5)
        F.place(
            g,
            C(f"4_candidate{k + 1}_acc", restyle=thick),
            TX + 5.0,
            spark_y[k] - 3.96,
            0.5,
        )
        F.text(g, TX + 42.6, spark_y[k] + 2.1, [("ω", "bi")], size=6.5)
        F.place(
            g,
            C(f"4_candidate{k + 1}_gyro", restyle=thick),
            TX + 49.3,
            spark_y[k] - 3.96,
            0.5,
        )

    g = "stage-5-expected-loss-routing"
    F.text(g, DX0, T, "Expected-loss routing", bold=True)
    F.place(g, C("5_routing_eq"), DX0 + 0.8, 16.2, 0.78)
    top, bottom = C("5_routing_stack_acc"), C("5_routing_stack_gyro")
    F.place(g, top, DX0, 96.0)
    F.place(g, bottom, DX0, 96.0 + top.h)
    plot_w = top.w
    for comp, y, label in (
        (top, 96.0, "accelerometer"),
        (bottom, 96.0 + top.h, "gyroscope"),
    ):
        base = (
            0.06 if comp is top else 0.22
        )  # bottom margin of the graph (in), as drawn in draw_method_overview_components.py
        F.text(
            g,
            DX0 + plot_w - 0.05 * IN - 2.2,
            y + comp.h - base * IN - 2.6,
            label,
            size=6,
            anchor="end",
            fill=MUTED,
            name=f"label-{label}",
        )
    axis_x = (
        DX0 + (0.22 + (plot_w / IN - 0.22 - 0.05) / 2) * IN
    )  # middle of the displacement axis
    plots_bottom = 96.0 + top.h + bottom.h

    # the switch: one position per sensor and signal type
    pin_x, node = DX0 + 9.0, np.array([DX0 + 39.0, 64.25])
    pins = 50.0 + 9.5 * np.arange(4)
    for k in range(4):
        lane = (
            CX1 + 4.5 + 3.5 * k
        )  # candidate 4 takes the outer lane, so no two lines cross
        F.line(
            "connections",
            [
                (CX1 - 2.6, spark_y[k]),
                (lane, spark_y[k]),
                (lane, pins[k]),
                (pin_x - 1.75, pins[k]),
            ],
            colour=COLOURS[k],
            lw=1.1,
            name=f"signal-candidate-{k + 1}",
        )
    for k in range(4):
        F.circle(
            g,
            pin_x,
            pins[k],
            1.75,
            fill=COLOURS[k] if k == route else WHITE,
            stroke=COLOURS[k],
        )
    F.line(g, [(pin_x, pins[route]), node], lw=1.2, name="switch-arm")
    F.circle(g, node[0], node[1], 2.0)
    F.text(g, node[0] + 5.0, 73.6, "per sensor and", size=6, fill=MUTED, italic=True)
    F.text(g, node[0] + 5.0, 80.0, "signal type", size=6, fill=MUTED, italic=True)
    mid = (np.array([pin_x, pins[route]]) + node) / 2
    F.arrow(
        g,
        [(mid[0], 94.6), (mid[0], mid[1] + 2.6)],
        lw=0.7,
        head=(3.4, 2.8),
        name="arrow-arg-min",
    )
    F.text(g, mid[0] + 3.0, 90.6, "arg min", size=6.5, name="label-arg-min")

    g = "stage-6-virtual-imu"
    F.text(g, EX0, T, "Virtual IMU", bold=True)
    F.text(g, EX0, S, "15 sensors", size=6, fill=MUTED)
    # key of the split marker: left half accelerometer, right half gyroscope
    kx, ky = EX0 + 6.2, 19.6
    F.text(g, EX0, ky + 4.9, [("a", "b")], size=6.5)
    F.rect(g, kx, ky, 2.6, 5.2, fill=MUTED)
    F.rect(g, kx + 2.6, ky, 2.6, 5.2, fill="#b5b5b5")
    F.text(g, kx + 7.0, ky + 4.9, [("ω", "bi")], size=6.5)
    imu = C("6_virtual_imu_map")
    ix, iy, iw, ih = F.place(g, imu, EC - imu.w / 2 + 1.0, node[1] - 0.44 * imu.h)
    sig = C("6_virtual_imu_signals", restyle={"stroke-width: 0.6": "stroke-width: 1.0"})
    sx, sy, sw, sh = F.place(g, sig, EX1 - sig.w * 0.6, iy + ih + 3.5, 0.6)
    F.text(g, EX0, sy + sh * 0.25 + 2.0, [("a", "b")], size=6.5)
    F.text(g, EX0 - 0.4, sy + sh * 0.75 + 2.0, [("ω", "bi")], size=6.5)
    sway = C("6_sway_measure")
    wy = sy + sh + 20.5
    wx = EC + 1.0 - sway.w / 2
    F.place(g, sway, wx, wy)
    F.arrow(
        "connections",
        [
            (EX0 + 2.5, sy + sh + 2.0),
            (EX0 + 2.5, wy + sway.h / 2),
            (wx - 0.5, wy + sway.h / 2),
        ],
        name="arrow-feature-extraction",
    )
    F.text(g, EX0 + 6.5, sy + sh + 8.6, "IMU feature", size=6)
    F.text(g, EX0 + 6.5, sy + sh + 15.0, "extraction", size=6)
    F.text(g, EC, wy + sway.h + 7.4, "Gait and balance", size=6.5, anchor="middle")
    F.text(g, EC, wy + sway.h + 14.2, "measures", size=6.5, anchor="middle")

    g = "training-only"
    wy0 = 152.0
    F.text(g, AX, wy0, "Worn IMU", bold=True)
    F.text(g, AX, wy0 + 7.0, "training only", size=6, fill=MUTED, italic=True)
    F.place(g, C("7_worn_imu_glyph"), AX, wy0 + 10.0, 0.7)
    F.place(g, C("7_worn_acc", restyle=thick), AX, wy0 + 31.5, 0.58)
    F.place(g, C("7_worn_gyro", restyle=thick), AX, wy0 + 41.5, 0.58)
    dash = "2.4 1.8"
    gain_x = CX + 11.3  # under the pendulum of candidate 4
    loss_x = DX1 - 7.5
    F.line(
        g,
        [(gain_x, FEED - 2.2), (gain_x, FEED + 2.2)],
        colour=TINT,
        lw=3.2,
        cap="butt",
        name="bridge",
    )  # the dashed line passes over the routing-input line
    F.arrow(
        g,
        [
            (AX + 19.0, wy0 + 53.5),
            (AX + 19.0, TRAIN),
            (loss_x, TRAIN),
            (loss_x, plots_bottom + 2.6),
        ],
        colour=MUTED,
        lw=0.7,
        dash=dash,
        head=(3.6, 3.0),
        name="arrow-candidate-losses",
    )
    F.arrow(
        g,
        [(gain_x, TRAIN), (gain_x, rows[3] + RH + 1.2)],
        colour=MUTED,
        lw=0.7,
        dash=dash,
        head=(3.6, 3.0),
        name="arrow-tilt-gain",
    )
    F.circle(g, gain_x, TRAIN, 1.1, fill=MUTED)
    F.text(
        g,
        gain_x + 3.0,
        TRAIN - 2.4,
        [("γ", "i")],
        size=7,
        fill=MUTED,
        name="label-tilt-gain",
    )
    F.text(
        g,
        loss_x - 3.2,
        FEED - 0.6,
        [("ℓ", "i"), ("(", "^"), ("k", "i^"), (")", "^")],
        size=7,
        anchor="end",
        fill=MUTED,
        name="label-candidate-losses",
    )

    g = "connections"
    ref_y = view_y[0]
    F.arrow(
        g,
        [(AX + VW + 0.6, ref_y + 12.0), (mx - 0.6, ref_y + 12.0)],
        name="arrow-reference-view-to-mesh-recovery",
    )
    feed_x, track_y = AX + VW + 3.2, cy + ch / 2
    F.arrow(
        g,
        [
            (AX + VW + 0.6, ref_y + 23.0),
            (feed_x, ref_y + 23.0),
            (feed_x, track_y),
            (BX - 0.6, track_y),
        ],
        name="arrow-all-views-to-point-tracking",
    )
    for y in view_y[1:]:
        F.line(g, [(AX + VW + 0.6, y + VH / 2), (feed_x, y + VH / 2)])
        F.circle(g, feed_x, y + VH / 2, 1.15)
    # the body line: candidate 1 branches off first, then the tracks join, then candidates 2-4 and the routing inputs
    join_y = rows[0] + RH + 0.0
    F.line(
        g,
        [
            (cx + cw + 0.6, track_y),
            (BUS - 4.6, track_y),
            (BUS - 4.6, join_y),
            (BUS, join_y),
        ],
        name="line-track-displacement",
    )
    F.arrow(
        g,
        [
            (mx + mw + 1.4, body_y),
            (BUS, body_y),
            (BUS, FEED),
            (axis_x, FEED),
            (axis_x, plots_bottom + 2.6),
        ],
        name="arrow-body-and-tracks-to-routing-inputs",
    )
    for k in range(4):
        y = rows[k] + RH / 2
        F.arrow(
            g,
            [(BUS, y), (PX0 + 1.6, y)],
            head=(3.6, 3.0),
            name=f"arrow-into-candidate-{k + 1}",
        )
        F.circle(g, BUS, y, 1.15)
    F.circle(g, BUS, join_y, 1.15)
    F.text(
        g,
        gain_x + 5.5,
        FEED - 2.3,
        [("routing inputs ", ""), ("x", "b")],
        size=6,
        name="label-routing-inputs",
    )
    F.arrow(
        g,
        [node, (ix - 1.2, node[1])],
        colour=COLOURS[route],
        lw=1.4,
        head=(5.2, 4.2),
        name="arrow-routed-signal",
    )
    return F


def main():
    F = build()
    svg = F.svg(
        "Method overview: from multi-view video to virtual IMUs",
        "Video, human mesh recovery and dense point tracking, four candidate reconstructions, expected-loss routing, virtual IMU. "
        "Dashed lines are used in training only. Assembled by draw_method_overview.py from the components in icons/.",
    )
    OUT.parent.mkdir(exist_ok=True)
    OUT.with_suffix(".svg").write_text(svg)
    import xml.dom.minidom

    dom = xml.dom.minidom.parse(str(OUT.with_suffix(".svg")))
    ids = [
        e.getAttribute("id")
        for e in dom.getElementsByTagName("*")
        if e.hasAttribute("id")
    ]
    assert len(ids) == len(set(ids)), "ids repeat"
    subprocess.run(
        [
            RSVG,
            "-f",
            "pdf",
            "-o",
            str(OUT.with_suffix(".pdf")),
            str(OUT.with_suffix(".svg")),
        ],
        check=True,
    )
    subprocess.run(
        [
            RSVG,
            "-w",
            str(int(round(F.w / IN * 600))),
            "-b",
            "white",
            "-o",
            str(OUT.with_suffix(".png")),
            str(OUT.with_suffix(".svg")),
        ],
        check=True,
    )
    print(
        f"{F.w / IN:.2f} x {F.h / IN:.2f} in",
        len(dom.getElementsByTagName("text")),
        "labels",
        len(ids),
        "ids",
        sorted(Component.used),
    )


if __name__ == "__main__":
    main()
