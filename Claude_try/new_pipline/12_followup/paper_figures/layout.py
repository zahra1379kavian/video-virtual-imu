"""PNG typesetting for the follow-up results. All layout dimensions are points."""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
from matplotlib import font_manager as fm
from matplotlib.backends.backend_agg import FigureCanvasAgg, RendererAgg
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parent / "figures" / "revised"
PAPER = OUT / "paper"
SUPP = OUT / "supplement"
DPI = 432
FONT = "Times New Roman"
INK, MUTED, RULE, GRID = "#142b3b", "#415969", "#9bb0b9", "#d6e1e4"
BLUE, TEAL, RUST = "#295c94", "#006f68", "#ad481c"
mpl.rcParams.update({
    "font.family": FONT, "font.size": 14, "text.color": INK,
    "axes.labelsize": 15, "axes.labelcolor": INK, "axes.edgecolor": RULE,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelsize": 13,
    "ytick.labelsize": 13, "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "legend.fontsize": 14, "axes.unicode_minus": True,
    "text.hinting": "none",
})
glyphs = {}
for weight in ("normal", "bold"):
    face = fm.get_font(fm.findfont(fm.FontProperties(family=FONT, weight=weight),
                                  fallback_to_default=False))
    glyphs[weight] = set(face.get_charmap())
    if face.family_name != FONT or (weight == "bold") != ("Bold" in face.style_name):
        raise RuntimeError(f"Expected {FONT} {weight}, found {face.family_name} {face.style_name}")


@lru_cache(None)
def read(stem):
    return pd.read_csv(HERE / f"{stem}.csv")


def indexed(stem, *keys):
    return read(stem).set_index(list(keys), verify_integrity=True).sort_index()


def fmt(number, digits=3, signed=False):
    if pd.isna(number):
        return "—"
    if abs(number) < 0.5 * 10**-digits:
        return f"{0:.{digits}f}"
    return format(number, f"{'+' if signed else ''}.{digits}f").replace("-", "−")


def ci(x, metric="delta"):
    if metric in ("delta", "gap_change"):
        return x[metric], x.lo, x.hi
    return x[metric], x[metric + "_lo"], x[metric + "_hi"]


def interval(x, digits=3, signed=False):
    v, lo, hi = x
    if pd.isna(lo) or pd.isna(hi):
        return fmt(v, digits, signed)
    return f"{fmt(v, digits, signed)}  [{fmt(lo, digits)}, {fmt(hi, digits)}]"


def canvas(width, height):
    fig = Figure(figsize=(width / 72, height / 72), dpi=DPI, facecolor="white")
    FigureCanvasAgg(fig)
    return fig


def check_text(fig, path):
    """Reject collisions and clipped labels using the exported text extents."""
    renderer = fig.canvas.get_renderer()
    boxes = []
    for artist in fig.axes[0].texts:
        if not artist.get_text():
            continue
        missing = {c for c in artist.get_text() if c != "\n" and ord(c) not in glyphs[artist.get_weight()]}
        if missing:
            raise ValueError(f"{path} has missing glyphs {missing}")
        box = artist.get_window_extent(renderer)
        if not fig.bbox.contains(*box.p0) or not fig.bbox.contains(*box.p1):
            raise ValueError(f"{path} clips {artist.get_text()}")
        boxes.append((box, artist.get_text()))
    active = []
    for box, text in sorted(boxes, key=lambda item: item[0].y0):
        active = [(other, s) for other, s in active if other.y1 > box.y0]
        for other, s in active:
            if other.overlaps(box):
                raise ValueError(f"{path} overlaps {s!r} and {text!r}")
        active.append((box, text))


def save(fig, path, tight=False):
    path = path.with_suffix(".png")
    path.parent.mkdir(parents=True, exist_ok=True)
    if not tight:
        check_text(fig, path)
    options = dict(bbox_inches="tight", pad_inches=.065) if tight else {}
    fig.savefig(path, dpi=DPI, facecolor="white", pil_kwargs={"compress_level": 5}, **options)
    fig.clear()
    print(path.relative_to(OUT), flush=True)


# Text extents are measured in the actual export font before sizing each column.
_renderer = RendererAgg(1, 1, DPI)


@lru_cache(None)
def length(value, size, bold):
    prop = fm.FontProperties(family=FONT, size=size, weight="bold" if bold else "normal")
    return max(_renderer.get_text_width_height_descent(s, prop, False)[0]
               for s in str(value).split("\n")) * 72 / DPI


@dataclass(frozen=True)
class Scale:
    ticks: tuple
    width: float = 205
    color: str = TEAL

    def x(self, left, width, value):
        lo, hi = self.ticks[0], self.ticks[-1]
        if not lo - 1e-8 <= value <= hi + 1e-8:
            raise ValueError(f"{value} outside [{lo}, {hi}]")
        return left + 13 + (width - 26) * (value - lo) / (hi - lo)


@dataclass(frozen=True)
class Cell:
    text: str
    fill: object = None
    color: str = INK


def shade(value, digits=3, scale=1.0, center=0.0):
    """Light, monotone shading inside numeric cells. The number carries the value."""
    if pd.isna(value):
        return Cell("—", color=MUTED)
    relative = (value - center) / scale
    strength = np.clip(abs(relative), 0, 1) ** 1.45
    color = np.array(mpl.colors.to_rgb("#abd8d4" if relative >= 0 else "#f4bb99"))
    return Cell(fmt(value, digits), 1 - strength * (1 - color))


def label(value):
    return value.text if isinstance(value, Cell) else str(value)


def table(path, headers, rows, *, spans=(), breaks=(), left=(0,), plots=None,
          size=13.5, row=23, pad=8, equal=(), group_col=None):
    """Booktabs-style table, optionally with horizontal estimates and intervals.

    spans are (first column, exclusive end, label). Plot cells hold original
    (estimate, lower, upper) tuples, never rounded values. Empty cells are allowed.
    """
    plots = plots or {}
    cols = len(headers)
    assert rows and all(len(r) == cols for r in rows), path
    widths = []
    for j, head in enumerate(headers):
        content = max((length(label(r[j]), size, j == group_col) for r in rows
                       if j not in plots), default=0)
        widths.append(max(content + 2 * pad, length(head, size, True) + 2 * pad,
                          plots[j].width if j in plots else 0))
    covered = set()
    for start, stop, title in spans:
        assert not covered.intersection(range(start, stop))
        covered.update(range(start, stop))
        extra = max(0, length(title, size + .5, True) + 2 * pad - sum(widths[start:stop]))
        for j in range(start, stop):
            widths[j] += extra / (stop - start)
    for group in equal:
        width = max(widths[j] for j in group)
        for j in group:
            widths[j] = width
    x = np.r_[0., np.cumsum(widths)]
    w = x[-1]
    top = max((25 + title.count("\n") * (size + 1) for start, stop, title in spans
               if any(headers[start:stop])), default=0)
    header = max((head.count("\n") + 1) * (size + 1) + (top if j in covered else 0)
                 for j, head in enumerate(headers) if head)
    y0 = header + 12
    heights = [max(row, max(label(v).count("\n") + 1 for v in r) * (size + 1) + 6)
               for r in rows]
    edges = np.r_[y0, y0 + np.cumsum(heights)]
    bottom = edges[-1]
    h = bottom + (21 if plots else 0)
    margin = 4
    fig = canvas(w + 2 * margin, h + 2 * margin)
    ax = fig.add_axes([0, 0, 1, 1], xlim=(-margin, w + margin), ylim=(h + margin, -margin))
    ax.set_axis_off()

    def text(xp, yp, value, color=INK, bold=False, fs=size, align="center"):
        ax.text(xp, yp, value, va="center", ha=align, color=color, fontsize=fs,
                weight="bold" if bold else "normal", linespacing=1.0, zorder=4)

    ax.hlines([0, bottom], 0, w, lw=1.15, color=INK, zorder=3)
    ax.hlines(y0, 0, w, lw=.75, color=INK)
    for start, stop, title in spans:
        if not any(headers[start:stop]):
            text((x[start] + x[stop]) / 2, y0 / 2, title, bold=True, fs=size + .5)
            continue
        text((x[start] + x[stop]) / 2, top / 2, title, bold=True, fs=size + .5)
        ax.hlines(top, x[start] + 4, x[stop] - 4, lw=.7, color=RULE)
    for j, s in enumerate(headers):
        y = (y0 + (top if j in covered else 0)) / 2
        text(x[j] + (pad if j in left else widths[j] / 2), y, s,
             bold=True, align="left" if j in left else "center")
    for i in breaks:
        if 0 < i < len(rows):
            ax.hlines(edges[i], 0, w, lw=.65, color=RULE)
    for j, scale in plots.items():
        for tick in scale.ticks:
            xp = scale.x(x[j], widths[j], tick)
            zero = tick == 0 and scale.ticks[0] < 0
            ax.vlines(xp, y0, bottom, color=MUTED if zero else GRID,
                      lw=.85 if zero else .6, zorder=1)
            text(xp, bottom + 10, f"{tick:g}".replace("-", "−"), MUTED, fs=12.5)
    for i, r in enumerate(rows):
        y = (edges[i] + edges[i + 1]) / 2
        for j, value in enumerate(r):
            if j in plots:
                if value is None:
                    continue
                scale = plots[j]
                mid, lo, hi = [scale.x(x[j], widths[j], a) for a in value]
                assert lo <= hi
                ax.hlines(y, lo, hi, color=scale.color, lw=1.6)
                ax.vlines([lo, hi], y - 3, y + 3, color=scale.color, lw=1)
                ax.scatter(mid, y, s=45, color=scale.color, edgecolor="white", lw=.75, zorder=3)
                continue
            cell = value if isinstance(value, Cell) else Cell(str(value))
            if cell.fill is not None:
                ax.add_patch(Rectangle((x[j] + .45, edges[i] + .45), widths[j] - .9,
                                       heights[i] - .9, fc=cell.fill, ec="none", zorder=0))
            text(x[j] + (pad if j in left else widths[j] / 2), y, cell.text, cell.color,
                 j == group_col, align="left" if j in left else "center")
    save(fig, path)

