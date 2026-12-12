"""Pipeline schematic for alltracker/fig4_router_choices_split: how one sensor gets its candidate.

The run behind that figure is stage11/four_sized_sensor_alltracker (four candidates, AllTracker tracks, one router
choice per sensor, error = waveform + size, 34 evaluation people, 3,407 cases = sensor x clip). Six numbered steps:
  1 Video          1-4 fixed cameras see a patch; GVHMR reads one camera
  2 3D body        GVHMR: joint positions p_j(t) and rotations R_j(t)
  3 Point tracks   AllTracker follows a patch at each of the 15 sensor sites: image position u_s(t)
  4 Candidates     four virtual signals for every sensor s (names and colours of the result figure):
                   3D body alone / tracks correcting the body / tracks on a fixed body / gravity from tilt
  5 Router         22 numbers x_s measured in the video only -> d_k(x_s), the predicted error of candidate k minus that of the
                   3D body (boosted trees) -> k*_s = argmin_k d_k(x_s), one choice per sensor (accelerometer + gyroscope summed).
                   Trained on the worn IMU of the other 33 people: L_k = (1 - share of the worn waveform explained) + |ln(size ratio)|
  6 Virtual IMU    every sensor takes its chosen candidate
The worn IMU runs along the bottom and enters the router only as the training error of other people.

Everything drawn is real, from one clip of that run:
  * the clip: standing with eyes closed, chosen as the clip whose shares of the four candidates over its 15 sensors are
    closest to the shares of all eyes-closed clips (12 / 21 / 14 / 53 %), among clips where the lumbar sensor is routed to
    gravity from tilt and that is also its best candidate against the worn sensor
  * body, sensor sites: the GVHMR body at the middle of the clip; video frames and the track picture show that body from
    one fixed viewpoint (pictograms, no participant image; the squares are the 15 sites, not the stored tracks)
  * candidate and worn signals: lumbar accelerometer, front-back axis, 0.1-6 Hz (the router's error band), one scale;
    each candidate is turned to the worn axes by one rotation fitted on the clip, no gain (as in Figure 5)
  * bars: the router's own predictions for that sensor (routes.csv.gz, summed over accelerometer and gyroscope)
  * body map: the router's choice for each of the 15 sensors of the clip
Not drawn (say it in the caption or the text): the 22 inputs are movement of the 3D body, track-body disagreement and
track noise in four bands (0.1-4 Hz), the number of cameras and the body part; the router type is picked inside the
training people (5 folds) and was boosted trees in every fold; tilt gains come from the 5 development people.

Run from method1_fixed/ (about 30 s; `draw` redraws from the saved numbers in a second):
    OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 ../../../../.venv/bin/python -B main_figures/draw_router_pipeline.py
Writes into main_figures/pipeline_router/: fig_pipeline_router.png and .pdf, pipeline_router_data.npz.
"""

from study_paths import FIGURE_OUTPUT

from study_paths import FIGURE_OUTPUT

from study_paths import FUSION_CACHE

from pathlib import Path
import json
import sys

import matplotlib

matplotlib.use("Agg")
from matplotlib import font_manager
from matplotlib.patches import (
    Circle,
    FancyArrowPatch,
    FancyBboxPatch,
    Polygon,
    Rectangle,
)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = FIGURE_OUTPUT / "router_pipeline"
DATA = OUT / "pipeline_router_data.npz"
DESIGN = FUSION_CACHE / "stage11" / "four_sized_sensor_alltracker"
TRACKS = "/Data/zkavian/reconstruct_sensors_by_camera/outputs/paper_alltracker/tracking"
PATHS = [
    "body",
    "tracks",
    "frozen",
    "standing",
]  # route index -> candidate, as stage11 stores it
NAMES = [
    "3D body alone",
    "Tracks correcting the body",
    "Tracks on a fixed body",
    "Gravity from tilt",
]  # the result figure's legend
COLOURS = [
    "#8c8c8c",
    "#257de0",
    "#f47230",
    "#00b894",
]  # the result figure's colours (summarize_baseline_experiments.py)
SENSOR, SIGNAL, AXIS = (
    "6360",
    "Accelerometer",
    0,
)  # lumbar, front-back axis of the upright frame
SECONDS = 20.0
PARENTS = [
    -1,
    0,
    0,
    0,
    1,
    2,
    3,
    4,
    5,
    6,
    7,
    8,
    9,
    9,
    9,
    12,
    13,
    14,
    16,
    17,
    18,
    19,
]  # SMPL-X body, 22 joints
SITES = [
    "6306",
    "6307",
    "6360",
    "7445",
    "7449",
    "7450",
    "7452",
    "7457",
    "7461",
    "7464",
    "7467",
    "7468",
    "7469",
    "7490",
    "7507",
]

INK, MUTED, FAINT, TILE, INSET, WHITE = (
    "#191919",
    "#666666",
    "#b5b5b5",
    "#f2f2ef",
    "#e4e4df",
    "#ffffff",
)
STYLE = {
    "font.family": "Times New Roman",
    "mathtext.fontset": "stix",
    "font.size": 7.5,
    "pdf.fonttype": 42,
    "savefig.dpi": 300,
}


def cases():
    """One row per sensor and clip of the evaluation people: the router's choice, its predictions, the real errors."""
    routes = pd.read_csv(DESIGN / "routes.csv.gz", dtype={"sensor": str})
    units = pd.read_csv(DESIGN / "units.csv.gz", dtype={"sensor": str})
    unit = ["clip_id", "subject", "sensor", "signal", "band"]
    u = units.merge(
        routes[unit + ["route", "kind", *["predicted_" + q for q in PATHS[1:]]]],
        on=unit,
        validate="one_to_one",
    ).query("cohort == 'evaluation'")
    assert (u.groupby(["clip_id", "sensor"]).route.nunique() == 1).all(), (
        "the router makes one choice per sensor"
    )
    c = (
        u.groupby(["clip_id", "sensor"])
        .agg(
            subject=("subject", "first"),
            task=("task", "first"),
            condition=("condition", "first"),
            route=("route", "first"),
            **{"L_" + q: ("L_" + q, "sum") for q in PATHS},
            **{"d_" + q: ("predicted_" + q, "sum") for q in PATHS[1:]},
        )
        .reset_index()
    )
    return c, u


def build():
    from importlib.util import spec_from_file_location, module_from_spec
    from scipy.signal import butter, sosfiltfilt

    c, u = cases()
    closed = c[(c.task == "sway") & (c.condition == "eyes_closed")]
    overall = np.bincount(closed.route, minlength=4) / len(closed)
    best = closed[["L_" + q for q in PATHS]].to_numpy(float).argmin(1)
    lumbar = closed[
        (closed.sensor == SENSOR)
        & (closed.route == 3)
        & (best[closed.index.get_indexer(closed.index)] == 3)
    ].clip_id
    table = (
        closed[closed.clip_id.isin(lumbar)]
        .groupby("clip_id")
        .route.apply(lambda r: np.bincount(r, minlength=4))
    )
    table = table[table.map(np.sum) == len(SITES)]
    clip_id = min(
        table.index, key=lambda k: (np.abs(table[k] / len(SITES) - overall).sum(), k)
    )
    mine = closed[closed.clip_id == clip_id].set_index("sensor")
    routes = mine.route.reindex(SITES).to_numpy(int)
    predicted = np.r_[
        0.0, mine.loc[SENSOR, ["d_" + q for q in PATHS[1:]]].to_numpy(float)
    ]
    assert predicted.argmin() == routes[SITES.index(SENSOR)] == 3

    sys.argv = [
        "experiment.py",
        "--four",
        "--sized",
        "--sensor",
        "--tracker=alltracker",
        "--tracks=" + TRACKS,
    ]  # the run behind the figure
    sys.path.insert(0, str(ROOT))
    spec = spec_from_file_location(
        "experiment", ROOT / "expected_loss/evaluate_router.py"
    )
    ex = module_from_spec(spec)
    spec.loader.exec_module(ex)
    assert ex.DIR == DESIGN and ex.PATHS == PATHS
    row = {r["clip_id"]: r for r in ex.catalog().to_dict("records")}[clip_id]
    ts, paths, _ = ex.pathway_trials(row)
    worn = ts["real"]
    fs = worn["fs"]
    values = {"worn": worn["sensors"][SENSOR]["values"][SIGNAL]} | {
        q: paths[q]["sensors"][SENSOR]["values"][SIGNAL] for q in PATHS
    }
    ok = (
        worn["valid"]
        & worn["sensors"][SENSOR]["valid"]
        & np.logical_and.reduce([np.isfinite(v).all(1) for v in values.values()])
    )
    sl = ex.longest(ok)
    sos = butter(2, (0.1, 6.0), btype="bandpass", fs=fs, output="sos")
    band = {
        k: sosfiltfilt(sos, v[sl] - v[sl].mean(0), axis=0) for k, v in values.items()
    }

    def turned(virtual, reference):  # one rotation, no gain (make_figures.rotate_to)
        a, _, b = np.linalg.svd(virtual.T @ reference)
        a[:, -1] *= np.sign(np.linalg.det(a @ b))
        return virtual @ (a @ b)

    n = int(SECONDS * fs)
    start = (len(band["worn"]) - n) // 2
    waves = {
        k: 100
        * (v if k == "worn" else turned(v, band["worn"]))[start : start + n, AXIS]
        for k, v in band.items()
    }  # cm/s^2

    _, kin = ex.fusion.body(row)
    frame = len(kin["times"]) // 2
    people = sorted(c.subject.unique())
    meta = dict(
        clip_id=clip_id,
        subject=row["subject"],
        sensor=SENSOR,
        signal=SIGNAL,
        axis="front-back",
        band_hz=[0.1, 6.0],
        seconds=SECONDS,
        clip_shares=(np.bincount(routes, minlength=4) / len(SITES)).round(3).tolist(),
        eyes_closed_shares=overall.round(3).tolist(),
        predicted_minus_body=predicted.round(4).tolist(),
        real_error=mine.loc[SENSOR, ["L_" + q for q in PATHS]]
        .to_numpy(float)
        .round(3)
        .tolist(),
        people=len(people),
        cases=int(len(c)),
        clips=int(c.clip_id.nunique()),
        router_types=u.kind.value_counts().to_dict(),
        cameras=[float(u.cameras.min()), float(u.cameras.max())],
        sampling_rate_hz=float(fs),
    )
    OUT.mkdir(exist_ok=True)
    np.savez_compressed(
        DATA,
        joints=kin["joints"][frame],
        sites=np.stack([kin[s + "_position"][frame] for s in SITES]),
        routes=routes,
        predicted=predicted,
        t=np.arange(n) / fs,
        **{"wave_" + k: v for k, v in waves.items()},
        meta=json.dumps(meta),
    )
    print(json.dumps(meta, indent=1))


def heading(ax, x, y, number, title):
    ax.add_patch(Circle((x + 0.075, y), 0.075, fc=INK, ec="none", zorder=5))
    ax.text(
        x + 0.075,
        y - 0.004,
        str(number),
        color=WHITE,
        ha="center",
        va="center",
        fontsize=7,
        fontweight="bold",
        zorder=6,
    )
    ax.text(
        x + 0.19,
        y - 0.004,
        title,
        ha="left",
        va="center",
        fontsize=8.5,
        fontweight="bold",
        color=INK,
    )


def tile(ax, x, y, w, h, colour=TILE, z=0):
    r = 0.05
    ax.add_patch(
        FancyBboxPatch(
            (x + r, y + r),
            w - 2 * r,
            h - 2 * r,
            boxstyle=f"round,pad={r}",
            fc=colour,
            ec="none",
            zorder=z,
        )
    )


def arrow(ax, x0, y0, x1, y1):
    ax.add_patch(
        FancyArrowPatch(
            (x0, y0),
            (x1, y1),
            arrowstyle="-|>",
            mutation_scale=7,
            lw=0.9,
            color=MUTED,
            shrinkA=0,
            shrinkB=0,
            zorder=4,
        )
    )


def facing_frame(joints):
    """World -> (forward, left, up) of the standing body: left = right hip -> left hip."""
    left = joints[1, :2] - joints[2, :2]
    left = left / np.linalg.norm(left)
    return np.array([[left[1], -left[0], 0], [left[0], left[1], 0], [0, 0, 1]])


def project(points, yaw, elevation):
    """Orthographic view: screen (right, up) and depth (larger = farther). yaw 90 degrees = seen from the front."""
    c, s, ce, se = np.cos(yaw), np.sin(yaw), np.cos(elevation), np.sin(elevation)
    right = points[..., 0] * c + points[..., 1] * s
    depth = -points[..., 0] * s + points[..., 1] * c
    return np.stack([right, points[..., 2] * ce + depth * se], -1), depth


def head(xy):
    """Centre and radius (m) of the head circle from the projected neck (12) and head (15) joints."""
    axis = xy[15] - xy[12]
    axis = axis / np.linalg.norm(axis)
    return xy[15] + 0.09 * axis, 0.105


def skeleton(ax, xy, depth, place, scale, bone, joint_size, lw, fade=True, fill=TILE):
    span = np.ptp(depth) or 1.0
    for j in sorted(range(1, 22), key=lambda j: -(depth[j] + depth[PARENTS[j]])):
        far = ((depth[j] + depth[PARENTS[j]]) / 2 - depth.min()) / span if fade else 0
        colour = matplotlib.colors.to_hex(
            (1 - 0.45 * far) * np.array(matplotlib.colors.to_rgb(bone)) + 0.45 * far
        )
        a, b = place(xy[PARENTS[j]]), place(xy[j])
        ax.plot(
            [a[0], b[0]],
            [a[1], b[1]],
            color=colour,
            lw=lw,
            solid_capstyle="round",
            zorder=2,
        )
    centre, radius = head(xy)
    ax.add_patch(
        Circle(place(centre), radius * scale, fc=fill, ec=bone, lw=lw, zorder=2.5)
    )
    if joint_size:
        p = np.array([place(q) for q in xy])
        ax.plot(
            p[:, 0],
            p[:, 1],
            "o",
            ms=joint_size,
            mfc=WHITE,
            mec=bone,
            mew=0.45,
            zorder=3,
        )


def person(ax, xy, depth, place, scale, near="#454545", far="#a3a3a3"):
    """Filled pictogram of a person: limbs of real thickness (m), far side lighter."""
    chains = [
        ([0, 3, 6, 9, 12], 0.22, None),
        ([16, 18, 20], 0.075, 16),
        ([17, 19, 21], 0.075, 17),
        ([1, 4, 7, 10], 0.105, 1),
        ([2, 5, 8, 11], 0.105, 2),
    ]
    for joints_, width, key in chains:
        behind = key is not None and depth[key] > depth[0] + 0.02
        p = np.array([place(xy[j]) for j in joints_])
        ax.plot(
            p[:, 0],
            p[:, 1],
            color=far if behind else near,
            lw=width * scale * 72,
            solid_capstyle="round",
            solid_joinstyle="round",
            zorder=2.4 if behind else (2.8 if key is None else 3),
        )
    centre, radius = head(xy)
    ax.add_patch(Circle(place(centre), radius * scale, fc=near, ec="none", zorder=3))


def fit(lo, hi, box, align=(0.5, 0.5)):
    """Map the data rectangle lo..hi into box (x, y, w, h) at one scale; returns the mapping and the scale (inch per unit)."""
    x, y, w, h = box
    scale = min(w / (hi[0] - lo[0]), h / (hi[1] - lo[1]))
    ox = x + align[0] * (w - scale * (hi[0] - lo[0]))
    oy = y + align[1] * (h - scale * (hi[1] - lo[1]))
    return (
        lambda p: np.array([ox + scale * (p[0] - lo[0]), oy + scale * (p[1] - lo[1])])
    ), scale


def draw():
    font_manager.findfont("Times New Roman", fallback_to_default=False)
    d = np.load(DATA)
    meta = json.loads(str(d["meta"]))
    basis = facing_frame(d["joints"])
    joints, sites = d["joints"] @ basis.T, d["sites"] @ basis.T
    ground = joints[:, 2].min() - 0.03
    routes, k_sensor = d["routes"], SITES.index(SENSOR)

    W, H = 5.5, 2.5
    M, GAP = 0.02, 0.11  # outer margin, gap that holds an arrow
    widths = [0.60, 0.94, 1.26, 1.28, 0.94]
    assert abs(sum(widths) + 4 * GAP + 2 * M - W) < 1e-9
    lefts = [M + sum(widths[:i]) + i * GAP for i in range(5)]
    LANE = 0.46  # height of the worn-sensor lane under steps 1-4
    top, low = H - M, M + LANE + 0.07  # the camera lane spans low..top
    head_y = top - 0.14
    with plt.rc_context(STYLE):
        fig = plt.figure(figsize=(W, H))
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_xlim(0, W)
        ax.set_ylim(0, H)
        ax.axis("off")
        half = (top - low - 0.07) / 2  # the two stacked tiles of column 2
        tile(ax, lefts[0], low, widths[0], top - low)
        tile(ax, lefts[1], low + half + 0.07, widths[1], half)
        tile(ax, lefts[1], low, widths[1], half)
        tile(ax, lefts[2], low, widths[2], top - low)
        for i in (3, 4):
            tile(ax, lefts[i], M, widths[i], top - M)
        tile(ax, M, M, lefts[2] + widths[2] - M, LANE)
        heading(ax, lefts[0] + 0.05, head_y, 1, "Video")
        heading(ax, lefts[1] + 0.05, head_y, 2, "3D body")
        heading(ax, lefts[1] + 0.05, low + half - 0.14, 3, "Point tracks")
        heading(ax, lefts[2] + 0.05, head_y, 4, "Candidates")
        heading(ax, lefts[3] + 0.05, head_y, 5, "Router")
        heading(ax, lefts[4] + 0.05, head_y, 6, "Virtual IMU")
        mid = (low + top) / 2
        body_y, track_y = low + 1.5 * half + 0.07, low + 0.5 * half
        for y in (body_y, track_y):
            arrow(ax, lefts[0] + widths[0] + 0.012, y, lefts[1] - 0.012, y)
            arrow(ax, lefts[1] + widths[1] + 0.012, y, lefts[2] - 0.012, y)
        arrow(ax, lefts[2] + widths[2] + 0.012, mid, lefts[3] - 0.012, mid)
        arrow(ax, lefts[3] + widths[3] + 0.012, mid, lefts[4] - 0.012, mid)

        # ---- 1 video: the body seen from one fixed viewpoint, three frames
        x0, w0 = lefts[0], widths[0]
        frame_w = w0 - 0.12
        frame_h = frame_w * 0.74
        strip_top, strip_low = head_y - 0.15, low + 0.34
        gap = (strip_top - strip_low - 3 * frame_h) / 2
        xy, depth = project(joints, np.radians(62), np.radians(5))
        tall = xy[:, 1].max() + 0.30 - ground
        centre = xy[:, 0].mean()
        lo, hi = (
            np.array([centre - tall / 0.74 / 2, ground - 0.06]),
            np.array([centre + tall / 0.74 / 2, ground - 0.06 + tall]),
        )
        for n in range(3):
            fx, fy = x0 + 0.06, strip_top - (n + 1) * frame_h - n * gap
            ax.add_patch(
                Rectangle(
                    (fx, fy), frame_w, frame_h, fc=WHITE, ec=FAINT, lw=0.6, zorder=1
                )
            )
            place, scale = fit(lo, hi, (fx, fy, frame_w, frame_h), align=(0.5, 0))
            ax.add_patch(
                Rectangle(
                    (fx, fy),
                    frame_w,
                    place(np.array([0, ground]))[1] - fy,
                    fc="#ececea",
                    ec="none",
                    zorder=1.2,
                )
            )
            person(ax, xy, depth, place, scale)
            ax.text(
                fx + 0.03,
                fy + frame_h - 0.025,
                f"$t_{n + 1}$",
                ha="left",
                va="top",
                fontsize=6.5,
                color=MUTED,
            )
        ax.text(
            x0 + w0 / 2,
            low + 0.21,
            "1–4 fixed",
            ha="center",
            va="center",
            color=INK,
            fontsize=7.5,
        )
        ax.text(
            x0 + w0 / 2,
            low + 0.09,
            "cameras",
            ha="center",
            va="center",
            color=INK,
            fontsize=7.5,
        )

        # ---- 2 3D body
        x1, w1 = lefts[1], widths[1]
        YAW, ELEV = np.radians(58), np.radians(12)
        xy, depth = project(joints, YAW, ELEV)
        sxy, _ = project(sites, YAW, ELEV)
        f0, f1 = joints[:, 0].min() - 0.12, joints[:, 0].max() + 0.12
        l0, l1 = joints[:, 1].min() - 0.10, joints[:, 1].max() + 0.10
        floor_xy, _ = project(
            np.array(
                [[f0, l0, ground], [f1, l0, ground], [f1, l1, ground], [f0, l1, ground]]
            ),
            YAW,
            ELEV,
        )
        both = np.concatenate([xy, floor_xy])
        lo, hi = both.min(0) - [0.02, 0.01], both.max(0) + [0.02, 0.22]
        pic_w = 0.36
        box = (x1 + 0.05, low + half + 0.07 + 0.05, pic_w, half - 0.30)
        place, scale = fit(lo, hi, box)
        ax.add_patch(
            Polygon(
                [place(q) for q in floor_xy],
                closed=True,
                fc="#e0e0dc",
                ec="none",
                zorder=1,
            )
        )
        skeleton(ax, xy, depth, place, scale, "#3c3c3c", 1.5, 0.9)
        tx = x1 + 0.05 + pic_w + (w1 - 0.10 - pic_w) / 2
        ax.text(
            tx,
            body_y + 0.05,
            "GVHMR",
            ha="center",
            va="center",
            color=MUTED,
            fontsize=7,
        )
        ax.text(
            tx,
            body_y - 0.10,
            r"$\mathbf{p}_j(t)$",
            ha="center",
            va="center",
            fontsize=8,
        )
        ax.text(tx, body_y - 0.25, r"$R_j(t)$", ha="center", va="center", fontsize=8)

        # ---- 3 point tracks: a patch at each of the 15 sites, in the camera image
        fxy, fdepth = project(joints, np.radians(62), np.radians(5))
        fsxy, _ = project(sites, np.radians(62), np.radians(5))
        fy0, fh = low + 0.05, half - 0.30
        fx0 = x1 + 0.05
        lo = np.array(
            [
                fxy[:, 0].mean()
                - 0.5 * (pic_w / fh) * (fxy[:, 1].max() + 0.30 - ground),
                ground - 0.06,
            ]
        )
        hi = np.array(
            [
                fxy[:, 0].mean()
                + 0.5 * (pic_w / fh) * (fxy[:, 1].max() + 0.30 - ground),
                fxy[:, 1].max() + 0.24,
            ]
        )
        ax.add_patch(
            Rectangle((fx0, fy0), pic_w, fh, fc=WHITE, ec=FAINT, lw=0.6, zorder=1)
        )
        place, scale = fit(lo, hi, (fx0, fy0, pic_w, fh), align=(0.5, 0))
        ax.add_patch(
            Rectangle(
                (fx0, fy0),
                pic_w,
                place(np.array([0, ground]))[1] - fy0,
                fc="#ececea",
                ec="none",
                zorder=1.2,
            )
        )
        person(ax, fxy, fdepth, place, scale, near="#b9b9b9", far="#d6d6d6")
        p = np.array([place(q) for q in fsxy])
        ax.plot(p[:, 0], p[:, 1], "s", ms=3.3, mfc="none", mec=INK, mew=0.6, zorder=4)
        ax.text(
            tx,
            track_y + 0.05,
            "AllTracker",
            ha="center",
            va="center",
            color=MUTED,
            fontsize=7,
        )
        ax.text(
            tx,
            track_y - 0.10,
            "15 patches",
            ha="center",
            va="center",
            color=MUTED,
            fontsize=7,
        )
        ax.text(
            tx,
            track_y - 0.25,
            r"$\mathbf{u}_s(t)$",
            ha="center",
            va="center",
            fontsize=8,
        )

        # ---- 4 candidates: four virtual signals of sensor s, and the worn signal below them in the lane
        x2, w2 = lefts[2], widths[2]
        t = d["t"]
        waves = [d["wave_" + q] for q in PATHS]
        worn = d["wave_worn"]
        span = max(np.abs(np.r_[np.concatenate(waves), worn]).max(), 1e-9)
        wx0, ww = x2 + 0.09, w2 - 0.18
        ax.text(
            x2 + w2 - 0.08,
            head_y - 0.004,
            "sensor $s$",
            ha="right",
            va="center",
            fontsize=7,
            color=MUTED,
        )
        rows_top, rows_low = head_y - 0.17, low + 0.04
        row_h = (rows_top - rows_low) / 4
        wave_h = row_h - 0.16
        for k, (name, colour, s) in enumerate(zip(NAMES, COLOURS, waves)):
            y1 = rows_top - k * row_h
            ax.add_patch(
                Rectangle(
                    (wx0 - 0.03, y1 - 0.105),
                    0.075,
                    0.075,
                    fc=colour,
                    ec="none",
                    zorder=3,
                )
            )
            ax.text(
                wx0 + 0.075,
                y1 - 0.07,
                name,
                ha="left",
                va="center",
                fontsize=7,
                color=INK,
            )
            yc = y1 - 0.15 - wave_h / 2
            ax.plot([wx0, wx0 + ww], [yc, yc], color="#dedede", lw=0.5, zorder=1)
            ax.plot(
                wx0 + ww * t / t[-1],
                yc + 0.5 * wave_h * s / span,
                color=colour,
                lw=0.75,
                zorder=3,
                solid_joinstyle="round",
            )
        ly = M + LANE / 2
        ax.plot([wx0, wx0 + ww], [ly, ly], color="#dedede", lw=0.5, zorder=1)
        ax.plot(
            wx0 + ww * t / t[-1],
            ly + 0.5 * wave_h * worn / span,
            color=INK,
            lw=0.75,
            zorder=3,
            solid_joinstyle="round",
        )
        bar = ww * 5 / t[-1]  # 5 s
        ax.plot(
            [wx0 + ww - bar, wx0 + ww], [M + 0.055] * 2, color=MUTED, lw=0.8, zorder=4
        )
        ax.text(
            wx0 + ww - bar - 0.025,
            M + 0.055,
            "5 s",
            ha="right",
            va="center",
            fontsize=6.5,
            color=MUTED,
        )

        # ---- worn-sensor lane
        ax.plot(
            M + 0.12, ly + 0.075, "s", ms=3.5, mfc=INK, mec=WHITE, mew=0.4, zorder=4
        )
        ax.text(
            M + 0.20,
            ly + 0.071,
            "Worn IMU",
            ha="left",
            va="center",
            fontsize=8.5,
            fontweight="bold",
            color=INK,
        )
        ax.text(
            M + 0.20,
            ly - 0.085,
            "15 sensors, 128 Hz, same clock",
            ha="left",
            va="center",
            color=MUTED,
            fontsize=7,
        )
        arrow(ax, lefts[2] + widths[2] + 0.012, ly, lefts[3] + 0.055, ly)

        # ---- 5 router: predicted error of each candidate against the 3D body, the smallest wins
        x3, w3 = lefts[3], widths[3]
        cx = x3 + w3 / 2
        ax.text(
            cx,
            head_y - 0.22,
            r"22 video-only inputs  $\mathbf{x}_s$",
            ha="center",
            va="center",
            fontsize=7.5,
            color=INK,
        )
        pred = d["predicted"]
        chart_top, chart_low = head_y - 0.38, head_y - 0.92
        lo_v, hi_v = min(pred.min(), 0) - 0.03, max(pred.max(), 0) + 0.03
        to_y = lambda v: (
            chart_low + (v - lo_v) / (hi_v - lo_v) * (chart_top - chart_low)
        )
        bx0, step, bw = x3 + 0.44, 0.205, 0.13
        ax.plot(
            [bx0 - 0.13, bx0 + 3 * step + 0.13],
            [to_y(0)] * 2,
            color=MUTED,
            lw=0.6,
            zorder=2,
        )
        ax.text(
            bx0 - 0.16, to_y(0), "0", ha="right", va="center", fontsize=6.5, color=MUTED
        )
        ax.text(
            x3 + 0.07,
            chart_top - 0.02,
            r"$\hat{d}_k(\mathbf{x}_s)$",
            ha="left",
            va="center",
            fontsize=8,
            color=INK,
        )
        for k, (v, colour) in enumerate(zip(pred, COLOURS)):
            bxc = bx0 + k * step
            if abs(v) < 0.012:  # no visible bar: a flat mark on the zero line
                ax.plot(
                    [bxc - bw / 2, bxc + bw / 2],
                    [to_y(0)] * 2,
                    color=colour,
                    lw=2.2,
                    solid_capstyle="butt",
                    zorder=3,
                )
            else:
                ax.add_patch(
                    Rectangle(
                        (bxc - bw / 2, min(to_y(0), to_y(v))),
                        bw,
                        abs(to_y(v) - to_y(0)),
                        fc=colour,
                        ec="none",
                        zorder=3,
                    )
                )
        kx = bx0 + int(pred.argmin()) * step  # the smallest prediction is the choice
        ky = min(to_y(pred.min()), to_y(0)) - 0.055
        ax.plot(kx, ky, marker="^", ms=3.4, mfc=INK, mec="none", zorder=4)
        ax.text(
            kx - 0.05,
            ky - 0.012,
            r"$k^{\star}_s$",
            ha="right",
            va="center",
            fontsize=8,
            color=INK,
        )
        my = chart_low - 0.22
        ax.text(
            cx,
            my,
            r"$\hat{d}_k(\mathbf{x})\approx\mathbb{E}[\,L_k-L_{\mathrm{body}}\mid\mathbf{x}\,]$",
            ha="center",
            va="center",
            fontsize=8,
        )
        ax.text(
            cx,
            my - 0.15,
            "boosted trees",
            ha="center",
            va="center",
            fontsize=7,
            color=MUTED,
        )
        ax.text(
            cx,
            my - 0.33,
            r"$k^{\star}_s=\arg\min_k\ \hat{d}_k(\mathbf{x}_s)$",
            ha="center",
            va="center",
            fontsize=8,
        )
        inset_h = LANE + 0.10
        tile(ax, x3 + 0.05, M + 0.05, w3 - 0.10, inset_h, colour=INSET, z=0.5)
        iy = M + 0.05 + inset_h / 2
        ax.text(
            cx,
            iy + 0.155,
            r"$L_k$ = waveform + size error",
            ha="center",
            va="center",
            fontsize=7.5,
            color=INK,
        )
        ax.text(
            cx,
            iy + 0.01,
            "against the worn IMU,",
            ha="center",
            va="center",
            fontsize=7,
            color=MUTED,
        )
        ax.text(
            cx,
            iy - 0.135,
            "other 33 people",
            ha="center",
            va="center",
            fontsize=7,
            color=MUTED,
        )

        # ---- 6 virtual IMU: every sensor takes its chosen candidate
        x4, w4 = lefts[4], widths[4]
        YAW2, ELEV2 = np.radians(72), np.radians(10)
        xy, depth = project(joints, YAW2, ELEV2)
        sxy, _ = project(sites, YAW2, ELEV2)
        floor_xy, _ = project(
            np.array(
                [[f0, l0, ground], [f1, l0, ground], [f1, l1, ground], [f0, l1, ground]]
            ),
            YAW2,
            ELEV2,
        )
        both = np.concatenate([xy, floor_xy])
        lo, hi = both.min(0) - [0.04, 0.01], both.max(0) + [0.04, 0.22]
        cap = M + 0.66
        place, scale = fit(
            lo, hi, (x4 + 0.05, cap + 0.02, w4 - 0.10, head_y - 0.13 - cap - 0.02)
        )
        ax.add_patch(
            Polygon(
                [place(q) for q in floor_xy],
                closed=True,
                fc="#e0e0dc",
                ec="none",
                zorder=1,
            )
        )
        skeleton(ax, xy, depth, place, scale, "#b0b0b0", 0, 1.0, fade=False)
        p = np.array([place(q) for q in sxy])
        for k in range(4):
            here = routes == k
            ax.plot(
                p[here, 0],
                p[here, 1],
                "s",
                ms=4.6,
                mfc=COLOURS[k],
                mec=WHITE,
                mew=0.5,
                zorder=4,
            )
        ax.plot(*p[k_sensor], "o", ms=9.5, mfc="none", mec=INK, mew=0.7, zorder=5)
        others = np.delete(p, k_sensor, 0)
        offsets = [
            (0.13, 0),
            (-0.13, 0),
            (0, -0.14),
            (0, 0.14),
            (0.11, -0.11),
            (-0.11, -0.11),
        ]
        off = np.array(
            max(
                offsets,
                key=lambda g: np.linalg.norm(others - (p[k_sensor] + g), axis=1).min(),
            )
        )  # the freest place for the label
        ax.text(
            *(p[k_sensor] + off),
            "$s$",
            ha="center",
            va="center",
            fontsize=8.5,
            color=INK,
        )
        ax.text(
            x4 + w4 / 2,
            M + 0.56,
            "candidate $k^{\\star}_s$",
            ha="center",
            va="center",
            fontsize=7.5,
            color=INK,
        )
        ax.text(
            x4 + w4 / 2,
            M + 0.42,
            "at each sensor $s$",
            ha="center",
            va="center",
            fontsize=7.5,
            color=INK,
        )
        counts = np.bincount(routes, minlength=4)
        bx, bwid, by, bh = (
            x4 + 0.09,
            w4 - 0.18,
            M + 0.19,
            0.10,
        )  # this clip's 15 sensors, one stacked bar
        edge = bx
        for k in range(4):
            seg = bwid * counts[k] / counts.sum()
            if seg > 0:
                ax.add_patch(
                    Rectangle(
                        (edge, by),
                        max(seg - 0.012, 0.004),
                        bh,
                        fc=COLOURS[k],
                        ec="none",
                        zorder=3,
                    )
                )
            edge += seg
        ax.text(
            x4 + w4 / 2,
            M + 0.095,
            "sensors per candidate",
            ha="center",
            va="center",
            fontsize=6.5,
            color=MUTED,
        )
        OUT.mkdir(exist_ok=True)
        for suffix in ("png", "pdf"):
            fig.savefig(OUT / f"fig_pipeline_router.{suffix}")
        plt.close(fig)
    print(
        f"Drawn: clip {meta['clip_id']}, sensor shares {meta['clip_shares']} (all eyes-closed clips {meta['eyes_closed_shares']}), "
        f"predicted minus 3D body {meta['predicted_minus_body']}, {meta['people']} people, {meta['cases']} cases"
    )


if __name__ == "__main__":
    if "draw" not in sys.argv[1:]:
        build()
    draw()
