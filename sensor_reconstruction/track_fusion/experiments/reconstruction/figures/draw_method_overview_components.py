"""Drawing half of prepare_method_overview_components.py: one function per component, one PNG per component. See prepare_method_overview_components.py."""

from study_paths import FIGURE_OUTPUT

from pathlib import Path
import json
import os

import matplotlib

matplotlib.use("Agg")
from matplotlib import font_manager
from matplotlib.patches import (
    Arc,
    Circle,
    FancyArrowPatch,
    FancyBboxPatch,
    Polygon,
    Rectangle,
)
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
WORK = FIGURE_OUTPUT / "overview_components"
DATA = WORK / "overview_icons_data.npz"
ICONS = WORK / "icons"
PATHS = ["body", "tracks", "frozen", "tilt"]
SIGNALS = ["Accelerometer", "Gyroscope"]
SHORT = {"Accelerometer": "acc", "Gyroscope": "gyro"}
SENSOR = "6360"

# ---- one visual system for every component
COLOURS = [
    "#8c8c8c",
    "#257de0",
    "#f47230",
    "#00b894",
]  # candidates 1-4, the colours of the result figures
INK, MUTED, FAINT, HAIR, TILE, WHITE = (
    "#191919",
    "#666666",
    "#b5b5b5",
    "#dedede",
    "#f2f2ef",
    "#ffffff",
)
CLAY = (0.80, 0.80, 0.78)  # body mesh
SHADE = "#d9d9d5"  # flat body silhouette behind annotations
PERSON = "#4d4d4d"  # a person as the camera sees them
LINE = 0.75  # signal line width (points)
INCH_PER_M = 0.56  # every body picture uses this scale: a 1.7 m person is 0.95 in tall
PT = 1 / 72
DPI = 1200  # PNG resolution at print size (the SVG is the vector master)
STYLE = {
    "font.family": "Times New Roman",
    "mathtext.fontset": "stix",
    "font.size": 8,
    "svg.fonttype": "path",
    "savefig.dpi": 1200,
    "lines.solid_capstyle": "round",
    "lines.solid_joinstyle": "round",
}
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
MADE = []


def canvas(w, h):
    """A figure of w x h inches whose single axes is measured in inches."""
    fig = plt.figure(figsize=(w, h))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.axis("off")
    return fig, ax


def save(fig, name):
    if os.getenv("VIRTUAL_IMU_VECTOR_ICONS") == "1":
        # Optional editable components used by the older vector layout.
        fig.savefig(ICONS / f"{name}.svg", transparent=True)
    fig.savefig(ICONS / f"{name}.png", transparent=True, dpi=DPI)
    w, h = fig.get_size_inches()
    MADE.append((name, round(float(w), 3), round(float(h), 3)))
    plt.close(fig)


def arrow(ax, a, b, colour=INK, lw=0.8, size=5, style="-|>", z=6, **kw):
    ax.add_patch(
        FancyArrowPatch(
            a,
            b,
            arrowstyle=style,
            mutation_scale=size,
            lw=lw,
            color=colour,
            shrinkA=0,
            shrinkB=0,
            zorder=z,
            **kw,
        )
    )


def body_frame(joints):
    """Unit vectors (forward, left, up) of the standing body. Left = right hip -> left hip."""
    left = joints[1] - joints[2]
    left[2] = 0
    left /= np.linalg.norm(left)
    up = np.array([0.0, 0.0, 1.0])
    return np.cross(left, up), left, up


def camera(forward, left, up, yaw, elevation):
    """Screen axes (right, up) of a viewer standing in front of the person, turned by yaw to the person's left."""
    yaw, elevation = np.radians(yaw), np.radians(elevation)
    flat = np.cos(yaw) * forward + np.sin(yaw) * left
    view = np.cos(elevation) * flat + np.sin(elevation) * up
    right = np.cross(up, view)
    right /= np.linalg.norm(right)
    return right, np.cross(view, right)


def render(
    verts,
    faces,
    right,
    up,
    ppm,
    colour=CLAY,
    flat=None,
    ss=3,
    pad=0.03,
    light=(-0.45, 0.55, 0.70),
):
    """Orthographic z-buffer picture of the mesh. Returns RGBA (rows top to bottom) and its extent in metres along (right, up).

    flat: one colour for the whole silhouette (no shading). ppm: final pixels per metre."""
    view = np.cross(right, up)
    x, y, z = verts @ right, verts @ up, verts @ view
    x0, x1, y0, y1 = x.min() - pad, x.max() + pad, y.min() - pad, y.max() + pad
    W, H = int(np.ceil((x1 - x0) * ppm)) * ss, int(np.ceil((y1 - y0) * ppm)) * ss
    px, py = (x - x0) * ppm * ss, (y1 - y) * ppm * ss
    tri = verts[faces]
    fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    vn = np.zeros_like(verts, dtype=float)
    for i in range(3):
        np.add.at(vn, faces[:, i], fn)
    vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)
    nv = np.stack([vn @ right, vn @ up, vn @ view], 1)
    zbuf = np.full((H, W), -np.inf)
    nbuf = np.zeros((H, W, 3))
    for f in np.flatnonzero(fn @ view > 0):
        i = faces[f]
        xa, xb, xc = px[i]
        ya, yb, yc = py[i]
        c0, c1 = max(int(min(xa, xb, xc)), 0), min(int(max(xa, xb, xc)) + 1, W - 1)
        r0, r1 = max(int(min(ya, yb, yc)), 0), min(int(max(ya, yb, yc)) + 1, H - 1)
        den = (yb - yc) * (xa - xc) + (xc - xb) * (ya - yc)
        if c1 < c0 or r1 < r0 or abs(den) < 1e-12:
            continue
        X, Y = np.meshgrid(np.arange(c0, c1 + 1) + 0.5, np.arange(r0, r1 + 1) + 0.5)
        l0 = ((yb - yc) * (X - xc) + (xc - xb) * (Y - yc)) / den
        l1 = ((yc - ya) * (X - xc) + (xa - xc) * (Y - yc)) / den
        l2 = 1 - l0 - l1
        zz = l0 * z[i[0]] + l1 * z[i[1]] + l2 * z[i[2]]
        sub = zbuf[r0 : r1 + 1, c0 : c1 + 1]
        hit = (l0 >= -1e-6) & (l1 >= -1e-6) & (l2 >= -1e-6) & (zz > sub)
        if hit.any():
            sub[hit] = zz[hit]
            nbuf[r0 : r1 + 1, c0 : c1 + 1][hit] = (
                l0[..., None] * nv[i[0]]
                + l1[..., None] * nv[i[1]]
                + l2[..., None] * nv[i[2]]
            )[hit]
    mask = np.isfinite(zbuf)
    rgb = np.zeros((H, W, 3))
    if flat is None:
        n = nbuf / np.maximum(np.linalg.norm(nbuf, axis=2, keepdims=True), 1e-12)
        L = np.array(light) / np.linalg.norm(light)
        shade = 0.50 + 0.50 * np.clip(n @ L, 0, 1)
        rim = 1 - 0.34 * (1 - np.clip(n[..., 2], 0, 1)) ** 2.2
        rgb[mask] = (np.array(colour) * (shade * rim)[..., None])[mask]
    else:
        rgb[mask] = matplotlib.colors.to_rgb(flat)
    rgba = np.dstack([rgb, mask.astype(float)])
    rgba[..., :3] *= rgba[..., 3:]  # premultiply, average the blocks, divide again
    rgba = rgba.reshape(H // ss, ss, W // ss, ss, 4).mean((1, 3))
    rgba[..., :3] /= np.maximum(rgba[..., 3:], 1e-9)
    return np.clip(rgba, 0, 1), (x0, x1, y0, y1)


POSE_2D = [
    5,
    6,
    7,
    8,
    9,
    10,
    11,
    12,
    13,
    14,
    15,
    16,
]  # RTMW landmarks: shoulders, elbows, wrists, hips, knees, ankles
POSE_3D = [
    16,
    17,
    18,
    19,
    20,
    21,
    1,
    2,
    4,
    5,
    7,
    8,
]  # the same points on the SMPL-X body


def fit_camera(joints, xy, size):
    """Pinhole camera that puts the 3D joints of the frame on its image landmarks (drawing only: the method itself uses
    the weak-perspective axes). The focal length is searched; returns project(points) -> pixels and the fit error in pixels."""
    import cv2

    obj = np.vstack([joints[POSE_3D], joints[[15, 10, 11]]]).astype(
        np.float64
    )  # + head centre, left and right toe base
    img = np.vstack(
        [xy[POSE_2D], np.nanmean(xy[[3, 4]], 0)[None], xy[[17, 20]]]
    ).astype(np.float64)  # + mid-ear, left and right big toe
    ok = np.isfinite(img).all(1)
    best = None
    for f in np.geomspace(700, 9000, 40):
        K = np.array([[f, 0, size[0] / 2], [0, f, size[1] / 2], [0, 0, 1.0]])
        good, r, t = cv2.solvePnP(obj[ok], img[ok], K, None, flags=cv2.SOLVEPNP_SQPNP)
        if not good:
            continue
        good, r, t = cv2.solvePnP(
            obj[ok], img[ok], K, None, r, t, True, cv2.SOLVEPNP_ITERATIVE
        )
        p = cv2.projectPoints(obj[ok], r, t, K, None)[0][:, 0]
        e = float(np.sqrt(((p - img[ok]) ** 2).sum(1).mean()))
        if t[2, 0] > 0 and (best is None or e < best[0]):
            best = (e, r, t, K)
    e, r, t, K = best
    return (
        lambda pts: cv2.projectPoints(
            np.asarray(pts, np.float64).reshape(-1, 3), r, t, K, None
        )[0][:, 0]
    ), e


def silhouette(points, faces, window, res, colour, ss=4):
    """Flat picture of the mesh from its projected vertices. window = (x0, y0, width, height) in the units of `points`
    (y downwards), res = output pixels per unit. Returns RGBA."""
    import cv2

    x0, y0, w, h = window
    W, H = int(round(w * res)) * ss, int(round(h * res)) * ss
    pts = np.round((points - [x0, y0]) * res * ss * 16).astype(np.int32)
    mask = np.zeros((H, W), np.uint8)
    for tri in pts[faces]:
        cv2.fillConvexPoly(mask, tri, 255, lineType=cv2.LINE_8, shift=4)
    alpha = mask.reshape(H // ss, ss, W // ss, ss).mean((1, 3)) / 255
    return np.dstack(
        [np.broadcast_to(matplotlib.colors.to_rgb(colour), alpha.shape + (3,)), alpha]
    )


def profile(verts, faces, right, up, res, colour, pad=0.02):
    """Flat orthographic silhouette along (right, up). Returns RGBA and its extent (x0, x1, y0, y1) in metres."""
    x, y = verts @ right, verts @ up
    x0, x1, y0, y1 = x.min() - pad, x.max() + pad, y.min() - pad, y.max() + pad
    img = silhouette(
        np.stack([x, -y], 1), faces, (x0, -y1, x1 - x0, y1 - y0), res, colour
    )
    return img, (x0, x1, y0, y1)


def body_canvas(extent, scale=INCH_PER_M, margin=0.02):
    """Figure whose axes is in metres along (right, up), drawn at `scale` inches per metre."""
    x0, x1, y0, y1 = extent
    m = margin / scale
    fig = plt.figure(
        figsize=((x1 - x0) * scale + 2 * margin, (y1 - y0) * scale + 2 * margin)
    )
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(x0 - m, x1 + m)
    ax.set_ylim(y0 - m, y1 + m)
    ax.axis("off")
    return fig, ax


def square(ax, xy, side, **kw):
    ax.add_patch(Rectangle((xy[0] - side / 2, xy[1] - side / 2), side, side, **kw))


def spread(points, least, rounds=60):
    """Push markers apart until no two centres are closer than `least` (keeps the map readable where sites overlap in the view)."""
    q = points.copy()
    for _ in range(rounds):
        moved = False
        for i in range(len(q)):
            for j in range(i):
                d = q[i] - q[j]
                n = np.linalg.norm(d)
                if n < least:
                    step = (
                        (least - n) / 2 * (d / n if n > 1e-9 else np.array([1.0, 0.0]))
                    )
                    q[i] += step
                    q[j] -= step
                    moved = True
        if not moved:
            break
    return q


def cameras(d, meta):
    """A pinhole camera for every view, fitted to its landmarks, for drawing the person as that camera sees them."""
    J = d["joints"].astype(np.float64)
    out = []
    for i in range(len(meta["cameras"])):
        project, error = fit_camera(J, d[f"view{i}_xy"], d[f"view{i}_size"])
        out.append((project, error))
    return out


def video_views(d, meta, cams):
    """1  The person as each camera sees them: the reconstructed body through a camera fitted to that view's landmarks,
    in a 4:3 window around the person (no participant image)."""
    W, Hh = 0.56, 0.42
    for n, (project, _) in enumerate(cams):
        p = project(d["verts"])
        lo, hi = p.min(0), p.max(0)
        h = (hi[1] - lo[1]) / 0.84  # the person fills 84 % of the window height
        w = h * W / Hh
        x0, y0 = (lo[0] + hi[0]) / 2 - w / 2, lo[1] - 0.09 * h
        img = silhouette(p, d["faces"], (x0, y0, w, h), 520 / w, PERSON)
        fig, ax = canvas(W, Hh)
        ax.add_patch(Rectangle((0, 0), W, Hh, fc="#f1f1ee", ec="none", zorder=0))
        ax.imshow(img, extent=(0, W, 0, Hh), zorder=3, interpolation="antialiased")
        ax.add_patch(
            Rectangle(
                (0, 0), W, Hh, fc="none", ec=MUTED, lw=0.7, zorder=5, clip_on=False
            )
        )
        ax.set_xlim(-0.008, W + 0.008)
        ax.set_ylim(-0.008, Hh + 0.008)
        save(fig, f"1_video_view_{'abc'[n]}")


def camera_glyph():
    fig, ax = canvas(0.26, 0.18)
    ax.add_patch(
        FancyBboxPatch(
            (0.03, 0.04),
            0.13,
            0.10,
            boxstyle="round,pad=0,rounding_size=.018",
            fc=INK,
            ec="none",
        )
    )
    ax.add_patch(
        Polygon(
            [(0.165, 0.09), (0.235, 0.135), (0.235, 0.045)],
            closed=True,
            fc=INK,
            ec="none",
        )
    )
    save(fig, "1_camera_glyph")


def main_view(d):
    f, l, u = body_frame(d["joints"].astype(float))
    return camera(f, l, u, 24, 7)


def body_mesh(d, meta):
    """2  Human mesh recovery: the SMPL-X body of the middle frame with the 15 virtual sensor sites."""
    right, up = main_view(d)
    img, ext = render(d["verts"], d["faces"], right, up, 1700)
    fig, ax = body_canvas(ext)
    ax.imshow(img, extent=ext, zorder=2, interpolation="antialiased")
    p = np.stack([d["sites"] @ right, d["sites"] @ up], 1)
    side = 2.7 * PT / INCH_PER_M
    for q in p:
        square(ax, q, side, fc=WHITE, ec=INK, lw=0.55, zorder=5)
    save(fig, "2_body_mesh")


def virtual_imu_map(d, meta):
    """6  Virtual IMU: every sensor takes the routed candidate. Left half = accelerometer, right half = gyroscope."""
    right, up = main_view(d)
    img, ext = render(
        d["verts"], d["faces"], right, up, 1700, colour=(0.90, 0.90, 0.885)
    )
    fig, ax = body_canvas(ext)
    ax.imshow(img, extent=ext, zorder=2, interpolation="antialiased")
    side = 3.7 * PT / INCH_PER_M
    p = spread(np.stack([d["sites"] @ right, d["sites"] @ up], 1), 1.10 * side)
    for q, a, g in zip(p, d["choice_Accelerometer"], d["choice_Gyroscope"]):
        ax.add_patch(
            Rectangle(
                (q[0] - side / 2, q[1] - side / 2),
                side / 2,
                side,
                fc=COLOURS[a],
                ec="none",
                zorder=5,
            )
        )
        ax.add_patch(
            Rectangle(
                (q[0], q[1] - side / 2),
                side / 2,
                side,
                fc=COLOURS[g],
                ec="none",
                zorder=5,
            )
        )
        square(ax, q, side, fc="none", ec=WHITE, lw=0.45, zorder=6)
    save(fig, "6_virtual_imu_map")


def point_tracking(d, meta, cams, view):
    """3  Dense point tracking: the square crop the tracker reads, the tracked region at every sensor site (real position and size),
    and the trajectory of the lumbar region. The points inside a region are schematic."""
    project, _ = cams[view]
    x0, y0, width = d[f"view{view}_crop"]
    S = 0.92
    res = 640 / width
    fig, ax = canvas(S, S)
    to_in = lambda q: np.array([(q[0] - x0) / width * S, S - (q[1] - y0) / width * S])
    ax.add_patch(Rectangle((0, 0), S, S, fc="#f6f6f3", ec="none", zorder=0))
    ax.imshow(
        silhouette(
            project(d["verts"]), d["faces"], (x0, y0, width, width), res, "#cfcfca"
        ),
        extent=(0, S, 0, S),
        zorder=2,
        interpolation="antialiased",
    )
    rng = np.random.default_rng(5)
    k_lumbar = meta["sites"].index(SENSOR)
    order = [k for k in range(len(meta["sites"])) if k != k_lumbar] + [k_lumbar]
    for k in order:
        o, u, r, half = (
            d[f"view{view}_origin"][k],
            d[f"view{view}_unit"][k],
            d[f"view{view}_radius"][k],
            d[f"view{view}_length"][k],
        )
        if not np.isfinite(o).all():
            continue
        a, b = to_in(o - u * half), to_in(o + u * half)
        rr = r / width * S
        main = k == k_lumbar
        colour = INK if main else MUTED
        ax.plot(
            [a[0], b[0]],
            [a[1], b[1]],
            color=WHITE,
            lw=2 * rr * 72,
            solid_capstyle="round",
            zorder=3 + main,
            alpha=0.55,
        )
        outline(ax, a, b, rr, colour, 0.7 if main else 0.45, z=4 + main)
        n = 6 if main else 3
        t, s = rng.uniform(-0.9, 0.9, n), rng.uniform(-0.6, 0.6, n)
        axis = (b - a) / max(np.linalg.norm(b - a), 1e-9)
        normal = np.array([-axis[1], axis[0]])
        pts = (a + b) / 2 + np.outer(t, (b - a) / 2) + np.outer(s * rr, normal)
        ax.plot(
            pts[:, 0],
            pts[:, 1],
            "o",
            ms=1.25 if main else 0.95,
            mfc=colour,
            mec="none",
            zorder=5 + main,
        )
    ax.add_patch(
        Rectangle((0, 0), S, S, fc="none", ec=MUTED, lw=0.7, zorder=8, clip_on=False)
    )
    ax.set_xlim(-0.008, S + 0.008)
    ax.set_ylim(-0.008, S + 0.008)
    save(fig, "3_point_tracking")

    # the image-plane trajectory of the lumbar region, magnified (0.1-2 Hz, camera motion removed, first and last 1.5 s left out)
    pix = meta["pixels_per_metre"][view]
    path, t = d[f"view{view}_track"], d[f"view{view}_track_t"]
    keep = np.isfinite(path).all(1) & (t > t[0] + 1.5) & (t < t[-1] - 1.5)
    path = path[keep]
    mm = 1000 * (path - path.mean(0)) / pix * [1, -1]
    S = 0.56
    fig, ax = canvas(S, S)
    c, R = np.array([S / 2, S / 2]), S / 2 - 0.015
    span = np.abs(mm).max() * 1.10
    ax.add_patch(Circle(c, R, fc=WHITE, ec=INK, lw=0.7, zorder=1))
    xy_in = c + [0, 0.035] + mm / span * R * 0.74
    ax.plot(xy_in[:, 0], xy_in[:, 1], color=INK, lw=0.45, zorder=3)
    unit = nice(span * 0.6)
    bar = unit / span * R * 0.74
    ax.plot(
        [c[0] - bar / 2, c[0] + bar / 2],
        [c[1] - R * 0.52] * 2,
        color=MUTED,
        lw=0.8,
        zorder=4,
    )
    ax.text(
        c[0],
        c[1] - R * 0.58,
        f"{unit:g} mm",
        ha="center",
        va="top",
        fontsize=5.5,
        color=MUTED,
        zorder=4,
    )
    save(fig, "3_site_trajectory")
    return dict(
        tracking_camera=meta["cameras"][view],
        track_scale_bar_mm=unit,
        track_scale_bar_px=round(unit / 1000 * pix, 3),
        track_rms_mm=float(np.sqrt((mm**2).sum(1).mean())),
        track_rms_px=float(np.sqrt(((path - path.mean(0)) ** 2).sum(1).mean())),
        camera_fit_error_px=[round(e, 1) for _, e in cams],
    )


def outline(ax, a, b, r, colour, lw, z=4):
    """Outline of a capsule (a line a-b with round ends of radius r)."""
    axis = b - a
    n = np.linalg.norm(axis)
    axis = axis / n if n > 1e-9 else np.array([1.0, 0.0])
    ang = np.arctan2(axis[1], axis[0])
    th = np.linspace(-np.pi / 2, np.pi / 2, 24)
    end = np.stack([np.cos(th + ang), np.sin(th + ang)], 1) * r
    loop = np.vstack([b + end, a - end, (b + end)[:1]])
    ax.plot(loop[:, 0], loop[:, 1], color=colour, lw=lw, zorder=z)


def nice(x):
    """Largest of 1, 2, 5 x 10^n that is not above x."""
    e = np.floor(np.log10(x))
    f = x / 10**e
    return (5 if f >= 5 else 2 if f >= 2 else 1) * 10**e


MECH = 0.34  # inches per metre of the four mechanism pictograms


def mechanisms(d, meta):
    """4  One pictogram per candidate: the same body in the same profile view (person faces right).
    Solid body with its joint chain = the body model moves the sensor. Dashed body = pose held static. Rod = inverted pendulum.
    Schematic: the displacement arrows and the lean are far larger than the real ones."""
    f, l, up = body_frame(d["joints"].astype(float))
    right = f
    depth = np.cross(right, up)
    verts, faces, joints = (
        d["verts"].astype(float),
        d["faces"],
        d["joints"].astype(float),
    )
    k = meta["sites"].index(SENSOR)
    proj = lambda p: np.stack([p @ right, p @ up], -1)
    site, J = proj(d["sites"][k]), proj(joints)
    ankle = J[[7, 8]].mean(0)
    side = 3.3 * PT / MECH
    img0, ext0 = profile(verts, faces, right, up, 3200, "#c6c6c1")
    faint, _ = profile(verts, faces, right, up, 3200, "#ecece9")
    frame = (site[0] - 0.40, ext0[1] + 0.05, ext0[2], ext0[3] + 0.04)
    chain = [
        [15, 12, 9, 6, 3, 0],
        [0, 4, 7, 10],
    ]  # head-spine-pelvis and pelvis-knee-ankle-foot (one side, in profile)

    def start(frame=frame):
        return body_canvas(frame, scale=MECH)

    def model(ax):
        ax.imshow(img0, extent=ext0, zorder=1, interpolation="antialiased")
        for c in chain:
            ax.plot(J[c, 0], J[c, 1], color=WHITE, lw=0.7, zorder=3)
        dots = [15, 12, 6, 0, 4, 7]
        ax.plot(J[dots, 0], J[dots, 1], "o", ms=1.5, mfc=WHITE, mec="none", zorder=4)

    # 1 body-model kinematics: the sensor rides on the articulated model
    fig, ax = start()
    model(ax)
    square(ax, site, side, fc=COLOURS[0], ec=WHITE, lw=0.5, zorder=8)
    save(fig, "4_candidate1_mechanism")

    # 2 residual-corrected kinematics: the model still moves the sensor, the tracks add a correction
    fig, ax = start()
    model(ax)
    tip = site + np.array([-0.33, 0.19])
    arrow(ax, site, tip, colour=COLOURS[1], lw=0.9, size=4.2, z=7)
    square(ax, site, side, fc=COLOURS[1], ec=WHITE, lw=0.5, zorder=8)
    save(fig, "4_candidate2_mechanism")

    # 3 track-driven kinematics: the pose is held static, the tracked displacement alone moves the sensor
    fig, ax = start()
    ax.imshow(faint, extent=ext0, zorder=1, interpolation="antialiased")
    mask = img0[..., 3]
    ax.contour(
        np.linspace(ext0[0], ext0[1], mask.shape[1]),
        np.linspace(ext0[3], ext0[2], mask.shape[0]),
        mask,
        levels=[0.5],
        colors=[FAINT],
        linewidths=0.55,
        linestyles=[(0, (2.4, 1.8))],
        zorder=2,
    )
    for dx in (-0.34, 0.34):
        arrow(
            ax, site, site + np.array([dx, 0]), colour=COLOURS[2], lw=0.9, size=4.2, z=5
        )
    square(ax, site, side, fc=COLOURS[2], ec=WHITE, lw=0.5, zorder=8)
    save(fig, "4_candidate3_mechanism")

    # 4 inverted-pendulum tilt: the same lean defines the lever trajectory and gravity projection
    lean = np.radians(18.0)
    c, s = np.cos(lean), np.sin(lean)
    pivot = joints[[7, 8]].mean(0)
    rel = verts - pivot
    a_, u_ = rel @ right, rel @ up
    leaned = (
        pivot
        + np.outer(a_ * c + u_ * s, right)
        + np.outer(-a_ * s + u_ * c, up)
        + np.outer(rel @ depth, depth)
    )
    img4, ext4 = profile(leaned, faces, right, up, 3200, "#ecece9")
    fig, ax = start((ankle[0] - 0.20, ext4[1] + 0.03, frame[2], frame[3]))
    ax.imshow(img4, extent=ext4, zorder=1, interpolation="antialiased")
    length = site[1] - ankle[1]
    top = ankle + np.array([0, length])
    tilted = ankle + length * np.array([s, c])
    ax.plot(
        [ankle[0], top[0]],
        [ankle[1], top[1] + 0.10],
        color=MUTED,
        lw=0.55,
        ls=(0, (2.4, 1.8)),
        zorder=3,
    )
    ax.plot(
        [ankle[0], tilted[0]], [ankle[1], tilted[1]], color=COLOURS[3], lw=1.1, zorder=4
    )
    rad = 0.50 * length
    ax.add_patch(
        Arc(
            ankle,
            2 * rad,
            2 * rad,
            theta1=90 - np.degrees(lean),
            theta2=90,
            color=INK,
            lw=0.55,
            zorder=5,
        )
    )
    mid = lean / 2
    ax.text(
        *(ankle + 0.74 * length * np.array([np.sin(mid), np.cos(mid)])),
        r"$\theta$",
        ha="center",
        va="center",
        fontsize=6.5,
        color=INK,
        zorder=9,
    )
    ax.add_patch(Circle(ankle, 0.042, fc=WHITE, ec=COLOURS[3], lw=0.8, zorder=6))
    arrow(ax, tilted, tilted + np.array([0, -0.42]), colour=INK, lw=0.9, size=4.2, z=7)
    ax.text(
        tilted[0] + 0.08,
        tilted[1] - 0.34,
        r"$\mathbf{g}$",
        ha="left",
        va="center",
        fontsize=6.5,
        color=INK,
        zorder=9,
    )
    square(ax, tilted, side, fc=COLOURS[3], ec=WHITE, lw=0.5, zorder=8)
    save(fig, "4_candidate4_mechanism")


def waveforms(d, meta, axis):
    """4, 6, 7  Lumbar accelerometer and gyroscope of every candidate and of the worn sensor: 0.1-6 Hz, one scale per signal type."""
    W, Hh = 0.95, 0.22
    t = d["t"]
    scales = {}
    for s in SIGNALS:
        w = d[f"waves_{s}"][:, :, axis[s]]  # (worn + 4 candidates, samples)
        span = np.abs(w).max()
        scales[s] = float(span)
        for k in range(5):
            fig, ax = canvas(W, Hh)
            ax.plot([0, W], [Hh / 2] * 2, color=HAIR, lw=0.5, zorder=1)
            ax.plot(
                W * t / t[-1],
                Hh / 2 + 0.46 * Hh * w[k] / span,
                color=INK if k == 0 else COLOURS[k - 1],
                lw=LINE,
                zorder=3,
            )
            save(fig, f"7_worn_{SHORT[s]}" if k == 0 else f"4_candidate{k}_{SHORT[s]}")
    return scales


def virtual_signals(d, meta):
    """6  The routed lumbar signal: three accelerometer axes and three gyroscope axes, each in the colour of its chosen candidate."""
    W, row = 0.95, 0.105
    t = d["t"]
    k = meta["sites"].index(SENSOR)
    fig, ax = canvas(W, 6 * row + 0.04)
    y = 6 * row + 0.02
    for s in SIGNALS:
        c = int(d[f"choice_{s}"][k])
        w = d[f"waves_{s}"][c + 1]
        span = np.abs(w).max()
        for a in range(3):
            y -= row
            ax.plot(
                W * t / t[-1],
                y + row / 2 + 0.44 * row * w[:, a] / span,
                color=COLOURS[c],
                lw=0.6,
                zorder=3,
            )
        y -= 0.0
    save(fig, "6_virtual_imu_signals")


def sway_measure(d, meta, axis):
    """6  A balance measure read from the routed signal: the horizontal acceleration path of the lumbar sensor and its 95 % ellipse."""
    k = meta["sites"].index(SENSOR)
    c = int(d["choice_Accelerometer"][k])
    w = d["waves_Accelerometer"][c + 1]
    vertical = int(np.argmax(np.abs(meta["worn_gravity_axes"])))
    flat = [a for a in range(3) if a != vertical]
    xy = w[:, flat] - w[:, flat].mean(0)
    S = 0.46
    fig, ax = canvas(S, S)
    val, vec = np.linalg.eigh(np.cov(xy.T))
    th = np.linspace(0, 2 * np.pi, 120)
    ell = (np.stack([np.cos(th), np.sin(th)], 1) * np.sqrt(val * 5.991)) @ vec.T
    span = max(np.abs(xy).max(), np.abs(ell).max()) * 1.04
    place = lambda q: S / 2 + q / span * (S / 2 - 0.012)
    clip = Rectangle((0.005, 0.005), S - 0.01, S - 0.01, fc="none", ec="none")
    ax.add_patch(clip)
    ax.plot([0.01, S - 0.01], [S / 2] * 2, color=HAIR, lw=0.5, zorder=1)
    ax.plot([S / 2] * 2, [0.01, S - 0.01], color=HAIR, lw=0.5, zorder=1)
    (line,) = ax.plot(
        place(xy[:, 1]), place(xy[:, 0]), color=COLOURS[c], lw=0.35, zorder=3
    )  # left-right across, front-back up
    line.set_clip_path(clip)
    ax.plot(place(ell[:, 1]), place(ell[:, 0]), color=INK, lw=0.6, zorder=4)
    save(fig, "6_sway_measure")


def sensor_glyph(name, colour=INK, fill=WHITE):
    """An inertial sensor: a small housing on a strap with its three axes."""
    fig, ax = canvas(0.40, 0.38)
    c = np.array([0.155, 0.15])
    ax.add_patch(
        Rectangle((0.005, c[1] - 0.032), 0.30, 0.064, fc=HAIR, ec="none", zorder=1)
    )
    ax.add_patch(
        FancyBboxPatch(
            (c[0] - 0.08, c[1] - 0.08),
            0.16,
            0.16,
            boxstyle="round,pad=0,rounding_size=.028",
            fc=fill,
            ec=colour,
            lw=0.9,
            zorder=3,
        )
    )
    for v in ([0.20, 0], [0, 0.20], [0.125, 0.125]):
        arrow(
            ax,
            c,
            c + np.array(v),
            colour=colour if fill == WHITE else MUTED,
            lw=0.8,
            size=4,
            z=5,
        )
    ax.add_patch(
        Circle(c, 0.015, fc=colour if fill == WHITE else WHITE, ec="none", zorder=6)
    )
    save(fig, name)


def equations():
    """Short formulas as their own components (paper notation)."""
    items = {
        "4_sensor_model_eq": (
            [
                r"$\mathbf{a}=R^{\!\top}\!(\mathbf{b}-\mathbf{g})$",
                r"$\boldsymbol{\omega}=\mathrm{rotvec}(R_{t}^{\!\top}\!R_{t+\Delta t})\,/\,\Delta t$",
            ],
            1.50,
            0.17,
        ),
        "5_routing_eq": (
            [
                r"$\hat{\Delta}^{(k)}(\mathbf{x})\,\approx\,\mathbb{E}\,[\,\ell^{(k)}-\ell^{(1)}\mid\mathbf{x}\,]$",
                r"$r\,=\,\arg\min_{k}\,\hat{\Delta}^{(k)}(\mathbf{x})$",
            ],
            1.40,
            0.19,
        ),
        "4_candidate1_eq": (
            [r"$\mathbf{b}=\ddot{\mathbf{p}},\;\;R=R_{s}$"],
            0.86,
            0.17,
        ),
        "4_candidate2_eq": (
            [r"$\mathbf{b}=\ddot{\mathbf{p}}+\ddot{\mathbf{u}},\;\;R=Q\,R_{s}$"],
            1.10,
            0.17,
        ),
        "4_candidate3_eq": (
            [r"$\mathbf{b}=\ddot{\mathbf{u}},\;\;R=Q\,\bar{R}_{s}$"],
            0.92,
            0.17,
        ),
        "4_candidate4_eq": (
            [
                r"$\mathbf{b}=\ddot{\mathbf{p}}^{(4)},\;\;R=H Q H^\top\bar{R}_{s}$"
            ],
            1.50,
            0.17,
        ),
    }
    for name, (lines, w, step) in items.items():
        h = step * len(lines) + 0.04
        fig, ax = canvas(w, h)
        for n, line in enumerate(lines):
            ax.text(
                0.02,
                h - 0.02 - step * (n + 0.5),
                line,
                ha="left",
                va="center",
                fontsize=8,
                color=INK,
            )
        save(fig, name)


def frozen_mark():
    """A small mark for pretrained models that stay frozen."""
    fig, ax = canvas(0.14, 0.14)
    c = np.array([0.07, 0.07])
    for a in np.radians([0, 60, 120]):
        v = 0.055 * np.array([np.cos(a), np.sin(a)])
        ax.plot(
            [c[0] - v[0], c[0] + v[0]], [c[1] - v[1], c[1] + v[1]], color=MUTED, lw=0.8
        )
        for sgn in (-1, 1):
            tip = c + sgn * v * 0.62
            for b in (a + np.radians(55), a - np.radians(55)):
                w = sgn * 0.020 * np.array([np.cos(b), np.sin(b)])
                ax.plot(
                    [tip[0], tip[0] + w[0]],
                    [tip[1], tip[1] + w[1]],
                    color=MUTED,
                    lw=0.6,
                )
    save(fig, "0_frozen_mark")


def routing_selector(d, meta):
    """5  The decision: four candidate signals enter, the one with the smallest expected loss is connected to the output.
    The dashed line from above is the control (the arg min of the expected losses)."""
    k = meta["sites"].index(SENSOR)
    chosen = int(d["choice_Accelerometer"][k])
    W, Hh = 0.78, 0.72
    fig, ax = canvas(W, Hh)
    ys = Hh - 0.16 - np.arange(4) * (Hh - 0.24) / 3
    x_in, x_pin, x_out = 0.02, 0.26, 0.53
    out = np.array([x_out, ys.mean()])
    for i, y in enumerate(ys):
        ax.plot([x_in, x_pin], [y, y], color=COLOURS[i], lw=1.4, zorder=2)
        ax.add_patch(
            Circle((x_pin, y), 0.024, fc=WHITE, ec=COLOURS[i], lw=0.9, zorder=4)
        )
    pin = np.array([x_pin, ys[chosen]])
    ax.plot([pin[0], out[0]], [pin[1], out[1]], color=INK, lw=1.2, zorder=5)
    ax.add_patch(
        Circle(pin, 0.024, fc=COLOURS[chosen], ec=COLOURS[chosen], lw=0.9, zorder=6)
    )
    ax.add_patch(Circle(out, 0.028, fc=INK, ec="none", zorder=6))
    arrow(ax, out, (W - 0.01, out[1]), colour=COLOURS[chosen], lw=1.4, size=6, z=3)
    mid = (pin + out) / 2
    arrow(
        ax,
        (mid[0], Hh - 0.01),
        (mid[0], mid[1] + 0.035),
        colour=INK,
        lw=0.7,
        size=4,
        z=7,
        linestyle=(0, (2.2, 1.6)),
    )
    save(fig, "5_routing_selector")


STACK_W = (
    1.14  # width (in) of the stacked pair of routing graphs in the assembled figure
)


def routing_function(d, meta):
    """5  How the choice is made: the fitted expected loss change of every candidate against candidate 1, as a function of how much
    the sensor site moves on the 3D body. Below zero = expected to beat the body model. The marker is the lumbar sensor of the clip.

    Written twice: one graph per signal type (5_routing_function_*), and the same two graphs as a stacked pair that shares the
    displacement axis (5_routing_stack_*: the upper graph has no tick labels and no axis title)."""
    grid = 3 + d["grid"]  # log10 mm
    k = meta["sites"].index(SENSOR)

    def panel(s, name, W=1.26, Hh=0.86, B=0.22, axis_text=True):
        curves, here = d[f"curves_{s}"], 3 + float(d[f"mv_{s}"][k])
        L, R, T = 0.22, 0.05, 0.05
        fig, ax = canvas(W, Hh)
        lo, hi = np.log10(0.2), np.log10(400.0)
        ymin = min(curves.min(), 0)
        ymax = -1.45 * ymin
        ymin *= 1.22
        fx = lambda v: L + (np.asarray(v) - lo) / (hi - lo) * (W - L - R)
        fy = lambda v: B + (np.asarray(v) - ymin) / (ymax - ymin) * (Hh - B - T)
        box = Rectangle((L, B), W - L - R, Hh - B - T, fc="none", ec="none")
        ax.add_patch(box)
        ax.add_patch(
            Rectangle((L, B), W - L - R, fy(0) - B, fc="#edf6f2", ec="none", zorder=0)
        )  # a track-based candidate is expected to win here
        ax.plot([L, W - R], [fy(0)] * 2, color=COLOURS[0], lw=1.1, zorder=3)
        for j in (0, 1, 2):
            (line,) = ax.plot(
                fx(grid), fy(curves[:, j]), color=COLOURS[j + 1], lw=1.0, zorder=4 + j
            )
            line.set_clip_path(box)
        values = np.r_[0.0, [np.interp(here, grid, curves[:, j]) for j in range(3)]]
        best = int(values.argmin())
        ax.plot(
            [fx(here)] * 2,
            [B, Hh - T],
            color=INK,
            lw=0.55,
            ls=(0, (2.2, 1.6)),
            zorder=2,
        )
        ax.plot(
            fx(here),
            fy(values[best]),
            "o",
            ms=3.8,
            mfc=WHITE,
            mec=COLOURS[best],
            mew=1.2,
            zorder=9,
        )
        arrow(ax, (L, B), (W - R + 0.035, B), colour=INK, lw=0.7, size=4, z=10)
        arrow(ax, (L, B), (L, Hh - T + 0.04), colour=INK, lw=0.7, size=4, z=10)
        for mm_ in (1, 10, 100):
            ax.plot(
                [fx(np.log10(mm_))] * 2, [B, B - 0.022], color=INK, lw=0.6, zorder=6
            )
            if axis_text:
                ax.text(
                    fx(np.log10(mm_)),
                    B - 0.028,
                    f"{mm_}",
                    ha="center",
                    va="top",
                    fontsize=6,
                    color=MUTED,
                )
        if axis_text:
            ax.text(
                L + (W - L - R) / 2,
                0.012,
                "RMS displacement (mm)",
                ha="center",
                va="bottom",
                fontsize=6,
                color=MUTED,
            )
        ax.text(L - 0.03, fy(0), "0", ha="right", va="center", fontsize=6, color=MUTED)
        ax.text(
            L - 0.03,
            Hh - T - 0.04,
            r"$\hat{\Delta}^{(k)}$",
            ha="right",
            va="center",
            fontsize=7.5,
            color=INK,
        )
        save(fig, name)
        cross = [
            float(10 ** grid[np.argmax(curves[:, j] >= 0)])
            if (curves[:, j] >= 0).any()
            else None
            for j in range(3)
        ]
        return dict(
            movement_mm=round(10**here, 3),
            predicted=values.round(4).tolist(),
            lowest=PATHS[best],
            first_movement_mm_where_not_below_zero=dict(
                zip(PATHS[1:], [None if c is None else round(c, 2) for c in cross])
            ),
            marker_x_in=round(float(fx(here)), 4),
        )

    notes = {s: panel(s, f"5_routing_function_{SHORT[s]}") for s in SIGNALS}
    panel(
        "Accelerometer",
        "5_routing_stack_acc",
        W=STACK_W,
        Hh=0.70,
        B=0.06,
        axis_text=False,
    )
    panel("Gyroscope", "5_routing_stack_gyro", W=STACK_W)
    return notes


def draw():
    font_manager.findfont("Times New Roman", fallback_to_default=False)
    ICONS.mkdir(parents=True, exist_ok=True)
    d = np.load(DATA)
    meta = json.loads(str(d["meta"]))
    gravity = np.array(meta["worn_gravity_axes"])
    with plt.rc_context(STYLE):
        cams = cameras(d, meta)
        video_views(d, meta, cams)
        camera_glyph()
        body_mesh(d, meta)
        view = int(
            np.argmin(
                [
                    e
                    / np.linalg.norm(
                        np.nanmean(d[f"view{i}_xy"][[5, 6]], 0)
                        - np.nanmean(d[f"view{i}_xy"][[11, 12]], 0)
                    )
                    for i, (_, e) in enumerate(cams)
                ]
            )
        )
        track = point_tracking(
            d, meta, cams, view
        )  # the camera whose landmarks the body fits best (relative to the person's size)
        mechanisms(d, meta)
        # axis shown: the horizontal worn axis with the larger 0.1-6 Hz signal (accelerometer), and the gyroscope axis with the largest signal
        vertical = int(np.argmax(np.abs(gravity)))
        acc = d["waves_Accelerometer"][0]
        gyro = d["waves_Gyroscope"][0]
        axis = dict(
            Accelerometer=int(
                max(
                    (a for a in range(3) if a != vertical),
                    key=lambda a: acc[:, a].std(),
                )
            ),
            Gyroscope=int(gyro.std(0).argmax()),
        )
        scales = waveforms(d, meta, axis)
        equations()
        frozen_mark()
        sensor_glyph("4_sensor_model_glyph")
        sensor_glyph("7_worn_imu_glyph", fill=INK, colour=INK)
        routing_selector(d, meta)
        routing = routing_function(d, meta)
        virtual_imu_map(d, meta)
        virtual_signals(d, meta)
        sway_measure(d, meta, axis)
    notes = dict(
        shown_axis=axis,
        waveform_full_scale=scales,
        routing=routing,
        **track,
        components=[dict(name=n, width_in=w, height_in=h) for n, w, h in MADE],
    )
    (WORK / "draw_notes.json").write_text(json.dumps(notes, indent=1))
    print(json.dumps({k: v for k, v in notes.items() if k != "components"}, indent=1))
    print(len(MADE), "components")
