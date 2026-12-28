"""Overview figure of the revised pipeline (README.md, section 6), in the layout of the report's method overview.

Every body, sensor position and curve is the pipeline's own output for one development participant. The bodies are
drawn with the mesh renderer of the report's figure (sensor_reconstruction/.../figures). No video frame is used: a
person in a frame is the reconstructed body as a flat shape, so the figure holds no identifiable image.

Run from the repository root:
    source Claude_try/new_pipline/env.sh; "$gp" 12_followup/pipeline_figure.py
Output: 12_followup/pipeline.png
"""
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Arc, Circle, FancyArrowPatch, FancyBboxPatch, Rectangle
from matplotlib.transforms import Affine2D
from scipy.signal import butter, sosfiltfilt

HERE = Path(__file__).resolve().parent
NEW = HERE.parent
REPORT_FIGURES = NEW.parents[1] / 'sensor_reconstruction/track_fusion/experiments/reconstruction/figures'
CLIPS = dict(walk='Sub033_ch5_walk_143.1_149.8', stand='Sub033_ch1_sway_eyes_closed_0.3_30.1667',
             rise='Sub033_ch3_sit_to_stand_0.266667_18.1667', turn='Sub033_ch1_turn_360_1.43333_7.9')

INK, INK2, PANEL, WARM = '#172f41', '#4f6373', '#f1f4f6', '#fbf1e8'
TEAL, ORANGE, GREY = '#008c7f', '#d9661a', '#9aa8b3'      # body-model signals, image point tracks, before refinement
CLAY, PERSON = (0.80, 0.80, 0.78), '#4d5a66'               # body mesh, a person as a flat shape
W, H = 14.0, 5.8                                           # inches

mpl.rcParams.update({'font.family': 'Times New Roman', 'mathtext.fontset': 'stix', 'font.size': 12})


# ----------------------------------------------------------------------------------------------------------- data
def collect():
    """Bodies, sensor positions and curves from the stored results of the run. Nothing is fitted or tuned here."""
    import torch
    import resim
    import vimu
    sys.path[:0] = [str(HERE), str(REPORT_FIGURES)]
    import prepare_method_overview_components as report
    import quiet
    body, to_world = NEW / '01b_body/private', resim.WORLD_FROM_SMPL
    cat = vimu.catalog().set_index('clip_id')
    out = {}
    for key, cid in CLIPS.items():
        c = vimu.load(cid)
        p = torch.load(body / 'htd' / cid / 'opt_results.pt', map_location='cpu')['smpl_params_global_optimized']
        n = len(c['mot_times'])
        rot = torch.cat([p['global_orient'].reshape(n, 3), p['body_pose'].reshape(n, 63)], 1).numpy()
        rot = rot.reshape(n, 22, 3).astype(float)
        refined = c | dict(mot_translation=p['transl'].numpy().reshape(n, 3).astype(float), mot_rotations=rot)
        kin = resim.kinematics(refined, cutoff=6.0)
        joints = kin['joints'][:, kin['cut']].transpose(1, 0, 2)                # (T, 22, 3), 128 Hz, metres
        t = c['video_t'].astype(float)
        fs = float(c['fs'])
        velocity = np.gradient(joints, 1 / fs, axis=0)
        if key == 'walk':                                    # the widest step
            k = int(np.argmax(np.linalg.norm((joints[:, 7] - joints[:, 8])[:, :2], axis=1)))
        elif key == 'rise':                                  # rising fastest
            k = int(np.argmax(velocity[:, 0, 2]))
        else:
            k = len(t) // 2
        frame = int(np.argmin(abs(c['mot_times'] - t[k])))
        verts, model_joints, faces = report.smplx_body(c['mot_betas'], rot[frame])
        verts, model_joints = verts @ to_world.T, model_joints @ to_world.T
        a, b = model_joints - model_joints.mean(0), joints[k] - joints[k].mean(0)     # similarity onto the simulated joints
        u, sv, vt = np.linalg.svd(a.T @ b)
        d = np.diag([1, 1, np.sign(np.linalg.det(vt.T @ u.T))])
        turn, scale = vt.T @ d @ u.T, (sv * np.diag(d)).sum() / (a ** 2).sum()
        verts = scale * (verts - model_joints.mean(0)) @ turn.T + joints[k].mean(0)
        item = dict(verts=verts, faces=faces, joints=joints[k], velocity=velocity[k], t=t, fs=fs, k=k,
                    fit=float(np.abs(scale * a @ turn.T - b).max()))
        if key in ('walk', 'stand'):
            item['sets'] = {}
            for name, folder in (('gv', body / 'gv'), ('htd', body / 'htdref')):
                with np.load(folder / f'{cid}.npz') as f:
                    item['sets'][name] = {q: f[q] for q in f.files}
            item['sites'] = item['sets']['htd']['pos'][:, k].astype(float)
        if key == 'stand':                                   # tracked trunk displacement inside the quiet-stance gate
            height = quiet.body_height(cat.loc[cid].to_dict())
            clip = c | dict(body_pos=item['sets']['htd']['pos'], body_quat=item['sets']['htd']['quat'])
            _, stretches = quiet.gate(clip, height)
            sl = stretches[0]
            path, views, _ = quiet.displacement(cid, height, t, (t[sl.start], t[sl.stop - 1]), quiet.BAND, True, fs)
            item.update(path=path[sl, 0], views=views)
        out[key] = item
    return out


# -------------------------------------------------------------------------------------------------------- helpers
def mix(color, share, base='#ffffff'):
    a, b = np.array(mpl.colors.to_rgb(color)), np.array(mpl.colors.to_rgb(base))
    return mpl.colors.to_hex(share * a + (1 - share) * b)


def band(x, fs, lo, hi):
    return sosfiltfilt(butter(2, [lo, hi], btype='bandpass', fs=fs, output='sos'), x - x.mean(0), axis=0)


class Page:
    """One figure whose background axes is measured in inches."""

    def __init__(self):
        self.fig = plt.figure(figsize=(W, H))
        self.bg = self.fig.add_axes([0, 0, 1, 1])
        self.bg.set(xlim=(0, W), ylim=(0, H))
        self.bg.axis('off')

    def axes(self, x, y, w, h):
        ax = self.fig.add_axes([x / W, y / H, w / W, h / H])
        ax.patch.set_alpha(0)
        ax.axis('off')
        return ax

    def text(self, x, y, s, size=12, color=INK, ha='left', va='center', weight='normal', **kw):
        return self.bg.text(x, y, s, fontsize=size, color=color, ha=ha, va=va, fontweight=weight, zorder=8, **kw)

    def arrow(self, *points, color=INK, lw=2.4, scale=16):
        """Arrow through the given points (straight segments, head at the last one)."""
        xs, ys = zip(*points)
        self.bg.plot(xs[:-1], ys[:-1], color=color, lw=lw, solid_capstyle='round', solid_joinstyle='round', zorder=6)
        self.bg.add_patch(FancyArrowPatch(points[-2], points[-1], arrowstyle='-|>', mutation_scale=scale, lw=lw,
                                          color=color, shrinkA=0, shrinkB=0, zorder=6))

    def stage(self, x0, x1, name, tool):
        """Stage name, the tool that does it, and a rule under both."""
        self.text((x0 + x1) / 2, H - 0.27, name, size=17, weight='bold', ha='center')
        self.text((x0 + x1) / 2, H - 0.59, tool, size=13.5, color=INK2, ha='center')
        self.bg.plot([x0, x1], [H - 0.80] * 2, color=INK, lw=1.2, zorder=3)

    def picture(self, image, extent, x, y, per_metre, anchor='centre'):
        """Place a picture whose extent is in metres. x is its centre (or left edge), y its lower edge. Returns an
        axes in the picture's metres."""
        w, h = (extent[1] - extent[0]) * per_metre, (extent[3] - extent[2]) * per_metre
        ax = self.axes(x - w / 2 if anchor == 'centre' else x, y, w, h)
        ax.imshow(image, extent=extent, interpolation='antialiased', zorder=2)
        ax.set(xlim=extent[:2], ylim=extent[2:])
        return ax


def view(body, yaw, elevation=6):
    """Screen axes (right, up) of a viewer in front of the person, turned by yaw to the person's left."""
    import draw_method_overview_components as report
    return report.camera(*report.body_frame(body['joints'].copy()), yaw, elevation)


def mesh(body, yaw, colour=CLAY, per_metre=560):
    import draw_method_overview_components as report
    right, up = view(body, yaw)
    return (*report.render(body['verts'], body['faces'], right, up, per_metre, colour=colour), right, up)


def shape(body, yaw, colour=PERSON, per_metre=520):
    import draw_method_overview_components as report
    right, up = view(body, yaw, 0)
    return (*report.profile(body['verts'], body['faces'], right, up, per_metre, colour), right, up)


def frame(page, x, y, w, h, body, yaw, stack=2):
    """A camera frame with the person as a flat shape; more frames behind it. Returns the axes in metres."""
    for k in range(stack, 0, -1):
        page.bg.add_patch(Rectangle((x + 0.07 * k, y + 0.07 * k), w, h, fc='#ffffff', ec=mix(INK2, 0.45), lw=1.0, zorder=1))
    page.bg.add_patch(Rectangle((x, y), w, h, fc='#eef1f3', ec=INK2, lw=1.2, zorder=1.5))
    image, extent, right, up = shape(body, yaw)
    per_metre = 0.84 * h / (extent[3] - extent[2])
    ax = page.picture(image, extent, x + w / 2, y + 0.06 * h, per_metre)
    return ax, right, up


# --------------------------------------------------------------------------------------------------------- figure
def draw(d, out):
    sys.path.insert(0, str(REPORT_FIGURES))
    page = Page()
    walk, stand = d['walk'], d['stand']
    top, base = H - 0.92, 2.52                                # the pictures of the main row stand between these
    per_metre = (top - base) / 1.80                           # inches per metre for every body in the main row
    cols = dict(video=(0.15, 2.05), body=(2.47, 3.77), refine=(4.20, 7.20), imu=(7.65, 10.40), features=(10.85, 13.85))
    mid = (top + base) / 2
    small = dict(arrowstyle='-|>', shrinkA=0, shrinkB=0)

    # ------------------------------------------------------------------------------------------- stages
    page.stage(*cols['video'], 'Video', 'fixed cameras')
    page.stage(*cols['body'], '3D body', 'GVHMR')
    page.stage(*cols['refine'], 'Motion refinement', 'HTD-Refine')
    page.stage(*cols['imu'], 'Virtual IMUs', 'WIMUSim')
    page.stage(*cols['features'], 'Movement features', '48 features')

    # video: the walking person in a frame
    x0, x1 = cols['video']
    fw_ = x1 - x0 - 0.14
    fh_ = fw_ * 0.75
    frame(page, x0, mid - fh_ / 2 - 0.07, fw_, fh_, walk, 25)

    # 3D body
    yaw = -58
    image, extent, right, up = mesh(walk, yaw)
    page.picture(image, extent, sum(cols['body']) / 2, base, per_metre)

    # motion refinement: the same body with its joint velocities, and the trunk acceleration before and after
    x0, x1 = cols['refine']
    ax = page.picture(image, extent, x0 + 0.78, base, per_metre)
    moving = (15, 20, 21, 4, 5, 7, 8)                        # head, wrists, knees, ankles
    arrows = {j: np.array([walk['velocity'][j] @ right, walk['velocity'][j] @ up]) for j in moving}
    longest = max(np.linalg.norm(v) for v in arrows.values())
    for j, v in arrows.items():
        a, b = np.array([walk['joints'][j] @ right, walk['joints'][j] @ up]), 0.46 * v / longest
        if np.linalg.norm(b) > 0.12:
            ax.annotate('', a + b, a, arrowprops=dict(small, color=TEAL, lw=2.4, mutation_scale=14), zorder=6,
                        annotation_clip=False)
    tx, tw_ = x0 + 1.62, x1 - x0 - 1.62
    for row, line in enumerate(('joint velocity', 'and acceleration', 'matched to video')):
        page.text(tx, top - 0.14 - 0.23 * row, line, size=12.5)
    t = walk['t'] - walk['t'][0]
    win = (t >= 1.5) & (t <= 4.5)
    gv, htd = (band(walk['sets'][q]['acc'][0].astype(float), walk['fs'], 1, 6)[win, 0] for q in ('gv', 'htd'))
    peak = 1.04 * abs(gv).max()
    page.text(tx, base + 1.34, 'trunk acceleration', size=12.5)
    for k, (colour, label) in enumerate(((GREY, 'before'), (TEAL, 'after'))):
        page.bg.plot([tx + 0.74 * k, tx + 0.74 * k + 0.18], [base + 1.09] * 2, color=colour, lw=2.4, solid_capstyle='round', zorder=5)
        page.text(tx + 0.74 * k + 0.24, base + 1.085, label, size=11.5, color=INK2)
    ax2 = page.axes(tx, base + 0.12, tw_, 0.84)
    ax2.plot(t[win], gv, color=GREY, lw=1.4, solid_capstyle='round', zorder=3)
    ax2.plot(t[win], htd, color=TEAL, lw=2.1, solid_capstyle='round', zorder=4)
    ax2.set(xlim=(1.5, 4.5), ylim=(-peak, peak))

    # virtual IMUs: 15 sensors on the body, two signals each
    x0, x1 = cols['imu']
    image_l, extent, right, up = mesh(walk, yaw, colour=(0.90, 0.90, 0.885))
    ax = page.picture(image_l, extent, x0 + 0.78, base, per_metre)
    import draw_method_overview_components as report
    sites = report.spread(np.stack([walk['sites'] @ right, walk['sites'] @ up], 1), 0.095)
    ax.scatter(sites[:, 0], sites[:, 1], s=62, marker='s', fc=TEAL, ec='#ffffff', lw=1.1, zorder=6)
    tx, tw_ = x0 + 1.62, x1 - x0 - 1.62
    page.text(tx, top - 0.14, '15 sensors', size=12.5)
    shades = (mix(TEAL, 0.32), mix(TEAL, 0.60), TEAL)
    for row, (name, label) in enumerate((('acc', 'accelerometer'), ('gyr', 'gyroscope'))):
        y = base + 0.86 - row * 0.86
        x = walk['sets']['htd'][name][6][win].astype(float)
        x = x - x.mean(0)
        ax2 = page.axes(tx, y, tw_, 0.56)
        for rank, i in enumerate(np.argsort(x.std(0))):
            ax2.plot(t[win], x[:, i], color=shades[rank], lw=1.5, zorder=3 + rank, solid_capstyle='round')
        ax2.set(xlim=(1.5, 4.5), ylim=(1.06 * x.min(), 1.06 * x.max()))
        page.text(tx, y + 0.68, label, size=12.5)

    # features: one picture and two lines per movement
    x0, x1 = cols['features']
    rows = (('walk', 80, 'Walking', 'speed, cadence,', 'stride time, variability'),
            ('turn', 25, 'Turning', 'duration, angular speed,', 'number of steps'),
            ('rise', 80, 'Chair rise', 'rise duration,', 'vertical velocity'),
            ('stand', 20, 'Standing', 'sway size, path length,', 'frequency'))
    page.bg.add_patch(FancyBboxPatch((x0, 0.12), x1 - x0, top - 0.02, boxstyle='round,pad=0,rounding_size=0.10',
                                     fc=PANEL, ec='none', zorder=0))
    step = (top - 0.02) / len(rows)
    for r, (key, angle, name, first, second) in enumerate(rows):
        y = 0.12 + (len(rows) - 1 - r) * step
        image, extent, _, _ = shape(d[key], angle, colour=INK)
        ax = page.picture(image, extent, x0 + 0.58, y + 0.12, (step - 0.24) / 1.78)
        if key == 'turn':                                     # a turn about the vertical axis
            centre, low = (extent[0] + extent[1]) / 2, extent[2] + 0.09
            ring = np.radians(np.linspace(-150, 130, 80))
            ax.plot(centre + 0.52 * np.cos(ring), low + 0.15 * np.sin(ring), color=TEAL, lw=2.2, zorder=6, clip_on=False,
                    solid_capstyle='round')
            end, before = np.radians(142), np.radians(128)
            ax.annotate('', (centre + 0.52 * np.cos(end), low + 0.15 * np.sin(end)),
                        (centre + 0.52 * np.cos(before), low + 0.15 * np.sin(before)), annotation_clip=False,
                        arrowprops=dict(small, color=TEAL, lw=2.2, mutation_scale=13), zorder=7)
        page.text(x0 + 1.18, y + step / 2 + 0.29, name, size=15, weight='bold')
        page.text(x0 + 1.18, y + step / 2 + 0.00, first, size=12.5, color=INK2)
        page.text(x0 + 1.18, y + step / 2 - 0.23, second, size=12.5, color=INK2)
        if r:
            page.bg.plot([x0 + 0.16, x1 - 0.16], [y + step] * 2, color='#ffffff', lw=2.0, zorder=1)

    # ------------------------------------------------------------------------------- quiet standing
    qx0, qx1, qy0, qy1 = 0.15, cols['imu'][1], 0.12, 2.12
    page.bg.add_patch(FancyBboxPatch((qx0, qy0), qx1 - qx0, qy1 - qy0, boxstyle='round,pad=0,rounding_size=0.10',
                                     fc=WARM, ec='none', zorder=0))
    page.text(qx0 + 0.18, qy1 - 0.27, 'Quiet standing', size=17, weight='bold')
    page.text(qx0 + 2.02, qy1 - 0.275, 'point tracks give the trunk acceleration', size=13.5, color=INK2)
    cy = qy0 + 0.76
    # tracked trunk patches in a frame
    ax, right, up = frame(page, qx0 + 0.20, qy0 + 0.16, 1.52, 1.14, stand, 15)
    trunk = np.stack([stand['sites'][:3] @ right, stand['sites'][:3] @ up], 1)
    side = 0.16
    for p in trunk:
        ax.add_patch(Rectangle(p - side / 2, side, side, fc=mix(ORANGE, 0.30), ec=ORANGE, lw=1.6, zorder=7))
    # the path one patch takes, enlarged
    cx, radius = qx0 + 2.56, 0.52
    page.bg.add_patch(Circle((cx, cy + 0.06), radius, fc='#ffffff', ec=ORANGE, lw=1.6, zorder=3))
    lumbar = page.bg.transData.inverted().transform(ax.transData.transform(trunk[0]))
    page.bg.plot([lumbar[0] + 0.06, cx - radius * 0.96], [lumbar[1], cy + 0.06 + radius * 0.25], color=ORANGE, lw=1.1, zorder=2.5)
    sway = stand['path'] * 1000                                # millimetres, forward and sideways
    sway = sway[np.isfinite(sway).all(1)]
    sway -= sway.mean(0)
    limit = 1.50 * abs(sway).max()
    ax2 = page.axes(cx - radius, cy + 0.06 - radius, 2 * radius, 2 * radius)
    ax2.plot(sway[:, 1], sway[:, 0] + 0.12 * limit, color=ORANGE, lw=1.1, solid_capstyle='round', zorder=4)
    ax2.set(xlim=(-limit, limit), ylim=(-limit, limit))
    ax2.plot([-5, 5], [-0.74 * limit] * 2, color=INK, lw=1.8, solid_capstyle='butt', zorder=5)
    page.text(cx, cy + 0.06 - radius - 0.13, '10 mm', size=11.5, color=INK2, ha='center')
    lx = cx + radius + 0.16
    page.text(lx, cy + 0.14, 'Point tracks', size=14, weight='bold')
    page.text(lx, cy - 0.12, 'Lucas-Kanade', size=12.5, color=INK2)
    # the body as an inverted pendulum: the tracked sway is a tilt about the ankle
    px, ph, lean = lx + 1.98, 1.36, 13.0
    image, extent, right, up = shape(stand, -90, colour=mix(INK, 0.45, WARM))
    ankle = np.array([stand['joints'][[7, 8]].mean(0) @ right, extent[2]])
    sensor = np.array([stand['sites'][0] @ right, stand['sites'][0] @ up]) - ankle
    scale = ph / 2.06
    ax = page.axes(px - 0.60 * scale, qy0 + 0.14, 1.45 * scale, ph)
    ax.set(xlim=(-0.60, 0.85), ylim=(-0.03, 2.03))
    picture = ax.imshow(image, extent=(extent[0] - ankle[0], extent[1] - ankle[0], 0, extent[3] - extent[2]),
                        interpolation='antialiased', zorder=2)
    picture.set_transform(Affine2D().rotate_deg(-lean) + ax.transData)
    ax.set(xlim=(-0.60, 0.85), ylim=(-0.03, 2.03))
    tilt = np.radians(lean)
    axis = np.array([np.sin(tilt), np.cos(tilt)])
    rotate = np.array([[np.cos(tilt), np.sin(tilt)], [-np.sin(tilt), np.cos(tilt)]])
    ax.plot([0, 0], [0, 1.92], color=INK, lw=1.1, ls=(0, (3, 2.5)), zorder=4)
    ax.plot([0, 1.92 * axis[0]], [0, 1.92 * axis[1]], color=INK, lw=1.5, zorder=4)
    ax.add_patch(Arc((0, 0), 3.5, 3.5, theta1=90 - lean, theta2=90, color=INK, lw=1.3, zorder=5))
    ax.text(1.98 * np.sin(tilt / 2), 1.98 * np.cos(tilt / 2), r'$\theta$', fontsize=14, color=INK, ha='center', va='center', zorder=8)
    at = rotate @ sensor
    ax.add_patch(Rectangle(at - 0.085, 0.17, 0.17, fc=ORANGE, ec='#ffffff', lw=1.0, zorder=7))
    ax.annotate('', at + [0.34, -0.52], at + [0.34, 0.06], arrowprops=dict(small, color=INK, lw=1.6, mutation_scale=11), zorder=6)
    ax.text(at[0] + 0.44, at[1] - 0.22, r'$g$', fontsize=14, color=INK, va='center', zorder=8)
    tlx = px + 0.92 * scale + 0.16
    page.text(tlx, cy + 0.14, 'Body tilt', size=14, weight='bold')
    page.text(tlx, cy - 0.12, 'inverted pendulum', size=12.5, color=INK2)
    ox = cols['imu'][0] + 0.78
    page.text(ox + 0.22, cy, 'Trunk acceleration', size=14, weight='bold')
    page.arrow((lx + 1.22, cy), (px - 0.60 * scale - 0.06, cy), color=ORANGE, lw=2.0, scale=14)
    page.arrow((tlx + 1.52, cy), (ox, cy), (ox, base - 0.03), color=ORANGE)

    # ------------------------------------------------------------------------------- flow of the main row
    for a, b in (('video', 'body'), ('body', 'refine'), ('refine', 'imu'), ('imu', 'features')):
        page.arrow((cols[a][1] + 0.08, mid), (cols[b][0] - 0.08, mid))
    vx = sum(cols['video']) / 2 - 0.07
    page.arrow((vx, mid - fh_ / 2 - 0.17), (vx, qy1 + 0.03), color=ORANGE)
    page.text(vx + 0.14, (mid - fh_ / 2 - 0.17 + qy1) / 2, 'frames', size=12.5)
    gx = cols['refine'][0] + 0.78
    page.arrow((gx, base - 0.03), (gx, qy1 + 0.03))
    page.text(gx + 0.14, (base + qy1) / 2, 'if standing still for 10 s or longer', size=12.5)

    page.fig.savefig(out, dpi=220, facecolor='#ffffff')
    plt.close(page.fig)


if __name__ == '__main__':
    draw(collect(), HERE / 'pipeline.png')
    print('wrote', HERE / 'pipeline.png')
