"""Step E. Experiment 2: trunk translation along the walking direction from two or more camera views (walking).

Measurement. In each view the image velocity of a trunk region (the study's patch at lumbar, sternum, forehead; or the
whole pelvis, thorax, head segment), background removed, divided by the view's pixels per metre, is the body point's
velocity along that view's two image axes. With two or more views whose viewing directions differ, the three
components of the velocity V follow by least squares (ridge 0.02 for stability); its time derivative is the
translational acceleration. Camera axes come from fitting a local camera to the body model's 3D layout (no
calibration file), camera clocks from step C. Nothing is fitted to worn data.

Stretches. "two_plus": at least two views track the region and the weakest observed direction has eigenvalue >= 0.08
(viewing directions at least about 23 degrees apart), for at least 2.5 s. Scores are computed there for every method.

Target. Worn accelerometer rotated to the room frame with the worn orientation, gravity removed. Walking direction =
direction of the body model's displacement of the site over the stretch.

Heading. Every worn sensor has its own compass heading: measured against the body model's room frame, the headings of
two sensors on one person differ by a constant angle, the same in every clip and often 30-120 degrees (lumbar). One
angle per person, sensor and body-model camera is therefore needed. It is fitted between the worn horizontal
acceleration and the horizontal acceleration that the body-model camera alone measures (which lies across its
viewing direction, so across the walking direction), 0.5-6 Hz, on the person's OTHER clips (leave one clip out).
The second camera and the scored walking-direction component play no part in it. Two passes: pass 1 collects the
sums, pass 2 scores. Clips of people with fewer than three clips for a sensor are not scored.

Compared on the walking-direction axis, 1-3 and 3-6 Hz:
  multi   velocity from all views        body   the body model's own translation
Compared as a three-axis accelerometer in the study's scoring (cross-half rotation), translation above 1 Hz replaced:
  body, single (body-model camera only, nothing along its viewing direction), multi, multi_x (single plus the part
  the other views add, scaled by 0.25 or 0.5, because that part is the noisiest), shrink (body model with the fast
  viewing-direction part scaled by 0, 0.25, 0.5), and an oracle (single + the worn walking-direction component).

Bar fixed before scoring. Primary: walking-direction r at 1-3 Hz, mean of the three trunk sites, patch regions.
  pass     r >= 0.5 and gain over the body model with a 95% interval above zero
  partial  gain with a 95% interval above zero, r < 0.5
  fail     otherwise
Exploratory: every participant has been used in earlier analyses of this project.
"""
import os
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (TAG, G, OUT, SEGMENT_OF, camera, corr, filled, highpass, load_tracks, quat, ramp, roll, sync, to_clip,  # noqa: E402
                    views, vimu)

BANDS = {"mid": (1.0, 3.0), "high": (3.0, 6.0)}
SCORE_BANDS = {"mid": (1.0, 3.0), "high": (3.0, 6.0), "full": (0.1, 6.0)}
RIDGE, MIN_EIG, CROSS = 0.02, 0.08, 1.0
SHRINK = (0.0, 0.25, 0.5)
SITES = os.environ.get("CHECK_SITES", "trunk")                       # "trunk" (the experiment) or "legs" (exploratory)
TRUNK = (0, 1, 2) if SITES == "trunk" else tuple(vimu.NAMES.index(n) for n in ("thigh_L", "thigh_R", "shank_L", "shank_R"))
TAG = TAG + ("" if SITES == "trunk" else "_" + SITES)


def image_velocity(tr, cam, t, kind, idx):
    if kind == "patch":
        step, n, least = tr["deltas"][:, idx, :2].astype(float), tr["counts"][:, idx], 4
    else:
        step, n, least = tr["seg"][:, idx, 4:6].astype(float), tr["seg_counts"][:, idx], 12
    step = step - tr["background"]
    step[n < least] = np.nan
    scale = np.interp(tr["t_step"], t, cam["scale"])
    v = step * tr["fps"] / scale[:, None]
    out = np.column_stack([to_clip(tr["t_step"], v[:, a], t) for a in range(2)])
    return out, np.isfinite(out).all(1)


def solve(meas, T, fs):
    lhs = np.tile(RIDGE * np.eye(3), (T, 1, 1))
    rhs = np.zeros((T, 3))
    info = np.zeros((T, 3, 3))
    count = np.zeros(T)
    for m in meas:
        w = ramp(m["valid"], fs)
        gram = np.einsum("tki,tkj->tij", m["axes"], m["axes"])
        lhs += w[:, None, None] * gram
        rhs += w[:, None] * np.einsum("tki,tk->ti", m["axes"], np.nan_to_num(m["v"]))
        full = (w > 0.99).astype(float)
        info += full[:, None, None] * gram
        count += full
    return np.linalg.solve(lhs, rhs[..., None])[..., 0], count, np.linalg.eigvalsh(info)[:, 0]


def heading(body_w, worn_w, sl, fs):
    """Angle psi with worn ~ R(psi) body for horizontal room-frame vectors, and the correlation it reaches."""
    b, w = vimu.band(body_w[sl, :2], fs, 0.1, 6.0), vimu.band(worn_w[sl, :2], fs, 0.1, 6.0)
    c, s = np.sum(b * w), np.sum(b[:, 0] * w[:, 1] - b[:, 1] * w[:, 0])
    return float(np.arctan2(s, c)), float(np.hypot(c, s) / np.sqrt(np.sum(b * b) * np.sum(w * w) + 1e-30)), c, s


def fit2(x, y):
    """Complex sum whose angle psi gives y ~ R(psi) x for two horizontal signals."""
    return complex(np.sum(x * y), np.sum(x[:, 0] * y[:, 1] - x[:, 1] * y[:, 0]))


def rot2(x, psi):
    c, s = np.cos(psi), np.sin(psi)
    return np.column_stack([c * x[:, 0] - s * x[:, 1], s * x[:, 0] + c * x[:, 1]])


def horizontal_r(x, y):
    """Experiment 13b's score: heading fitted on one half of the stretch and applied to the other."""
    m = len(y) // 2
    halves = [slice(0, m), slice(m, len(y))]
    out = np.empty_like(x)
    for train, test in (halves, halves[::-1]):
        c = x[train].T @ y[train]
        out[test] = rot2(x[test], np.arctan2(c[0, 1] - c[1, 0], c[0, 0] + c[1, 1]))
    return corr(out.ravel(), y.ravel())


def three_axis(est, worn, sl, fs):
    out = {}
    for label, (lo, hi) in SCORE_BANDS.items():
        a, b = vimu.band(est[sl], fs, lo, hi), vimu.band(worn[sl], fs, lo, hi)
        out[label] = vimu.scores(vimu.cross_half(a, b), b)["r"]
    return out


def one(job):
    clip_id, subject, task = job
    clip = vimu.load(clip_id)
    if "body_pos" not in clip:
        return []
    fs, t = float(clip["fs"]), clip["video_t"].astype(float)
    T = len(t)
    lag = sync.lag_samples(clip_id)
    vs = views()
    cams = []
    for v in vs[vs.clip_id.eq(clip_id)].itertuples():
        tr = load_tracks(clip_id, v.camera, v.offset_s)
        cam = camera(clip, tr)
        if cam is not None:
            cams.append((v.camera, bool(v.main), tr, cam))
    if not any(c[1] for c in cams):
        return []
    # one heading per clip from the gyroscopes of all 15 sensors (and one per sensor, to see whether they agree)
    worn_rot, body_rot, sums = {}, {}, np.zeros(2)
    per_site = {}
    for i in range(15):
        Rb, okb = quat(clip["body_quat"][i])
        Rw, okw = quat(roll(clip["real_quat"][i].astype(float), -lag))
        gb, gw = clip["body_gyr"][i].astype(float), roll(clip["real_gyr"][i].astype(float), -lag)
        ok = okb & okw & clip["body_valid"][i] & np.isfinite(gb).all(1) & np.isfinite(gw).all(1)
        ok &= roll(clip["real_valid"][i].astype(float), -lag) > 0.5
        worn_rot[i], body_rot[i] = (Rw, okw), (Rb, okb)
        sl = vimu.longest(ok)
        if sl.stop - sl.start < vimu.MIN_SECONDS * fs:
            continue
        psi, r, c, s = heading(Rb.apply(np.nan_to_num(gb)), Rw.apply(np.nan_to_num(gw)), sl, fs)
        per_site[i] = (psi, r, c, s)
        sums += (c, s)
    if not per_site:
        return []
    psi_all = float(np.arctan2(sums[1], sums[0]))
    main_forward = next(c[3]["forward"] for c in cams if c[1])
    rows = []
    worn_walk = {}
    for i in TRUNK:
        name = vimu.NAMES[i]
        Rb, okb = body_rot[i]
        Rw, okw = worn_rot[i]
        pos = clip["body_pos"][i].astype(float)
        acc_body_w = np.gradient(np.gradient(pos, 1 / fs, axis=0), 1 / fs, axis=0)
        worn_s = roll(clip["real_acc"][i].astype(float), -lag)
        worn_ok = (roll(clip["real_valid"][i].astype(float), -lag) > 0.5) & np.isfinite(worn_s).all(1) & okw
        worn_w = Rw.apply(np.nan_to_num(worn_s)) - np.array([0.0, 0.0, G])
        body_acc_s = clip["body_acc"][i].astype(float)
        base_ok = worn_ok & okb & clip["body_valid"][i] & np.isfinite(body_acc_s).all(1) & np.isfinite(pos).all(1)
        if base_ok.sum() < vimu.MIN_SECONDS * fs:
            continue
        if HEAD is not None:
            if (clip_id, name) not in HEAD:
                continue
            psi_site = HEAD[(clip_id, name)]
            worn_h = rot2(worn_w[:, :2], -psi_site)                      # worn horizontal acceleration in the body model's frame
        for kind in ("patch", "segment"):
            idx = i if kind == "patch" else SEGMENT_OF[name]
            meas = []
            for cam_name, is_main, tr, cam in cams:
                v, valid = image_velocity(tr, cam, t, kind, idx)
                if valid.sum() < fs:
                    continue
                meas.append(dict(camera=cam_name, main=is_main, axes=cam["axes"], v=v, valid=valid, forward=cam["forward"]))
            main = [m for m in meas if m["main"]]
            if not main:
                continue
            v_multi, count, eig = solve(meas, T, fs)
            v_single, count1, _ = solve(main, T, fs)
            covered = base_ok & (count >= 2) & (eig >= MIN_EIG) & (count1 >= 1)
            s2 = vimu.longest(covered)
            s1 = vimu.longest(base_ok & (count1 >= 1))
            if HEAD is None:                                            # pass 1: sums for the heading fits only
                if kind != "patch" or s1.stop - s1.start < vimu.MIN_SECONDS * fs:
                    continue
                across = np.cross([0.0, 0.0, 1.0], main[0]["forward"])[:, :2]
                across /= np.linalg.norm(across, axis=1, keepdims=True) + 1e-12
                a1 = np.gradient(v_single, 1 / fs, axis=0)[:, :2]
                seen = np.sum(a1 * across, axis=1)[:, None] * across     # what the body-model camera measures horizontally
                y1 = vimu.band(worn_w[s1, :2], fs, 0.5, 6.0)
                stat = dict(clip_id=clip_id, subject=subject, site=name, camera=main[0]["camera"],
                            seconds=(s1.stop - s1.start) / fs, z_view=fit2(vimu.band(seen[s1], fs, 0.5, 6.0), y1),
                            z_body=fit2(vimu.band(acc_body_w[s1, :2], fs, 0.5, 6.0), y1),
                            z_gyro=complex(*per_site[i][2:]) if i in per_site else 0j, z_multi=0j)
                if s2.stop - s2.start >= vimu.MIN_SECONDS * fs:
                    a2 = np.gradient(v_multi, 1 / fs, axis=0)[:, :2]
                    stat["z_multi"] = fit2(vimu.band(a2[s2], fs, 0.5, 6.0), vimu.band(worn_w[s2, :2], fs, 0.5, 6.0))
                rows.append(stat)
                continue
            share = float(covered[base_ok].mean())
            if s2.stop - s2.start < vimu.MIN_SECONDS * fs:
                rows.append(dict(clip_id=clip_id, subject=subject, task=task, site=name, kind=kind, band="none",
                                 covered_share=share, seconds=0.0))
                continue
            acc_multi = np.gradient(v_multi, 1 / fs, axis=0)
            acc_single = np.gradient(v_single, 1 / fs, axis=0)
            move = pos[s2.stop - 1, :2] - pos[s2.start, :2]
            if np.linalg.norm(move) < 0.5:
                continue
            e_walk = move / np.linalg.norm(move)
            e_lat = np.array([-e_walk[1], e_walk[0]])
            toward = float(np.mean(main_forward[s2, :2] @ e_walk))        # > 0: walking away from the body-model camera
            comp = dict(walk=lambda x: x[:, :2] @ e_walk, lat=lambda x: x[:, :2] @ e_lat, vert=lambda x: x[:, 2])
            worn_room = np.column_stack([worn_h, worn_w[:, 2]])
            if kind == "patch":
                worn_walk[i] = (s2, worn_room[:, :2] @ e_walk)
            # geometry of the views on this stretch, and the raw image accelerations for the geometry-free test (step G)
            other = max((m for m in meas if not m["main"]), key=lambda m: m["valid"][s2].mean(), default=None)
            geometry = dict(fz_main=float(np.median(main[0]["forward"][s2, 2])))
            if other is not None and other["valid"][s2].mean() > 0.95:
                cosang = np.sum(main[0]["forward"][s2] * other["forward"][s2], axis=1)
                geometry.update(other=other["camera"], fz_other=float(np.median(other["forward"][s2, 2])),
                                angle=float(np.degrees(np.arccos(np.clip(np.median(cosang), -1, 1)))))
                if kind == "patch":
                    image_acc = np.column_stack([np.gradient(filled(m["v"]), 1 / fs, axis=0)[s2] for m in (main[0], other)])
                    SIGNALS.append(dict(clip_id=clip_id, subject=subject, site=name, main=main[0]["camera"], other=other["camera"],
                                        away=toward > 0, fs=fs, image=image_acc.astype(np.float32),
                                        worn=np.column_stack([worn_room[s2, :2] @ e_walk, worn_room[s2, :2] @ e_lat,
                                                              worn_room[s2, 2]]).astype(np.float32),
                                        multi=np.column_stack([acc_multi[s2, :2] @ e_walk, acc_multi[s2, :2] @ e_lat,
                                                               acc_multi[s2, 2]]).astype(np.float32),
                                        body=np.column_stack([acc_body_w[s2, :2] @ e_walk, acc_body_w[s2, :2] @ e_lat,
                                                              acc_body_w[s2, 2]]).astype(np.float32)))
            # three-axis accelerometer composites (virtual sensor frame)
            cover_w = ramp(np.isfinite(v_multi).all(1) & (count >= 1), fs)

            def composite(acc_w):
                change = highpass(cover_w[:, None] * (acc_w - acc_body_w), fs, CROSS)
                return body_acc_s + Rb.inv().apply(change)

            est = {"body": body_acc_s, "single": composite(acc_single), "multi": composite(acc_multi)}
            for g in SHRINK[1:]:                                        # the part only the other views add, scaled down
                est[f"multi_x{g}"] = composite(acc_single + g * (acc_multi - acc_single))
            fast = highpass(acc_body_w, fs, CROSS)
            along = np.sum(fast * main_forward, axis=1)[:, None] * main_forward
            for g in SHRINK:
                est[f"shrink{g}"] = body_acc_s + Rb.inv().apply((g - 1.0) * along)
            oracle = acc_single.copy()
            oracle[:, :2] += ((worn_room[:, :2] @ e_walk) - (acc_single[:, :2] @ e_walk))[:, None] * e_walk
            est["oracle"] = composite(np.where(worn_ok[:, None], oracle, acc_single))
            scored = {k: three_axis(np.nan_to_num(v), worn_s, s2, fs) for k, v in est.items()}
            for label, (lo, hi) in SCORE_BANDS.items():
                row = dict(clip_id=clip_id, subject=subject, task=task, site=name, kind=kind, band=label,
                           covered_share=share, seconds=(s2.stop - s2.start) / fs, seconds_main=(s1.stop - s1.start) / fs,
                           views=float(count[s2].mean()), eig=float(np.median(eig[s2])), away=toward,
                           cameras="+".join(sorted(m["camera"] for m in meas)), heading_r=per_site.get(i, (np.nan, np.nan))[1],
                           **geometry, heading=float(np.degrees(psi_site)),
                           heading_gyro_clip=float(np.degrees(np.angle(np.exp(1j * (per_site.get(i, (np.nan,))[0] - psi_site))))))
                for k, v in scored.items():
                    row[f"acc3_{k}"] = v[label]
                if label in BANDS:
                    for axis, pick in comp.items():
                        target = vimu.band(pick(worn_room)[s2], fs, lo, hi)
                        for method, acc in (("multi", acc_multi), ("single", acc_single), ("body", acc_body_w)):
                            x = vimu.band(pick(acc)[s2], fs, lo, hi)
                            row[f"r_{axis}_{method}"] = corr(x, target)
                            row[f"ratio_{axis}_{method}"] = float(x.std() / (target.std() + 1e-12))
                        row[f"rms_{axis}_worn"] = float(target.std())
                    y = vimu.band(worn_w[s2, :2], fs, lo, hi)
                    for method, acc in (("multi", acc_multi), ("single", acc_single), ("body", acc_body_w)):
                        row[f"r_h13b_{method}"] = horizontal_r(vimu.band(acc[s2, :2], fs, lo, hi), y)
                rows.append(row)
    if HEAD is None:
        return rows, []
    # how alike the walking-direction acceleration is at two worn trunk sensors (lumbar and sternum), same stretch
    if 0 in worn_walk and 1 in worn_walk:
        sl = slice(max(worn_walk[0][0].start, worn_walk[1][0].start), min(worn_walk[0][0].stop, worn_walk[1][0].stop))
        if sl.stop - sl.start >= vimu.MIN_SECONDS * fs:
            for label, (lo, hi) in BANDS.items():
                rows.append(dict(clip_id=clip_id, subject=subject, task=task, site="lumbar_vs_sternum", kind="worn", band=label,
                                 r_walk_worn_pair=corr(vimu.band(worn_walk[0][1][sl], fs, lo, hi),
                                                       vimu.band(worn_walk[1][1][sl], fs, lo, hi)),
                                 seconds=(sl.stop - sl.start) / fs))
    return rows, SIGNALS[:]


SIGNALS = []
HEAD = None                                                            # (clip_id, site) -> heading; None in pass 1


def run(job):
    SIGNALS.clear()
    out = one(job)
    return out if isinstance(out, tuple) else (out, [])


def main():
    cat = vimu.catalog()
    cat = cat[cat.task.eq("walk")]
    have = set(views().clip_id)
    jobs = [(r.clip_id, r.subject, r.task) for r in cat.itertuples() if r.clip_id in have]
    if len(sys.argv) > 1:
        jobs = jobs[:: int(sys.argv[1])]
    global HEAD
    stats = []
    with ProcessPoolExecutor(28) as pool:                               # pass 1: heading sums
        for out, _ in pool.map(run, jobs, chunksize=2):
            stats.extend(out)
    stats = pd.DataFrame(stats)
    HEAD, check = {}, []
    for (subject, site, camera), part in stats.groupby(["subject", "site", "camera"]):
        total = part.z_view.sum()
        for r in part.itertuples():
            rest = total - r.z_view
            if len(part) < 3 or abs(rest) == 0:
                continue
            HEAD[(r.clip_id, site)] = float(np.angle(rest))
        deg = lambda z: float(np.degrees(np.angle(z))) if abs(z) > 0 else np.nan
        unit = part.z_view / (part.z_view.abs() + 1e-30)
        check.append(dict(subject=subject, site=site, camera=camera, clips=len(part), seconds=part.seconds.sum(),
                          heading_view=deg(total), heading_gyro=deg(part.z_gyro.sum()), heading_multi=deg(part.z_multi.sum()),
                          heading_body=deg(part.z_body.sum()), consistency=float(abs(unit.mean()))))
    check = pd.DataFrame(check)
    with open(OUT / f"e_depth_heading{TAG}.pkl", "wb") as f:
        pickle.dump(dict(stats=stats, check=check), f)
    print("headings:", len(HEAD), "clip-sites of", len(stats), flush=True)
    rows, signals = [], []
    with ProcessPoolExecutor(28) as pool:                               # pass 2: scores (workers inherit HEAD)
        for k, (out, sig) in enumerate(pool.map(run, jobs, chunksize=2), 1):
            rows.extend(out)
            signals.extend(sig)
            if k % 200 == 0:
                print(k, len(jobs), flush=True)
    table = pd.DataFrame(rows)
    with open(OUT / f"e_depth{TAG}.pkl", "wb") as f:
        pickle.dump(table, f)
    with open(OUT / f"e_depth_signals{TAG}.pkl", "wb") as f:
        pickle.dump(signals, f)
    print(len(table), "rows,", table.subject.nunique(), "people")


if __name__ == "__main__":
    main()
