"""Step D. Experiment 1: can a body segment's angular velocity be measured from image motion?

Measurement. In each camera view the similarity fit of a region's tracked points gives its rotation about that
camera's viewing direction between consecutive frames (rad / frame x 30 = rad / s). Two regions per site are compared:
the study's patch ("patch") and the whole body segment the sensor sits on ("segment", step B).
The viewing direction d (unit vector in the body model's world frame) comes from fitting a local camera to the body
model's 3D layout and the view's 2D keypoints; nothing is fitted to worn data. Camera clocks come from step C.

Estimate (video only). Body-model angular velocity in the world frame, with its component along each observed viewing
direction replaced above 0.5 Hz by the image measurement:
    w_est = w_body + delta,   delta = argmin sum_k weight_k (d_k . delta - e_k)^2 + 0.05 |delta|^2,
    e_k = highpass_0.5Hz(rate_k - w_body . d_k)
"single" uses the body-model camera only, "all" every camera that sees the region. The estimate is rotated back
into the virtual sensor frame with the body model's orientation and scored exactly like every other method in this
project: band-pass, cross-half rotation to the worn axes, correlation over the three axes (lib/vimu.py), after the
recording's video-to-IMU clock offset.

Out-of-plane axes from one camera ("affine", thorax and pelvis only). A rigid, roughly planar surface whose normal
is slanted to the line of sight changes shape in the image when it rotates out of the plane. With image axes a, b,
viewing direction f, plane slopes s_a = n.a / n.f and s_b = n.b / n.f (n = trunk normal from the body model's
joints) and image velocity gradient G (2x2 affine fit of the segment's points, per second):
    G11 - G22 = -w_b s_a - w_a s_b      G12 + G21 = w_a s_a - w_b s_b      G21 - G12 = 2 w_f + w_a s_a + w_b s_b
(the difference G11 - G22 removes the uniform scale change of approaching the camera). The two out-of-plane rates
are shrunk by S^2 / (S^2 + 0.05), S^2 = s_a^2 + s_b^2, because they are unobservable for a surface facing the camera.

Controls on the same samples: the body model alone (twin); an oracle in which the worn sensor's own component along
the same direction(s) is put in (what a perfect measurement of those directions would give).
Component check: image rate against the worn component along d, with the virtual-to-worn axis rotation fitted in the
0.1-1 Hz band only, so nothing is fitted in the band that is scored.

Bar fixed before scoring. Primary: three-axis gyroscope r at 3-6 Hz, all available cameras, full replacement, mean over
the nine head, trunk and arm sites, in walking and in sit-to-stand.
  pass     r >= 0.5 in both tasks
  partial  gain over the body model with a 95% interval above zero in both tasks, r < 0.5
  fail     otherwise
Exploratory: every participant has been used in earlier analyses of this project.
"""
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (TAG, OUT, SEGMENT_OF, camera, corr, despike, filled, highpass, load_tracks, quat, ramp, roll, sync,  # noqa: E402
                    to_clip, views, vimu)

BANDS = {"slow": (0.1, 1.0), "mid": (1.0, 3.0), "high": (3.0, 6.0)}
GAINS = (0.25, 0.5, 0.75, 1.0)
RIDGE, CROSS = 0.05, 0.5
MIN_POINTS = {"patch": 8, "segment": 12}


def rate(tr, t, kind, idx):
    if kind == "patch":
        angle, n = tr["deltas"][:, idx, 2].astype(float), tr["counts"][:, idx]
    else:
        angle, n = tr["seg"][:, idx, 6].astype(float), tr["seg_counts"][:, idx]
    r = despike(np.where(n >= MIN_POINTS[kind], angle, np.nan) * tr["fps"])
    return to_clip(tr["t_step"], r, t)


def affine_rates(tr, cam, clip, t, name, seg):
    """Angular velocity (world frame, rad/s) of the thorax or pelvis from one view's affine fit; NaN where unusable."""
    a_mat = tr["seg"][:, seg, 8:12].astype(float)
    ok = (tr["seg_counts"][:, seg] >= 30) & np.isfinite(a_mat).all(1)
    g = (a_mat - np.array([1.0, 0, 0, 1.0])) * tr["fps"]
    g[~ok] = np.nan
    d1 = to_clip(tr["t_step"], despike(g[:, 0] - g[:, 3]), t)
    d2 = to_clip(tr["t_step"], despike(g[:, 1] + g[:, 2]), t)
    rot = to_clip(tr["t_step"], despike(g[:, 2] - g[:, 1]), t)
    j = clip["body_joints"].astype(float)
    across = j[:, 16] - j[:, 17] if name == "sternum" else j[:, 1] - j[:, 2]
    up = j[:, 12] - j[:, 0]
    n = np.cross(across, up)
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    a, b, f = cam["axes"][:, 0], cam["axes"][:, 1], cam["forward"]
    nf = np.sum(n * f, axis=1)
    nf = np.where(np.abs(nf) < 0.3, np.nan, nf)                        # surface seen nearly edge-on: not used
    sa, sb = np.sum(n * a, axis=1) / nf, np.sum(n * b, axis=1) / nf
    s2 = sa ** 2 + sb ** 2
    wa = (-sb * d1 + sa * d2) / (s2 + 1e-9)
    wb = (-sa * d1 - sb * d2) / (s2 + 1e-9)
    wf = 0.5 * (rot - wa * sa - wb * sb)
    keep = s2 / (s2 + 0.05)
    return dict(wa=wa, wb=wb, wf=wf, keep=keep, a=a, b=b, f=f, slant=np.degrees(np.arctan(np.sqrt(s2))))


def solve(meas, key, T):
    lhs = np.tile(RIDGE * np.eye(3), (T, 1, 1))
    rhs = np.zeros((T, 3))
    for m in meas:
        lhs += m["w"][:, None, None] * np.einsum("ti,tj->tij", m["d"], m["d"])
        rhs += (m["w"] * m[key])[:, None] * m["d"]
    return np.linalg.solve(lhs, rhs[..., None])[..., 0]


def three_axis(est, worn, sl, fs):
    out = {}
    for label, (lo, hi) in BANDS.items():
        a, b = vimu.band(est[sl], fs, lo, hi), vimu.band(worn[sl], fs, lo, hi)
        s = vimu.scores(vimu.cross_half(a, b), b)
        out[label] = (s["r"], s["ratio"])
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
    rows = []
    for i, name in enumerate(vimu.NAMES):
        Rb, okq = quat(clip["body_quat"][i])
        body_s = clip["body_gyr"][i].astype(float)
        body_ok = clip["body_valid"][i] & okq & np.isfinite(body_s).all(1)
        body_s = np.nan_to_num(body_s)
        body_w = Rb.apply(body_s)
        worn = roll(clip["real_gyr"][i].astype(float), -lag)            # worn signal on the video clock
        worn_ok = roll(clip["real_valid"][i].astype(float), -lag) > 0.5
        worn_ok &= np.isfinite(worn).all(1)
        base_ok = body_ok & worn_ok
        if base_ok.sum() < vimu.MIN_SECONDS * fs:
            continue
        for kind in ("patch", "segment"):
            if kind == "segment" and name not in SEGMENT_OF:
                continue
            idx = i if kind == "patch" else SEGMENT_OF[name]
            meas = []
            for cam_name, is_main, tr, cam in cams:
                rho = rate(tr, t, kind, idx)
                valid = np.isfinite(rho)
                if valid.sum() < fs:
                    continue
                d = cam["forward"]
                d_s = Rb.inv().apply(d)
                meas.append(dict(camera=cam_name, main=is_main, d=d, d_s=d_s, rho=rho, valid=valid, w=ramp(valid, fs),
                                 scale=cam["scale"],
                                 e=highpass(filled(rho - np.sum(body_w * d, axis=1)), fs, CROSS),
                                 comp_body=np.sum(body_s * d_s, axis=1)))
            main = [m for m in meas if m["main"]]
            if not main:
                continue
            nviews = sum(m["valid"].astype(int) for m in meas)
            s1 = vimu.longest(base_ok & main[0]["valid"])
            if s1.stop - s1.start < vimu.MIN_SECONDS * fs:
                continue
            s2 = vimu.longest(base_ok & main[0]["valid"] & (nviews >= 2))
            has2 = s2.stop - s2.start >= vimu.MIN_SECONDS * fs
            # virtual-to-worn axis rotation from the slow band only (worn ~ body @ q)
            q = vimu.rotation(vimu.band(body_s[s1], fs, 0.1, 1.0), vimu.band(worn[s1], fs, 0.1, 1.0))
            for m in meas:
                m["comp_worn"] = np.sum(worn * (m["d_s"] @ q), axis=1)
                m["e_oracle"] = highpass(filled(np.where(worn_ok, m["comp_worn"] - m["comp_body"], np.nan)), fs, CROSS)
            for m in meas:                                              # the same component check for every camera
                sl = vimu.longest(base_ok & m["valid"])
                if sl.stop - sl.start < vimu.MIN_SECONDS * fs:
                    continue
                for label, (lo, hi) in BANDS.items():
                    target = vimu.band(m["comp_worn"][sl], fs, lo, hi)
                    image = vimu.band(m["rho"][sl], fs, lo, hi)
                    rows.append(dict(clip_id=clip_id, subject=subject, task=task, site=name, group=vimu.GROUP[i], kind=kind,
                                     stretch="per_view", band=label, seconds=(sl.stop - sl.start) / fs, camera=m["camera"],
                                     main=m["main"], px_per_m=float(np.median(m["scale"][sl])),
                                     comp_r_image=corr(image, target),
                                     comp_r_body=corr(vimu.band(m["comp_body"][sl], fs, lo, hi), target),
                                     comp_ratio_image=float(image.std() / (target.std() + 1e-12))))
            est = {"body": body_s}
            d_single, d_all = solve(main, "e", T), solve(meas, "e", T)
            for g in GAINS:
                est[f"single_g{g}"] = Rb.inv().apply(body_w + g * d_single)
                est[f"all_g{g}"] = Rb.inv().apply(body_w + g * d_all)
            extra = {}
            if kind == "segment" and name in ("sternum", "lumbar") and "body_joints" in clip:
                cam0 = next(c for c in cams if c[1])
                ar = affine_rates(cam0[2], cam0[3], clip, t, name, idx)
                parts = [ar["wf"], ar["keep"] * ar["wa"], ar["keep"] * ar["wb"]]
                dirs = [ar["f"], ar["a"], ar["b"]]
                shrink = [np.ones(T), ar["keep"], ar["keep"]]
                valid3 = np.isfinite(np.column_stack(parts)).all(1)
                if valid3[s1].mean() > 0.9:
                    delta = np.zeros((T, 3))
                    for p, d_, k_ in zip(parts, dirs, shrink):
                        err = highpass(filled(np.where(valid3, p - np.nan_to_num(k_) * np.sum(body_w * d_, axis=1), np.nan)), fs, CROSS)
                        delta += (ramp(valid3, fs) * err)[:, None] * d_
                    est["affine"] = Rb.inv().apply(body_w + delta)
                    for tag, d_, w_ in (("a", ar["a"], ar["wa"]), ("b", ar["b"], ar["wb"])):
                        d_s = Rb.inv().apply(d_)
                        extra[tag] = (w_, np.sum(worn * (d_s @ q), axis=1), np.sum(body_s * d_s, axis=1))
                    extra["slant"] = float(np.nanmedian(ar["slant"][s1]))
            est["oracle_single"] = Rb.inv().apply(body_w + solve(main, "e_oracle", T))
            est["oracle_all"] = Rb.inv().apply(body_w + solve(meas, "e_oracle", T))
            for stretch, sl in (("one_plus", s1), ("two_plus", s2)):
                if stretch == "two_plus" and not has2:
                    continue
                scored = {k: three_axis(v, worn, sl, fs) for k, v in est.items()}
                for label, (lo, hi) in BANDS.items():
                    row = dict(clip_id=clip_id, subject=subject, task=task, site=name, group=vimu.GROUP[i], kind=kind,
                               stretch=stretch, band=label, seconds=(sl.stop - sl.start) / fs,
                               views=float(np.mean(nviews[sl])), cameras="+".join(sorted(m["camera"] for m in meas)))
                    for k, v in scored.items():
                        row[f"r_{k}"], row[f"ratio_{k}"] = v[label]
                    if stretch == "one_plus":                           # component along the body-model camera's direction
                        m = main[0]
                        target = vimu.band(m["comp_worn"][sl], fs, lo, hi)
                        image = vimu.band(m["rho"][sl], fs, lo, hi)
                        row.update(comp_r_image=corr(image, target),
                                   comp_r_body=corr(vimu.band(m["comp_body"][sl], fs, lo, hi), target),
                                   comp_ratio_image=float(image.std() / (target.std() + 1e-12)),
                                   comp_rms_worn=float(target.std()))
                        for tag in ("a", "b"):                          # out-of-plane components from the affine fit
                            if tag in extra:
                                w_, target_, body_ = extra[tag]
                                target = vimu.band(target_[sl], fs, lo, hi)
                                image = vimu.band(filled(w_)[sl], fs, lo, hi)
                                row.update({f"comp_r_image_{tag}": corr(image, target),
                                            f"comp_r_body_{tag}": corr(vimu.band(body_[sl], fs, lo, hi), target),
                                            f"comp_ratio_image_{tag}": float(image.std() / (target.std() + 1e-12))})
                        if "slant" in extra:
                            row["slant"] = extra["slant"]
                    rows.append(row)
    return rows


def main():
    cat = vimu.catalog()
    cat = cat[cat.task.ne("sway")]
    have = set(views().clip_id)
    jobs = [(r.clip_id, r.subject, r.task) for r in cat.itertuples() if r.clip_id in have]
    if len(sys.argv) > 1:
        jobs = jobs[:: int(sys.argv[1])]
    rows = []
    with ProcessPoolExecutor(28) as pool:
        for k, out in enumerate(pool.map(one, jobs, chunksize=2), 1):
            rows.extend(out)
            if k % 200 == 0:
                print(k, len(jobs), flush=True)
    table = pd.DataFrame(rows)
    with open(OUT / f"d_rotation{TAG}.pkl", "wb") as f:
        pickle.dump(table, f)
    print(len(table), "rows,", table.subject.nunique(), "people")


if __name__ == "__main__":
    main()
