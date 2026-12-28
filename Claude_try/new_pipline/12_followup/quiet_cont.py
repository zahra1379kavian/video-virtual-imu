"""Quiet-stance term with a weight that grows with measured stillness. No task label, no worn data.

quiet.py switches the term on only where the body is upright and slower than 0.05 m/s for 10 s without a break.
That rule opened in standing recordings only, so it could be read as a task switch. Here the same physics is
applied through a continuous weight, so a short pause inside any movement is treated like quiet stance.

Definition (set on 28 Dec 2026 before any scoring of this variant; the hard gate's results were known):
  speed     v(t): the largest of the two feet's and the lumbar's speed in the body model, 1 Hz low-pass (as quiet.py)
  upright   lumbar higher than 0.45 x body height above the lower foot (as quiet.py)
  weight    w(t) = upright x clip((V1 - v) / (V1 - V0), 0, 1), V0 = 0.05 m/s (quiet.py's limit), V1 = 0.10 m/s.
            Full weight at quiet-stance sway speed, none at twice that speed.
  stretch   a run with w > 0 of at least MIN = 2 s: one period of the 0.5 Hz crossover sqrt(g / h) / (2 pi), below
            which the accelerometer is mostly gravity seen through the lean. A shorter run cannot hold one cycle
            of the band the term is for. The 0.5 s end ramps of quiet.py are kept.
  band      tracked displacement from max(0.1, 1 / L) to 6 Hz for a stretch of L seconds: one full cycle of the
            lowest frequency must fit. At L = 10 s or more this is quiet.py's 0.1-6 Hz.
Inside a stretch the three trunk accelerometers become (1 - w) x input + w x pendulum signal, exactly as in
quiet.py. Gyroscope, limb sensors and everything outside the stretches are unchanged.
"""
import numpy as np

import quiet
import sway

V0, V1, MIN = 0.05, 0.10, 2.0
CROSSOVER = lambda h: np.sqrt(sway.G / h) / (2 * np.pi)


def weight(clip, height_m):
    """w (T,) in [0, 1], the list of stretches (sample slices) and the speed v (T,)."""
    fs = float(clip['fs'])
    pos = clip['body_pos'].astype(float)
    T = pos.shape[1]
    if T < MIN * fs or not np.isfinite(pos).all():
        return np.zeros(T), [], np.full(T, np.nan)
    smooth = quiet.lowpass(pos.transpose(1, 0, 2).reshape(T, -1), fs).reshape(T, 15, 3)
    speed = np.linalg.norm(np.gradient(smooth, 1 / fs, axis=0), axis=2)
    floor = np.minimum(smooth[:, quiet.FEET[0], 2], smooth[:, quiet.FEET[1], 2])
    upright = smooth[:, 0, 2] - floor > quiet.UPRIGHT * height_m
    v = speed[:, list(quiet.FEET) + [0]].max(1)
    w = np.clip((V1 - v) / (V1 - V0), 0.0, 1.0) * upright
    edges = np.flatnonzero(np.diff(np.r_[False, w > 0, False]))
    q, stretches = np.zeros(T), []
    n = int(quiet.RAMP * fs)
    for a, b in zip(edges[::2], edges[1::2]):
        if (b - a) < MIN * fs:
            continue
        k = np.arange(b - a)
        ramp = 0.5 - 0.5 * np.cos(np.pi * np.minimum(1, np.minimum(k + 1, k[::-1] + 1) / n))
        q[a:b] = w[a:b] * ramp
        stretches.append(slice(int(a), int(b)))
    return q, stretches, v


def apply(clip, clip_id, height_m, acc, denoise=True):
    """acc (15, T, 3) in the body model's nominal sensor frames -> weighted signal, weight and a note."""
    q, stretches, _ = weight(clip, height_m)
    out = acc.astype(float).copy()
    fs = float(clip['fs'])
    t = clip['video_t'].astype(float)
    note = dict(gated=float(q.mean()), stretches=len(stretches), views=0, replaced=0.0, noise_share=np.nan)
    used = np.zeros(len(t))
    for sl in stretches:
        seconds = (sl.stop - sl.start) / fs
        band = (max(quiet.BAND[0], 1.0 / seconds), quiet.BAND[1])
        window = (t[sl.start], t[sl.stop - 1])
        disp, n, share = quiet.displacement(clip_id, height_m, t, window, band, denoise, fs, min_frames=int(MIN * 30) - 2)
        note['views'] = max(note['views'], n)
        if np.isfinite(share):
            note['noise_share'] = share
        if not n:
            continue
        sim = quiet.pendulum(clip, disp, sl)
        for i in quiet.TRUNK:
            ok = np.isfinite(sim[i]).all(1)
            w = (q[sl] * ok)[:, None]
            out[i, sl] = (1 - w) * out[i, sl] + w * np.where(ok[:, None], sim[i], 0.0)
            if i == 0:
                used[sl] = w[:, 0]
    note['replaced'] = float(used.mean())
    return out, q, note
