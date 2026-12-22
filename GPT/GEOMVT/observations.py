"""Read the study's AllTracker cache. Preserve its masks, clocks and spectral gains."""

import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from geometry import combine, correct_motion, fundamental, planar_support, sampson

ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / "sensor_reconstruction/track_fusion/experiments/reconstruction/study"
sys.path[:0] = [str(ROOT), str(STUDY)]

from standing_calibration import LUMBAR, m
from study_paths import TRACKING_CACHE

RIG_FILE = TRACKING_CACHE / "stage_6_7/results/camera_rigs.json"
SIGMA_PX = 5.0


@lru_cache(None)
def rigs():
    return json.loads(RIG_FILE.read_text())


def edges(row, cameras):
    """Use only direct, accepted pairs. Never chain through another camera."""
    for edge in rigs().get(row["subject"], {}).get("edges", []):
        if edge["accepted"] and {edge["a"], edge["b"]} <= set(cameras):
            yield edge


def inventory(catalog):
    """Upper bound before checking visibility, axes or simultaneous support."""
    rows = []
    for row in catalog.to_dict("records"):
        _, frames = m.cameras(row)
        n = frames.camera.nunique()
        pairs = len(list(edges(row, frames.camera)))
        rows.append(
            {
                "cohort": row["cohort"],
                "task": row["task"],
                "clips": 1,
                "two_views": n >= 2,
                "three_views": n >= 3,
                "direct_pair": pairs >= 1,
                "multiple_pairs": pairs >= 2,
            }
        )
    return pd.DataFrame(rows).groupby(["cohort", "task"]).sum().reset_index()


def landmarks_at(file, t):
    """Nearest synchronized RTMW-L hips and shoulders, omitting unsupported frames."""
    with np.load(file) as data:
        times = data["times"]
        idx = np.searchsorted(times, t).clip(1, len(times) - 1)
        idx -= abs(times[idx - 1] - t) < abs(times[idx] - t)
        xy = data["xy"][idx][:, [11, 12, 5, 6]].astype(float)
        xy[abs(times[idx] - t) > 0.51 / float(data["fps"])] = np.nan
    return xy


def rig_constraints(row, root, frames, cameras, t, valid, pixels):
    """Score actual labelled landmarks. Use a fixed local normal for patch motion."""
    files = {
        v.camera: root / "tracks" / (v.view_id + ".npz") for v in frames.itertuples()
    }
    pairs, diagnostics = [], []
    # Sample on the reference clock at about the track rate, not the IMU rate.
    stride = max(1, round(0.1 / np.median(np.diff(t))))
    for edge in edges(row, cameras):
        a, b = edge["a"], edge["b"]
        i, j = cameras.index(a), cameras.index(b)
        keep = (valid[i] & valid[j])[::stride]
        common = t[::stride][keep]
        ka, kb = (rigs()[row["subject"]]["cameras"][c]["K"] for c in (a, b))
        matrix = fundamental(ka, kb, np.asarray(edge["matrix"]))
        u, v = (landmarks_at(files[c], common) for c in (a, b))
        d2, _ = sampson(matrix, u, v)
        swapped, _ = sampson(matrix, u, v[:, [1, 0, 3, 2]])
        # Both hips must have simultaneous support to define a pelvis anchor.
        good = np.isfinite(d2[:, :2]).all(axis=1)
        if good.sum() < 24:
            continue
        centers = [np.median(p[good, :2].mean(axis=1), axis=0) for p in (u, v)]
        _, normal = sampson(matrix, *centers)
        if not np.isfinite(normal).all():
            continue
        residual = np.nanmedian(np.sqrt(d2))
        trust = np.exp(-((residual / SIGMA_PX) ** 2))
        pairs.append((i, j, normal, trust))
        motion = pixels[[i, j]][:, ::stride][:, keep]
        diagnostics.append(
            {
                "fit_px": edge["median_epipolar_px"],
                "standing_px": residual,
                "swapped_px": np.nanmedian(np.sqrt(swapped)),
                "trust": trust,
                "motion_rms_px": np.sqrt(np.mean(np.sum(motion**2, axis=-1))),
            }
        )
    return pairs, diagnostics


def spectral_gain(views, t, fs):
    """Same four-band attenuation as study.displacement, held fixed for every arm."""
    estimates, pair_weights = [], []
    for i, a in enumerate(views):
        for b in views[:i]:
            overlap = (a[2] >= b[2][0]) & (a[2] <= b[2][-1])
            if overlap.sum() < 24:
                continue
            rate = 1 / np.median(np.diff(a[2]))
            x, y = a[3][0][overlap], m.p.interp(a[2][overlap], b[2], b[3][0])
            power = m.p.powers(x, rate) + m.p.powers(y, rate)
            estimates.append(m.p.powers(x - y, rate) / np.maximum(power, 1e-20))
            pair_weights.append(a[1] * b[1])
    if estimates:
        frac = np.clip(np.average(estimates, axis=0, weights=pair_weights), 0, 1)
        w = np.array([v[1] for v in views])
        effective = w.sum() ** 2 / (w @ w)
        frac = frac / np.maximum(effective * (1 - frac) + frac, 1e-12)
    else:
        table = m.noise_shares()
        frac = table.reindex([LUMBAR]).iloc[0].fillna(table.median()).to_numpy()
    hz = np.fft.rfftfreq(len(t), 1 / fs)
    gain = np.ones_like(hz)
    for j, (lo, hi) in enumerate(m.p.BINS):
        gain[(hz >= lo) & (hz < hi)] = np.sqrt(1 - frac[j])
    return gain[:, None]


def displacements(row, base):
    root, frames = m.cameras(row)
    _, kin = m.fusion.body(row)
    lever, support, current = m.displacement(row, base, kin, root, frames)[LUMBAR]
    views = m.p.view_paths(
        row,
        frames=frames,
        background_root=root,
        track_folder=m.TRACKING,
        trackers=("alltracker",),
    )[LUMBAR]
    t = base["video_t"]
    cameras = [v[0] for v in views]
    weights = np.array([v[1] for v in views])
    valid = np.stack([(t >= v[2][0]) & (t <= v[2][-1]) for v in views])
    np.testing.assert_array_equal(valid.any(axis=0), support)
    axes = np.stack([v[5] for v in views])
    # Undo the study's per-view inverse to recover the filtered pixel displacements.
    paths = np.stack([m.p.interp(t, v[2], v[3][0]) for v in views])
    pixels = paths @ axes.transpose(0, 2, 1)
    pairs, diagnostics = rig_constraints(row, root, frames, cameras, t, valid, pixels)
    gain = spectral_gain(views, t, base["fs"])

    def fuse(obs=pixels, w=weights, joint=False):
        path = combine(obs, valid, axes, w, joint=joint)
        return np.fft.irfft(np.fft.rfft(path, axis=0) * gain, n=len(t), axis=0)

    np.testing.assert_allclose(fuse(), current, rtol=0, atol=1e-10)
    outputs = {"current": current}
    for name, guided in (("epi_full", False), ("epi_soft", True)):
        corrected = correct_motion(pixels, valid, pairs, guided=guided)
        outputs[name] = fuse(corrected) if pairs else current
    peer = planar_support(pixels, valid, axes)
    outputs["peer_mean"] = fuse(w=weights * peer)
    outputs["joint"] = fuse(joint=True)
    outputs["joint_peer"] = fuse(w=weights * peer, joint=True)
    # Control for agreement weighting alone. Compare Euclidean differences in
    # metres, retaining each view's average pixel scale but ignoring direction.
    scale = np.linalg.norm(axes, axis=(1, 2)) / np.sqrt(2)
    isotropic = scale[:, None, None] * np.eye(2)
    simple = planar_support(paths * scale[:, None, None], valid, isotropic)
    outputs["simple_mean"] = fuse(w=weights * simple)
    outputs["joint_simple"] = fuse(w=weights * simple, joint=True)
    return lever, support, outputs, diagnostics, len(views)
