"""Fold-aware post-processing shared by every method: mount rotation, full-signal assembly, spectral equalisation.

A method's folder private/pred/<name>/ holds, per clip, `dyn` (T, 90): accelerometer then gyroscope, site-major,
in the worn sensors' frame, without the part below 0.1 Hz. This module adds
  acc, gyr (15, T, 3)   full signals: the body model's slow part (rotated by the mount) plus `dyn`
  quat (15, T, 4)       the body model's orientation re-expressed for the rotated sensor frame (w, x, y, z)
so that the study's feature extractor can read them like any other virtual IMU.

Leakage rule: whatever is fitted for a test person (mount rotations, equalisation gains) uses other people only.
For the explore folds the gains come from the other folds' out-of-fold predictions; for the confirmation people
they come from the explore folds' out-of-fold predictions.
"""
import argparse
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfiltfilt
from scipy.spatial.transform import Rotation

import dataset
import splits
import vimu

TASKS = vimu.TASKS
PRED = vimu.PRIVATE / "pred"
EDGES = np.array([0.1, 0.5, 1.0, 2.0, 3.0, 4.5, 6.0, 12.0])        # equalisation bands (Hz)
# CLAUDE_TRY_STAGES=v4 (experiment 17b): spectral gains are applied to an odd-reflected extension of the clip and
# band power is measured after detrending under a Hann window. The original stages multiply the spectrum of the
# bare clip, which treats it as periodic: the jump between its last and first sample then rings into both ends.
# The frozen recipe of experiment 08 keeps the original behaviour (variable unset).
import os
PADDED = os.environ.get("CLAUDE_TRY_STAGES", "") == "v4"
PAD_SECONDS = 3.0


def padded(x, fs):
    n = int(min(PAD_SECONDS * fs, len(x) - 1))
    return np.pad(x, ((n, n), (0, 0)), mode="reflect", reflect_type="odd"), n


def nearest_rotation(m):
    left, _, right = np.linalg.svd(m)
    left[:, -1] *= np.sign(np.linalg.det(left @ right))
    return left @ right


def fit_mounts(train, source="body"):
    """(task, site) rotation taking virtual axes to worn axes (row vectors: worn = virtual @ M).

    source="rout" fits it on the routed export instead of the body model. The two differ only in standing,
    where the routed signal is the tracked tilt: there the fit also absorbs the tilt-sign reversal that the
    report documents (a half turn about the vertical), which a per-clip rotation hides.
    """
    base = 0 if source == "body" else 90
    total = np.zeros((len(TASKS), 15, 3, 3))
    for d in train:
        k = TASKS.index(d["task"])
        for s in range(15):
            for offset in (0, 45):
                x = d["x_dyn"][:, base + offset + 3 * s: base + offset + 3 * s + 3].astype(float)
                y = d["y_dyn"][:, offset + 3 * s: offset + 3 * s + 3].astype(float)
                total[k, s] += x.T @ y / np.sqrt((x * x).sum() * (y * y).sum() + 1e-30)
    return np.array([[nearest_rotation(total[k, s]) for s in range(15)] for k in range(len(TASKS))])


def mounted(d, mounts, source="body"):
    """Body (or routed) acc and gyro dynamic part (T, 90) rotated into the worn frame."""
    k = TASKS.index(d["task"])
    block = slice(0, 90) if source == "body" else slice(90, 180)
    x = d["x_dyn"][:, block].astype(float).reshape(len(d["x_dyn"]), 2, 15, 3)
    return np.einsum("tgsi,sij->tgsj", x, mounts[k]).reshape(len(x), 90)


def slow_part(x, fs):
    """What the 0.1 Hz high-pass of the target removes (mean and drift)."""
    x = np.asarray(x, float)
    hp = sosfiltfilt(butter(2, dataset.LO, btype="highpass", fs=fs, output="sos"), x - x.mean(axis=0), axis=0)
    return x - hp


def assemble(clip, task, dyn, mounts):
    """Full accelerometer, gyroscope and orientation in the mounted frame for one clip."""
    fs = float(clip["fs"])
    k = TASKS.index(task)
    acc, gyr, quat = np.empty((15, len(dyn), 3)), np.empty((15, len(dyn), 3)), np.empty((15, len(dyn), 4))
    standing = PADDED and task == "sway"
    for s in range(15):
        m = mounts[k, s]
        if standing:
            # Second round (experiment 15d): in standing the body model's drift below 0.1 Hz is as large as the whole
            # sway signal (lumbar: 0.08-0.09 m/s^2) and leaks into the scored band and into every magnitude feature.
            # Only the clip mean is kept: gravity in the sensor's average orientation, and no rotation.
            acc[s] = np.nanmean(clip["body_acc"][s].astype(float) @ m, axis=0) + dyn[:, 3 * s: 3 * s + 3]
            gyr[s] = dyn[:, 45 + 3 * s: 45 + 3 * s + 3]
        else:
            acc[s] = slow_part(clip["body_acc"][s].astype(float) @ m, fs) + dyn[:, 3 * s: 3 * s + 3]
            gyr[s] = slow_part(clip["body_gyr"][s].astype(float) @ m, fs) + dyn[:, 45 + 3 * s: 45 + 3 * s + 3]
        rot = Rotation.from_quat(clip["body_quat"][s][:, [1, 2, 3, 0]]) * Rotation.from_matrix(m)
        quat[s] = rot.as_quat()[:, [3, 0, 1, 2]]
    return acc.astype(np.float32), gyr.astype(np.float32), quat.astype(np.float32)


def plans(data, confirm=False):
    """Yield (label, training items, test items) exactly as the runners split them."""
    split = splits.people()
    by_role = {role: [d for d in data if d["subject"] in members] for role, members in split.items()}
    if confirm:
        yield "confirm", by_role["explore"] + by_role["development"], by_role["confirm"]
        return
    for fold, (train_people, test_people) in enumerate(splits.folds(split["explore"])):
        train = [d for d in by_role["explore"] if d["subject"] in train_people] + by_role["development"]
        yield f"fold{fold}", train, [d for d in by_role["explore"] if d["subject"] in test_people]


def read_dyn(name, clip_id):
    path = PRED / name / f"{clip_id}.npz"
    if not path.exists():
        return None
    with np.load(path) as f:
        return f["dyn"].astype(float)


def write(name, clip_id, dyn, full=None):
    folder = PRED / name
    folder.mkdir(parents=True, exist_ok=True)
    data = dict(dyn=dyn.astype(np.float32))
    if full is not None:
        data.update(acc=full[0], gyr=full[1], quat=full[2])
    np.savez_compressed(folder / f"{clip_id}.npz", **data)


def band_power(x, fs):
    """Power of (T, 90) in each equalisation band, summed over the three axes of each site and signal: (30, bands)."""
    f = np.fft.rfftfreq(len(x), 1 / fs)
    if PADDED:
        from scipy.signal import detrend
        w = np.hanning(len(x))[:, None]
        p = (np.abs(np.fft.rfft(detrend(x, axis=0) * w, axis=0)) ** 2).reshape(len(f), 30, 3).sum(2) / (w ** 2).sum()
    else:
        p = (np.abs(np.fft.rfft(x - x.mean(0), axis=0)) ** 2).reshape(len(f), 30, 3).sum(2) / len(x)
    return np.stack([p[(f >= lo) & (f < hi)].sum(0) for lo, hi in zip(EDGES[:-1], EDGES[1:])], axis=1)


def band_cross(x, y, fs):
    """Real part of the cross-power of two (T, 90) signals per equalisation band, summed over axes: (30, bands)."""
    from scipy.signal import detrend
    f = np.fft.rfftfreq(len(x), 1 / fs)
    w = np.hanning(len(x))[:, None]
    a, b = (np.fft.rfft(detrend(v, axis=0) * w, axis=0) for v in (x, y))
    p = np.real(np.conj(a) * b).reshape(len(f), 30, 3).sum(2) / (w ** 2).sum()
    return np.stack([p[(f >= lo) & (f < hi)].sum(0) for lo, hi in zip(EDGES[:-1], EDGES[1:])], axis=1)


def fit_wiener(pairs, floor=0.05, limit=3.0):
    """Least-squares gain per task, site, signal and band: cross-power with the worn signal over own power.

    Unlike fit_gains this does not restore the worn amount of motion: a band the signal follows poorly is turned down.
    It gives the band weighting with the best waveform agreement; the overall size is set afterwards (transplant).
    """
    num = np.zeros((len(TASKS), 30, len(EDGES) - 1))
    den = np.zeros_like(num)
    for task, pred, worn, fs in pairs:
        k = TASKS.index(task)
        num[k] += band_cross(pred, worn, fs)
        den[k] += band_power(pred, fs)
    return np.clip(num / np.maximum(den, 1e-30), floor, limit)


def fit_gains(pairs, limit=3.0):
    """pairs: list of (task, predicted dyn, worn dyn, fs). Returns (task, 30, bands) amplitude gains."""
    num = np.zeros((len(TASKS), 30, len(EDGES) - 1))
    den = np.zeros_like(num)
    for task, pred, worn, fs in pairs:
        k = TASKS.index(task)
        num[k] += band_power(worn, fs)
        den[k] += band_power(pred, fs)
    return np.clip(np.sqrt(num / np.maximum(den, 1e-30)), 1.0 / limit, limit)


def equalise(dyn, gains, fs, strength=1.0, top=6.0):
    """Zero-phase reshaping of each site's spectrum: gain interpolated over log-frequency between band centres.

    Nothing is changed above `top` Hz: the body model is low-passed at 6 Hz, so anything created there would
    be amplified filter residue, not motion. Gains are also capped when they are fitted (fit_gains).
    """
    if PADDED:
        wide, k = padded(dyn, fs)
        return _equalise(wide, gains, fs, strength, top)[k: k + len(dyn)]
    return _equalise(dyn, gains, fs, strength, top)


def _equalise(dyn, gains, fs, strength=1.0, top=6.0):
    n = len(dyn)
    f = np.fft.rfftfreq(n, 1 / fs)
    used = EDGES[1:] <= top + 1e-9
    centres = np.log(np.sqrt(EDGES[:-1] * EDGES[1:]))[used]
    spec = np.fft.rfft(dyn, axis=0)
    out = np.empty_like(spec)
    logf = np.log(np.maximum(f, 1e-3))
    for j in range(30):
        g = np.exp(strength * np.interp(logf, centres, np.log(gains[j][used])))
        g[f > top] = 1.0
        out[:, 3 * j: 3 * j + 3] = spec[:, 3 * j: 3 * j + 3] * g[:, None]
    return np.fft.irfft(out, n=n, axis=0)


def transplant_broadband(shape, reference, fs, cap=4.0, top=6.0):
    """One gain per site and signal: total 0.1-6 Hz power of `shape` set to that of `reference`.

    Used where the reference's spectrum is itself not trustworthy (standing: tracked tilt carries no motion above
    about 1 Hz), so only its overall amount of motion is taken and the spectral shape stays with `shape`.
    """
    used = EDGES[1:] <= top + 1e-9
    gain = np.sqrt(band_power(reference, fs)[:, used].sum(1) / np.maximum(band_power(shape, fs)[:, used].sum(1), 1e-30))
    return shape * np.repeat(np.clip(gain, 1.0 / cap, cap), 3)


def transplant(shape, reference, fs, cap=4.0, top=6.0):
    """Keep the waveform of `shape`, take the amount of motion per band from `reference`, clip by clip.

    The learned translator predicts an average response, which pulls every person towards the group; the
    physically simulated signal keeps how much each person moves. For each site and signal, the translator's
    power in each band is rescaled to the reference signal's power in that band (three axes together).
    """
    used = EDGES[1:] <= top + 1e-9
    centres = np.log(np.sqrt(EDGES[:-1] * EDGES[1:]))[used]
    gain = np.sqrt(band_power(reference, fs)[:, used] / np.maximum(band_power(shape, fs)[:, used], 1e-30))
    gain = np.clip(gain, 1.0 / cap, cap)
    full_length, k = len(shape), 0
    if PADDED:
        shape, k = padded(shape, fs)
    n = len(shape)
    f = np.fft.rfftfreq(n, 1 / fs)
    spec = np.fft.rfft(shape, axis=0)
    logf = np.log(np.maximum(f, 1e-3))
    for j in range(30):
        g = np.exp(np.interp(logf, centres, np.log(gain[j])))
        g[f > top] = 1.0
        spec[:, 3 * j: 3 * j + 3] *= g[:, None]
    return np.fft.irfft(spec, n=n, axis=0)[k: k + full_length]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["assemble", "equalise", "combine", "mount", "transplant", "route", "wiener", "crossover"])
    parser.add_argument("--src", required=True, help="method folder; for combine: acc_method,gyr_method; for transplant: shape_method,amplitude_method")
    parser.add_argument("--dst")
    parser.add_argument("--strength", type=float, default=1.0)
    parser.add_argument("--cap", type=float, default=3.0, help="largest and 1/smallest amplitude gain")
    parser.add_argument("--source", default="rout", help="for mount: body or rout")
    parser.add_argument("--bands", default="per-band", choices=["per-band", "broadband", "broadband-standing"],
                        help="for transplant: match power per band, in total, or in total for standing clips only")
    parser.add_argument("--sway-gyr", help="for combine: take the gyroscope of standing clips from this method")
    parser.add_argument("--hz", type=float, default=0.5, help="for crossover: frequency at which the two sources are joined")
    parser.add_argument("--confirm", action="store_true")
    args = parser.parse_args()
    data = dataset.load()
    if args.action in ("equalise", "wiener"):
        # out-of-fold predictions of explore people, by fold, for cross-fitted gains
        fold_of, oof = {}, {}
        for label, _, test in plans(data):
            for d in test:
                pred = read_dyn(args.src, d["clip_id"])
                if pred is not None:
                    fold_of[d["clip_id"]] = label
                    oof[d["clip_id"]] = (d["task"], pred, d["y_dyn"].astype(float), d["fs"])
    for label, train, test in plans(data, args.confirm):
        mounts = fit_mounts(train)
        source_mounts = fit_mounts(train, args.source) if args.action == "mount" else None
        if args.action == "equalise":
            gains = fit_gains([v for cid, v in oof.items() if fold_of[cid] != label], args.cap)
        if args.action == "wiener":
            gains = fit_wiener([v for cid, v in oof.items() if fold_of[cid] != label], limit=args.cap)
        for d in test:
            clip = vimu.load(d["clip_id"])
            if args.action == "mount":
                dyn = mounted(d, source_mounts, args.source)
            elif args.action == "transplant":
                a, ref = (read_dyn(n, d["clip_id"]) for n in args.src.split(","))
                if a is None or ref is None:
                    continue
                broadband = args.bands == "broadband" or (args.bands == "broadband-standing" and d["task"] == "sway")
                dyn = (transplant_broadband if broadband else transplant)(a, ref, d["fs"])
            elif args.action == "crossover":             # --src slow_method,fast_method: complementary zero-phase split at --hz
                a, b = (read_dyn(n, d["clip_id"]) for n in args.src.split(","))
                if a is None or b is None:
                    continue
                sos = butter(2, args.hz, fs=d["fs"], output="sos")
                dyn = sosfiltfilt(sos, a, axis=0) + b - sosfiltfilt(sos, b, axis=0)
            elif args.action == "route":                 # --src moving_method,standing_method: one source per kind of task
                a, b = (read_dyn(n, d["clip_id"]) for n in args.src.split(","))
                dyn = b if d["task"] == "sway" else a
                if dyn is None:
                    continue
            elif args.action == "combine":
                a, g = (read_dyn(n, d["clip_id"]) for n in args.src.split(","))
                if args.sway_gyr and d["task"] == "sway":
                    g = read_dyn(args.sway_gyr, d["clip_id"])
                if a is None or g is None:
                    continue
                dyn = np.concatenate([a[:, :45], g[:, 45:]], axis=1)
            else:
                dyn = read_dyn(args.src, d["clip_id"])
                if dyn is None:
                    continue
                if args.action in ("equalise", "wiener"):
                    dyn = equalise(dyn, gains[TASKS.index(d["task"])], d["fs"], args.strength)
            write(args.dst or args.src, d["clip_id"], dyn, assemble(clip, d["task"], dyn, mounts))
        print(args.action, args.src, "->", args.dst or args.src, label, len(test), flush=True)


if __name__ == "__main__":
    main()
