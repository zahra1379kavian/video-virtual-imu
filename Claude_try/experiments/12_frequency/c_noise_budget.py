"""12c. Signal and noise of the body model, frequency by frequency, in millimetres and degrees.

For every site the worn and the virtual accelerometer are split into gravity and translation with each sensor's
own orientation (as in 01c). The virtual signal is re-simulated WITHOUT the 6 Hz low-pass, so its noise floor is
visible. Cross-spectra (2 s Hann windows) are pooled over a person's clips, which keeps the coherence bias small.

  coherence(f)            share of the worn translation's power that the virtual signal follows linearly
  worn displacement       worn translational acceleration / (2 pi f)^2: the motion that has to be measured
  virtual noise           the incoherent part of the virtual translation, also as displacement

The same is done for the gyroscope, expressed as an angle (degrees). Nothing is fitted except the report's
cross-half rotation. Uses worn data, so this is a diagnostic.
"""
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

import resim
import vimu

OUT = Path(os.environ["CLAUDE_TRY"]) / "tables/12_frequency"
NSEG = 256
UP = np.array([0.0, 0.0, 9.80665])
BANDS = [(0.5, 1.0), (1.0, 2.0), (2.0, 3.0), (3.0, 4.5), (4.5, 6.0), (6.0, 9.0)]


def gravity(quat):
    return Rotation.from_quat(quat[:, [1, 2, 3, 0]]).inv().apply(UP)


def spectra(x, y, fs):
    """Sum over 2 s windows and axes of |X|^2, |Y|^2 and conj(X) Y (one-sided density), and the window count."""
    win = np.hanning(NSEG)
    norm = fs * (win ** 2).sum()
    starts = range(0, len(x) - NSEG + 1, NSEG // 2)
    sxx = syy = sxy = 0
    for s in starts:
        a = np.fft.rfft((x[s:s + NSEG] - x[s:s + NSEG].mean(0)) * win[:, None], axis=0)
        b = np.fft.rfft((y[s:s + NSEG] - y[s:s + NSEG].mean(0)) * win[:, None], axis=0)
        sxx = sxx + (np.abs(a) ** 2).sum(1)
        syy = syy + (np.abs(b) ** 2).sum(1)
        sxy = sxy + (np.conj(a) * b).sum(1)
    return np.array([sxx, syy], float) * 2 / norm, np.asarray(sxy) * 2 / norm, len(starts)


def one(row):
    clip = vimu.load(row["clip_id"])
    fs = float(clip["fs"])
    sim = resim.simulate(clip, cutoff=None)
    out = []
    for i, name in enumerate(vimu.NAMES):
        ar, qr, av, qv = clip["real_acc"][i], clip["real_quat"][i], sim["acc"][i], sim["quat"][i]
        gr_, gv_ = clip["real_gyr"][i], sim["gyr"][i]
        ok = clip["real_valid"][i] & clip["body_valid"][i] & (np.linalg.norm(np.nan_to_num(qr), axis=1) > 0.5)
        for item in (ar, qr, av, gr_):
            ok &= np.isfinite(item).all(1)
        sl = vimu.longest(ok)
        if sl.stop - sl.start < 2 * NSEG:
            continue
        parts = dict(acc=(av[sl], ar[sl]), lin=(av[sl] - gravity(qv[sl]), ar[sl] - gravity(qr[sl])), gyr=(gv_[sl], gr_[sl]))
        fit = {k: (vimu.band(v[0], fs, 0.1, 6), vimu.band(v[1], fs, 0.1, 6)) for k, v in parts.items() if k != "lin"}
        middle = (sl.stop - sl.start) // 2
        halves = [slice(0, middle), slice(middle, sl.stop - sl.start)]
        for key, (x, y) in parts.items():
            ref = fit["gyr" if key == "gyr" else "acc"]
            total = [0, 0, 0]
            for train, test in (halves, halves[::-1]):
                q = vimu.rotation(ref[0][train], ref[1][train])
                if test.stop - test.start < NSEG:
                    continue
                s2, sxy, n = spectra(x[test] @ q, y[test], fs)
                total = [total[0] + s2, total[1] + sxy, total[2] + n]
            if total[2]:
                out.append((row["subject"], row["task"], name, key, total[0], total[1], total[2]))
    return out


if __name__ == "__main__":
    cat = vimu.catalog("evaluation")
    good = pd.read_csv(vimu.PRIVATE / "12_resim_check.csv")
    cat = cat[cat.clip_id.isin(good[good.reproduced].clip_id)]
    acc = {}
    with ProcessPoolExecutor(28) as pool:
        for part in pool.map(one, cat.to_dict("records"), chunksize=4):
            for subject, task, site, key, s2, sxy, n in part:
                a = acc.setdefault((subject, task, site, key), [0, 0, 0])
                a[0], a[1], a[2] = a[0] + s2, a[1] + sxy, a[2] + n
    f = np.fft.rfftfreq(NSEG, 1 / 128.0)
    rows = []
    for (subject, task, site, key), (s2, sxy, n) in acc.items():
        sxx, syy = s2 / n
        sxy = sxy / n
        coh = np.abs(sxy) ** 2 / np.maximum(sxx * syy, 1e-30)
        for k in range(1, len(f)):
            if f[k] > 15:
                break
            rows.append(dict(subject=subject, task=task, site=site, part=key, f=f[k], windows=n, coherence=coh[k],
                             worn_psd=syy[k], virt_psd=sxx[k], noise_psd=sxx[k] * (1 - coh[k]), gain=np.abs(sxy[k]) / max(syy[k], 1e-30)))
    table = pd.DataFrame(rows)
    table["group"] = table.site.map(dict(zip(vimu.NAMES, vimu.GROUP)))
    table.to_pickle(vimu.PRIVATE / "12c_noise_budget.pkl")
    # frequency-resolved summary: mean over people of the mean over a group's sites
    person = table.groupby(["task", "part", "group", "f", "subject"], observed=True)[["coherence", "worn_psd", "virt_psd", "noise_psd", "gain"]].mean()
    spec = person.groupby(["task", "part", "group", "f"], observed=True).mean().reset_index()
    spec.round(6).to_csv(OUT / "c_spectra_by_group.csv", index=False)
    # band-integrated amplitudes: translation as displacement (mm), gyroscope as angle (degrees)
    df = f[1] - f[0]
    out = []
    for (task, part, group, subject), g in table[table.part.isin(["lin", "gyr"])].groupby(["task", "part", "group", "subject"], observed=True):
        g = g.groupby("f")[["coherence", "worn_psd", "virt_psd", "noise_psd"]].mean().reset_index()
        w = 2 * np.pi * g.f.to_numpy()
        power = 4 if part == "lin" else 2
        unit = 1000.0 if part == "lin" else np.degrees(1.0)
        for lo, hi in BANDS:
            m = (g.f >= lo) & (g.f < hi)
            amp = lambda psd: unit * np.sqrt((psd[m] / w[m] ** power).sum() * df)
            out.append(dict(task=task, part=part, group=group, subject=subject, band=f"{lo:g}-{hi:g}",
                            worn=amp(g.worn_psd.to_numpy()), virtual=amp(g.virt_psd.to_numpy()), noise=amp(g.noise_psd.to_numpy()),
                            coherence=g.coherence[m].mean()))
    bands = pd.DataFrame(out)
    summary = bands.groupby(["task", "part", "group", "band"], observed=True)[["worn", "virtual", "noise", "coherence"]].mean().reset_index()
    summary["snr"] = summary.worn / summary.noise
    summary.round(4).to_csv(OUT / "c_noise_budget_bands.csv", index=False)
    pd.set_option("display.width", 250)
    for part, label in (("lin", "translation, displacement amplitude in mm (RMS per band)"), ("gyr", "rotation, angle amplitude in degrees (RMS per band)")):
        print("\n===", label)
        t = summary[summary.part.eq(part)].pivot_table(index=["task", "group"], columns="band", values=["worn", "noise", "coherence"])
        cols = [f"{lo:g}-{hi:g}" for lo, hi in BANDS]
        for v in ("worn", "noise", "coherence"):
            print(f"-- {v}")
            print(t[v][cols].round(3 if v != "coherence" else 2).to_string())
