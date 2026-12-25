"""Experiment 22, step c. Plain statistics of the signal files themselves, one row per person and test.

For every clip of a set (the list the fall analysis used, <local>/recordings.csv), every site (15) and sensor type
(accelerometer, gyroscope), eight statistics that do not change when the sensor's axes are rotated:
  size            log RMS of the three-axis signal, 0.1-6 Hz
  size_slow       log RMS in 0.1-1 Hz
  size_mid        log RMS in 1-3 Hz
  size_fast       log RMS in 3-6 Hz
  rate_of_change  log RMS of the time derivative, up to 6 Hz
  centroid        power-weighted mean frequency, 0.3-6 Hz
  dominant        frequency of the largest spectral peak, 0.3-6 Hz
  regularity      largest autocorrelation of the three-axis signal at lags of 0.3-1.5 s
The clip mean and linear trend are removed first (this removes gravity from the accelerometer). Clips are averaged
within person and test with their durations as weights. No pretrained model and no event detection are involved.

    ~/fall_project/.venv/bin/python c_descriptors.py
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy.signal import detrend

from a_trace_signals import CLAUDE_TRY, SETS

OUT = CLAUDE_TRY / "private/clinical_information"
POSITIONS = ["Lumbar", "Sternum", "Forehead", "Left Upper Leg", "Right Upper Leg", "Left Lower Leg", "Right Lower Leg", "Left Foot", "Right Foot",
             "Left Upper Arm", "Right Upper Arm", "Left Wrist", "Right Wrist", "Left Hand", "Right Hand"]
STATISTICS = ["size", "size_slow", "size_mid", "size_fast", "rate_of_change", "centroid", "dominant", "regularity"]
COLUMNS = [f"{position}|{sensor}|{statistic}" for position in POSITIONS for sensor in ("acc", "gyr") for statistic in STATISTICS]


def statistics(x, fs):
    """x (samples, 3) -> the eight values."""
    x = detrend(x, axis=0, type="linear")
    n = len(x)
    window = np.hanning(n)
    spectrum = (np.abs(np.fft.rfft(x * window[:, None], axis=0)) ** 2).sum(1) * 2 / (fs * (window ** 2).sum())     # one-sided density, axes summed
    f = np.fft.rfftfreq(n, 1 / fs)
    df = f[1]

    def rms(low, high, weight=1.):
        keep = (f >= low) & (f < high)
        return np.sqrt((spectrum[keep] * weight).sum() * df) if keep.any() else np.nan

    keep = (f >= .3) & (f <= 6)
    total = spectrum[keep].sum()
    centroid = (spectrum[keep] * f[keep]).sum() / total if total > 0 else np.nan
    dominant = f[keep][spectrum[keep].argmax()] if total > 0 else np.nan
    ft = np.fft.rfft(x, n=2 * n, axis=0)
    ac = np.fft.irfft(np.abs(ft) ** 2, axis=0)[:n].sum(1)
    lags = slice(int(.3 * fs), min(int(1.5 * fs), n - 1))
    regularity = (ac[lags] / ac[0]).max() if ac[0] > 0 and lags.stop > lags.start else np.nan
    slow = f < 6
    jerk = np.sqrt((spectrum[slow & (f >= .1)] * (2 * np.pi * f[slow & (f >= .1)]) ** 2).sum() * df)
    scale = [rms(.1, 6), rms(.1, 1), rms(1, 3), rms(3, 6), jerk]
    return [np.log(v + 1e-9) for v in scale] + [centroid, dominant, regularity]


def clip(path):
    with h5py.File(path) as h:
        native = h["Native"]
        t = native["timestamps"][:]
        fs = 1 / np.median(np.diff(t))
        sensors = {g.attrs["position"]: g for g in native["Sensors"].values()}
        values = []
        for position in POSITIONS:
            for name in ("Accelerometer", "Gyroscope"):
                values += statistics(sensors[position][name][:].astype(float), fs)
    return values


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for key, s in SETS.items():
        records = pd.read_csv(s["local"] / "recordings.csv")
        assert records.path.map(lambda p: Path(p).is_relative_to(s["root"])).all()
        with ProcessPoolExecutor(16) as pool:
            values = np.array(list(pool.map(clip, records.path, chunksize=8)))
        frame = pd.DataFrame(values, columns=COLUMNS)
        frame.insert(0, "seconds", records.seconds.to_numpy())
        frame.insert(0, "task", records.task.to_numpy())
        frame.insert(0, "subject", records.subject.to_numpy())
        weighted = frame[COLUMNS].mul(frame.seconds, axis=0).where(frame[COLUMNS].notna())
        weights = frame[COLUMNS].notna().mul(frame.seconds, axis=0)
        keys = [frame.subject, frame.task]
        person = weighted.groupby(keys).sum(min_count=1) / weights.groupby(keys).sum()
        person.to_csv(OUT / f"descriptors_{key}.csv")
        print(key, "clips", len(frame), "person-tests", len(person), "missing values", int(person.isna().sum().sum()), "non-finite", int((~np.isfinite(person.to_numpy())).sum()))


if __name__ == "__main__":
    main()
