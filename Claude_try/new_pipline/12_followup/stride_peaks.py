"""Stride times on short clips from the shank gyroscope's mid-swing peaks, for worn and virtual sensors alike.

Why a second detector: the study extractor needs initial contact, toe-off and a straight-walking lane inside the
clip. On the clips it finds 46% of the reference strides from the virtual sensors and 64% from the worn sensors,
and 13-34% of what it finds is not a reference stride (strides_detection.csv). A stride can also be timed from one
event per cycle: the peak of shank angular velocity in mid-swing, the largest and most regular event of the cycle
(the event used as cycle marker in shank-gyroscope gait analysis). Stride time is the interval between two
successive peaks of the same shank.

Per clip, shank and source (no worn data are used for a virtual source, no task label):
  1 gyroscope low-pass 5 Hz, projected on its main axis (the sensor's mounting is not assumed); sign so that the
    large excursions are positive
  2 stride period T0 from the autocorrelation (0.7-2.0 s)
  3 peaks at least 0.6 T0 apart, higher than half the 95th percentile; time refined by a parabola through the peak
  4 an interval is a stride if it lies in 0.7-1.4 T0 (drops skipped and doubled peaks)
Output: private/strides/<NAME>_peaks.csv.gz with the same columns as strides.py (feature 'stride_time').
Usage: stride_peaks.py NAME[:FOLDER] ...   worn and body come from the clip cache.
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, find_peaks, sosfiltfilt

import sync
import vimu

HERE = Path(__file__).resolve().parent
OUT = HERE / 'private/strides'
SHANK = {'left': 5, 'right': 6}


EVENT = 'peak'      # 'peak': mid-swing maximum; 'zero': the downward zero crossing that ends the swing


def strides(gyr, t, fs):
    """Peak times and stride intervals of one shank. gyr (T, 3) on a contiguous stretch."""
    if len(gyr) < 2.5 * fs or not np.isfinite(gyr).all():
        return []
    g = sosfiltfilt(butter(2, 5.0, fs=fs, output='sos'), gyr - gyr.mean(0), axis=0)
    axis = np.linalg.eigh(np.cov(g.T))[1][:, -1]
    s = g @ axis
    if np.mean(s ** 3) < 0:
        s = -s
    z = s - s.mean()
    ac = np.correlate(z, z, 'full')[len(z) - 1:]
    lo, hi = int(0.7 * fs), min(int(2.0 * fs), len(z) - 1)
    if hi <= lo + 2 or ac[0] <= 0:
        return []
    period = (lo + int(np.argmax(ac[lo:hi]))) / fs
    top = np.percentile(s, 95)
    peaks, _ = find_peaks(s, distance=max(1, int(0.6 * period * fs)), height=0.5 * top, prominence=0.3 * top)
    times = []
    for p in peaks:
        if EVENT == 'zero':
            stop = min(len(s), p + int(0.6 * period * fs))
            below = np.flatnonzero(s[p:stop] <= 0)
            if len(below) and below[0] > 0:
                k = p + below[0]
                times.append(t[k - 1] + (t[k] - t[k - 1]) * s[k - 1] / (s[k - 1] - s[k]))
            continue
        if 0 < p < len(s) - 1:
            a, b, c = s[p - 1], s[p], s[p + 1]
            shift = 0.5 * (a - c) / (a - 2 * b + c) if (a - 2 * b + c) != 0 else 0.0
            times.append(t[p] + shift * (t[p + 1] - t[p]))
    out = []
    for a, b in zip(times[:-1], times[1:]):
        if 0.7 * period <= b - a <= 1.4 * period:
            out.append((a, b, b - a))
    return out


def one(job):
    row, specs = job
    cid = row['clip_id']
    c = vimu.load(cid)
    fs = float(c['fs'])
    video_t = c['video_t'].astype(float)
    lag = sync.lag_samples(cid, fs) / fs
    rows = []
    for name, folder in specs:
        if name == 'worn':
            gyr, valid, shift = c['real_gyr'], c['real_valid'], lag
        elif name == 'body':
            gyr, valid, shift = c['body_gyr'], c['body_valid'], 0.0
        else:
            path = Path(folder) / f'{cid}.npz'
            if not path.exists():
                continue
            with np.load(path) as f:
                gyr = f['gyr']
            valid, shift = c['body_valid'], 0.0
        base = dict(source=name + '_' + EVENT + 's', clip_id=cid, subject=row['subject'], status='ok',
                    clip_start=video_t[0], clip_end=video_t[-1], lag_s=lag)
        found = False
        for side, i in SHANK.items():
            ok = valid[i] & np.isfinite(gyr[i]).all(1)
            sl = vimu.longest(ok)
            for a, b, d in strides(gyr[i][sl].astype(float), video_t[sl], fs):
                rows.append(base | dict(feature='stride_time', side=side, value=d, start=a - shift, end=b - shift))
                found = True
        if not found:
            rows.append(base | dict(feature='none'))
    return rows


if __name__ == '__main__':
    import os
    EVENT = os.environ.get('STRIDE_EVENT', 'peak')
    specs = [tuple((arg.split(':', 1) + [None])[:2]) for arg in sys.argv[1:]]
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [(r, specs) for r in vimu.catalog().query("task=='walk'").to_dict('records')]
    with ProcessPoolExecutor(10) as pool:
        table = pd.DataFrame([x for part in pool.map(one, jobs, chunksize=8) for x in part])
    for name, part in table.groupby('source'):
        part.to_csv(OUT / f'{name}.csv.gz', index=False)
        s = part[part.feature.eq('stride_time')]
        print(name, 'clips', part.clip_id.nunique(), 'with strides', s.clip_id.nunique(), 'strides', len(s), flush=True)
