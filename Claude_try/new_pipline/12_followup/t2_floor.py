"""T2 restated in physical units: tracker noise as an acceleration, next to the worn signal in the same band.

My bars in PIPELINE.md (noise at most 0.03 pixel per frame, gain 0.9-1.1 from 0.01 pixel) were not tied to the
signal they protect, and 0.01 pixel is below what the recorder's compression keeps (02_tracker/codec.csv).
Here the bench noise of each tracker (02_tracker/bench.csv, pixels per frame, stimuli of 0.1 and 1 pixel) is turned
into an acceleration per band, assuming the step noise is white up to 15 Hz:
    a_noise(f1, f2) = sigma * fps * 2 pi * sqrt((f2^3 - f1^3) / (3 * fps / 2)) * metres per pixel
and compared with the worn accelerometer's RMS in that band (trunk sensors, median within person, mean over the
35 evaluation people). A ratio above 1 means the band is measurable by one patch at all.
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
import vimu
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BANDS = {'0.1-1 Hz': (0.1, 1.0), '1-3 Hz': (1.0, 3.0), '3-6 Hz': (3.0, 6.0)}
FPS = 30.0


def worn(row):
    c = vimu.load(row['clip_id'])
    fs, out = float(c['fs']), []
    for i in (0, 1, 2):
        ok = c['real_valid'][i] & np.isfinite(c['real_acc'][i]).all(1)
        sl = vimu.longest(ok)
        if sl.stop - sl.start < 2.5 * fs:
            continue
        for name, (lo, hi) in BANDS.items():
            x = vimu.band(c['real_acc'][i][sl].astype(float), fs, lo, hi)
            out.append(dict(subject=row['subject'], task=row['task'], band=name, rms=float(np.sqrt(np.mean(np.sum(x * x, 1))))))
    return out


if __name__ == '__main__':
    rows = vimu.catalog('evaluation').to_dict('records')
    with ProcessPoolExecutor(8) as pool:
        w = pd.DataFrame([x for part in pool.map(worn, rows, chunksize=8) for x in part])
    signal = w.groupby(['task', 'band', 'subject']).rms.median().groupby(['task', 'band']).mean().rename('worn_rms')
    scale = pd.read_csv(ROOT / '03_measurements/recorder/observations.csv').set_index('task').mm_px / 1000
    bench = pd.read_csv(ROOT / '02_tracker/bench.csv')
    noise = bench[bench.stimulus.isin([2, 3])].groupby(['method', 'px']).noise_px.first().unstack('px')
    rows = []
    for method in ['lk', 'cow', 'cow_lk', 'co', 'all']:
        for px in noise.columns:
            sigma = noise.loc[method, px]
            for (task, band), rms in signal.items():
                lo, hi = BANDS[band]
                floor = sigma * FPS * 2 * np.pi * np.sqrt((hi ** 3 - lo ** 3) / (3 * FPS / 2)) * scale[task]
                rows.append(dict(method=method, stimulus_px=px, task=task, band=band, noise_px_per_frame=sigma,
                                 noise_acc=floor, worn_rms=rms, signal_to_noise=rms / floor))
    t = pd.DataFrame(rows)
    t.to_csv(HERE / 't2_floor.csv', index=False)
    pd.set_option('display.width', 220)
    print((scale * 1000).round(2).to_string())
    print(signal.unstack('band').round(3).to_string())
    for px in noise.columns:
        print('stimulus', px, 'px; Lucas-Kanade noise', round(noise.loc['lk', px], 4))
        print(t[(t.method == 'lk') & (t.stimulus_px == px)].pivot(index='task', columns='band', values='signal_to_noise').round(1).to_string())
    print(t[(t.stimulus_px == 0.1)].pivot_table(index='method', columns='band', values='noise_acc', aggfunc='mean').round(4).to_string())
