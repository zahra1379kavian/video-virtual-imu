"""Waveform agreement of signal sets with the worn sensors, with the scoring of 03b_uncertainty/test.py (unchanged):
identical site windows for every method, frozen video-to-worn lag, cross-half rotation per method, bands of vimu.

Usage: waves.py PANEL NAME=FOLDER[@FALLBACK] ...   (body, rout and round2 are always included)
A set that has no file for a clip takes the file of FALLBACK (quiet-stance sets equal their base elsewhere);
clips that a set cannot supply at all are left out for every method.
Output: PANEL_waves.csv (region x band x method), PANEL_waves_task.csv, PANEL_waves_contrasts.csv
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

import vimu
from test import score, sources

HERE = Path(__file__).resolve().parent


def read(job):
    row, specs = job
    cid = row['clip_id']
    c = vimu.load(cid)
    out = []
    for sig in ('acc', 'gyr'):
        methods = sources(cid, c, sig)
        for name, folder, fallback in specs:
            path = Path(folder) / f'{cid}.npz'
            if not path.exists() and fallback:
                path = Path(fallback) / f'{cid}.npz'
            if not path.exists():
                return []
            with np.load(path) as f:
                methods[name] = f[sig].astype(float)
        df = pd.DataFrame(score(c, cid, methods, sig), columns='site region band method r ratio rmse fixed'.split())
        good = df.groupby(['site', 'band']).r.count()
        df = df.merge(good[good == df.method.nunique()].reset_index()[['site', 'band']], on=['site', 'band'])
        out.append(df.assign(subject=row['subject'], task=row['task'], clip_id=cid, signal=sig))
    return out


if __name__ == '__main__':
    panel = sys.argv[1]
    specs = []
    for arg in sys.argv[2:]:
        name, rest = arg.split('=')
        folder, _, fallback = rest.partition('@')
        specs.append((name, folder, fallback or None))
    rows = vimu.catalog('evaluation').to_dict('records')
    with ProcessPoolExecutor(8) as pool:
        parts = [d for part in pool.map(read, [(r, specs) for r in rows], chunksize=4) for d in part]
    df = pd.concat(parts, ignore_index=True)
    df.to_pickle(HERE / f'private/{panel}_waves.pkl')
    k = ['signal', 'task', 'region', 'band', 'method']
    g = df.groupby(k + ['subject'])[['r', 'fixed', 'ratio', 'rmse']].median()
    by_task = g.groupby(k).mean()
    by_task['people'] = g.r.groupby(k).count()
    by_task.to_csv(HERE / f'{panel}_waves_task.csv')
    p = g.groupby(['signal', 'region', 'band', 'method', 'subject']).mean()
    summary = p.groupby(['signal', 'region', 'band', 'method']).mean()
    summary['people'] = p.r.groupby(['signal', 'region', 'band', 'method']).count()
    summary.to_csv(HERE / f'{panel}_waves.csv')
    wide = p.r.unstack('method')
    names = list(wide.columns)
    rng = np.random.default_rng(5)
    cons = []
    for key, t in wide.groupby(level=['signal', 'region', 'band']):
        t = t.dropna()
        ix = rng.integers(len(t), size=(5000, len(t)))
        for a in names:
            for b in names:
                if a == b:
                    continue
                d = (t[a] - t[b]).to_numpy()
                lo, hi = np.quantile(d[ix].mean(1), [.025, .975])
                cons.append(dict(zip(['signal', 'region', 'band'], key)) | dict(candidate=a, comparator=b, people=len(t), delta=d.mean(), lo=lo, hi=hi))
    pd.DataFrame(cons).to_csv(HERE / f'{panel}_waves_contrasts.csv', index=False)
    pd.set_option('display.width', 250, 'display.max_rows', 500)
    print('clips', df.clip_id.nunique(), 'people', df.subject.nunique())
    for col in ('r', 'ratio'):
        print(col)
        print(summary.xs('acc')[col].unstack('method').round(3).to_string())
    print('gyr r')
    print(summary.xs('gyr').r.unstack('method').round(3).to_string())
