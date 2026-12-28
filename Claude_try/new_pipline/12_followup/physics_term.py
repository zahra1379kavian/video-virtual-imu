"""The physics term as an error budget, and its behaviour on short stretches. Exploratory; evaluation people reused.

An accelerometer on a body that leans by a small angle reads, along a horizontal sensor axis,
    f = D'' - g * lean,
and for a rigid stick about the ankles lean = D / h, so f = D'' - (g / h) D. For a sway at frequency f0 the
gravity term is (g / h) / (2 pi f0)^2 times the translation term. The two are equal at the crossover
    fc = sqrt(g / h) / (2 pi)      (0.50 Hz at h = 1 m).
Below fc the sensor is mostly a lean meter, above it mostly a translation sensor. Four measurements follow.
Definitions were written here on 28 Dec 2026 before any of them was scored. Two corrections were made after the
first run and are part of what is reported: (1) "terms" had scored the first and last 0.5 s of each stretch, which
the term hands back to the body (quiet.py's ramp); double differentiation leaves a spike there, so those ends are
now left out, and the pipeline's own signal is added as a check ("shipped", equal to "both"). (2) "windows"
returned nothing because a window's first samples have no track yet; it now scores the longest valid run of a
window and applies the term's own end ramps, as the pipeline would for a pause of that length.

  budget   worn sensors only, standing clips. Lean from the integrated worn gyroscope, so the gravity term
           -lean x g needs no accelerometer. Per band: the gravity term's amplitude as a share of the worn
           accelerometer's horizontal amplitude, their correlation, and the stick's prediction
           (g / h) / ((2 pi f0)^2 + g / h) at the band's geometric centre.
  terms    virtual against worn, standing clips, the stretch of quiet.py: the refined body's accelerometer, and the
           tracked displacement turned into (a) the gravity term alone, (b) the translation term alone, (c) both.
           Scoring as everywhere else: band-pass, rotation fitted on one half and applied to the other, per method.
  windows  the term applied to short windows cut from the standing stretches, each treated as a separate pause:
           2, 3, 5 and 10 s, displacement band max(0.1, 1 / L) to 6 Hz. Every signal is band-passed on the window
           alone; the rotation of a window is fitted on the other windows of the clip. Scored on the window's own
           band and on 1-3 Hz, which every length supports.
  pauses   the stretches that quiet_cont.py opens inside the other four tasks (all 40 people; there are few).
           Rotation fitted on the rest of the clip from the refined body, applied to both methods inside.

Usage: physics_term.py   -> physics_budget.csv, physics_terms.csv, physics_windows.csv, physics_pauses.csv
       (aggregates), private/physics_*.csv (one row per clip, window or stretch)
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

import sway
import sync
import vimu

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import quiet  # noqa: E402
import quiet_cont  # noqa: E402

BODY = HERE.parent / '01b_body/private/htdref'
SETS = HERE / 'private/sets/htd_quiet_cont'
BANDS = sway.NOISE_BANDS + [(0.1, 6.0)]
LENGTHS = (2.0, 3.0, 5.0, 10.0)
TRUNK = quiet.TRUNK


def name(lo, hi):
    return f'{lo:g}-{hi:g}'


def worn(c, cid, signal='acc'):
    """Worn signal on the video samples (the frozen video-to-worn lag removed) and its validity."""
    fs = float(c['fs'])
    lag = sync.lag_samples(cid, fs)
    y = np.roll(c['real_' + signal], -lag, axis=1)
    ok = np.roll(c['real_valid'], -lag, axis=1) & np.isfinite(y).all(-1)
    if lag > 0:
        ok[:, -lag:] = False
    if lag < 0:
        ok[:, :-lag] = False
    return y.astype(float), ok


def pair(x, y):
    """Correlation over time and axes, and amplitude ratio, of x against y (already in the same frame)."""
    sx, sy = np.sqrt(np.mean(x * x)), np.sqrt(np.mean(y * y))
    if sx < 1e-9 or sy < 1e-9:
        return np.nan, np.nan
    return float(np.mean(x * y) / (sx * sy)), float(sx / sy)


def refined(c, cid):
    with np.load(BODY / f'{cid}.npz') as f:
        return c | dict(body_pos=f['pos'], body_quat=f['quat']), f['acc'].astype(float)


def budget(row):
    cid = row['clip_id']
    if not (BODY / f'{cid}.npz').exists():
        return []
    c, _ = refined(vimu.load(cid), cid)
    fs = float(c['fs'])
    heights = sway.heights(c)
    out = []
    for i in TRUNK:
        ok = c['real_valid'][i] & np.isfinite(c['real_acc'][i]).all(1) & np.isfinite(c['real_gyr'][i]).all(1)
        sl = vimu.longest(ok)
        if sl.stop - sl.start < 10 * fs:
            continue
        a, w = c['real_acc'][i][sl].astype(float), c['real_gyr'][i][sl].astype(float)
        g = a.mean(0)
        up = g / np.linalg.norm(g)
        lean = np.cumsum(w - w.mean(0), axis=0) / fs
        for lo, hi in sway.NOISE_BANDS:
            ab = vimu.band(a, fs, lo, hi)
            gravity = -np.cross(vimu.band(lean, fs, lo, hi), g)
            ab, gravity = ab - np.outer(ab @ up, up), gravity - np.outer(gravity @ up, up)
            r, ratio = pair(gravity, ab)
            f0 = np.sqrt(lo * hi)
            k = sway.G / heights[i]
            out.append(dict(subject=row['subject'], clip_id=cid, site=vimu.NAMES[i], band=name(lo, hi), height=heights[i],
                            r=r, ratio=ratio, share=1 - np.sum((ab - gravity) ** 2) / np.sum(ab ** 2),
                            predicted=k / ((2 * np.pi * f0) ** 2 + k), worn_rms=np.sqrt(np.mean(ab ** 2)),
                            lean_mrad=1e3 * np.sqrt(np.mean(vimu.band(lean, fs, lo, hi) ** 2) * 3)))
    return out


def cross_half(x, y):
    return pair(vimu.cross_half(x, y), y)


def terms(row):
    cid = row['clip_id']
    if not (BODY / f'{cid}.npz').exists():
        return []
    c, acc = refined(vimu.load(cid), cid)
    fs = float(c['fs'])
    h = quiet.body_height(row)
    _, stretches = quiet.gate(c, h)
    if not stretches:
        return []
    sl = max(stretches, key=lambda s: s.stop - s.start)
    t = c['video_t'].astype(float)
    disp, views, _ = quiet.displacement(cid, h, t, (t[sl.start], t[sl.stop - 1]), quiet.BAND, True, fs)
    if not views:
        return []
    part = {k: c[k][:, sl] for k in ('body_quat', 'body_pos')} | dict(fs=c['fs'], t=c['t'][sl])
    both = sway.pendulum(part, disp[sl], True)[0]
    lean = sway.pendulum(part, disp[sl], False)[0]
    y, ok = worn(c, cid)
    shipped = None
    if (HERE / f'private/sets/htd_quiet_dn/{cid}.npz').exists():
        with np.load(HERE / f'private/sets/htd_quiet_dn/{cid}.npz') as f:
            shipped = f['acc'].astype(float)
    out = []
    for i in TRUNK:
        good = ok[i][sl] & np.isfinite(both[i]).all(1) & np.isfinite(lean[i]).all(1) & np.isfinite(acc[i][sl]).all(1)
        run = vimu.longest(good)
        if run.stop - run.start < 10 * fs:
            continue
        edge = int(quiet.RAMP * fs)                      # the term hands these ends back to the body (quiet.py)
        run = slice(run.start + edge, run.stop - edge)
        methods = dict(body=acc[i][sl][run], gravity=lean[i][run], translation=both[i][run] - lean[i][run], both=both[i][run])
        if shipped is not None and np.isfinite(shipped[i][sl][run]).all():
            methods['shipped'] = shipped[i][sl][run]
        for lo, hi in BANDS:
            yb = vimu.band(y[i][sl][run], fs, lo, hi)
            for m, x in methods.items():
                r, ratio = cross_half(vimu.band(x, fs, lo, hi), yb)
                out.append(dict(subject=row['subject'], clip_id=cid, site=vimu.NAMES[i], band=name(lo, hi), method=m, r=r, ratio=ratio))
    return out


def windows(row):
    cid = row['clip_id']
    if not (BODY / f'{cid}.npz').exists():
        return []
    c, acc = refined(vimu.load(cid), cid)
    fs = float(c['fs'])
    h = quiet.body_height(row)
    _, stretches, _ = quiet_cont.weight(c, h)
    if not stretches:
        return []
    sl = max(stretches, key=lambda s: s.stop - s.start)
    t = c['video_t'].astype(float)
    y, ok = worn(c, cid)
    out = []
    for length in LENGTHS:
        n = int(round(length * fs))
        band = (max(quiet.BAND[0], 1.0 / length), quiet.BAND[1])
        cuts = [slice(a, a + n) for a in range(sl.start, sl.stop - n + 1, n)]
        if len(cuts) < 2:
            continue
        sims = []
        for ws in cuts:
            disp, views, _ = quiet.displacement(cid, h, t, (t[ws.start], t[ws.stop - 1]), band, True, fs,
                                                min_frames=int(length * 30) - 2)
            sims.append(quiet.pendulum(c, disp, ws) if views else None)
        edge = int(quiet.RAMP * fs)
        for i in TRUNK:
            items = {}
            for k, ws in enumerate(cuts):
                if sims[k] is None:
                    continue
                run = vimu.longest(np.isfinite(sims[k][i]).all(1) & ok[i][ws] & np.isfinite(acc[i][ws]).all(1))
                m = run.stop - run.start
                if m < 0.8 * n:
                    continue
                j = np.arange(m)
                ramp = (0.5 - 0.5 * np.cos(np.pi * np.minimum(1, np.minimum(j + 1, j[::-1] + 1) / edge)))[:, None]
                body = acc[i][ws][run]
                # what the pipeline would output for a pause of this length at full stillness weight
                items[k] = dict(worn=y[i][ws][run], body=body, term=(1 - ramp) * body + ramp * sims[k][i][run])
            keep = sorted(items)
            if len(keep) < 2:
                continue
            for label, (lo, hi) in (('own', band), ('1-3', (1.0, 3.0))):
                f = {k: {m: vimu.band(x, fs, lo, hi) for m, x in items[k].items()} for k in keep}
                for k in keep:
                    rest = [j for j in keep if j != k]
                    ref = np.concatenate([f[j]['worn'] for j in rest])
                    for m in ('body', 'term'):
                        q = vimu.rotation(np.concatenate([f[j][m] for j in rest]), ref)
                        r, ratio = pair(f[k][m] @ q, f[k]['worn'])
                        out.append(dict(subject=row['subject'], clip_id=cid, site=vimu.NAMES[i], length=length, band=label,
                                        window=k, method=m, r=r, ratio=ratio))
    return out


def pauses(job):
    row, start, length = job
    cid = row['clip_id']
    c, acc = refined(vimu.load(cid), cid)
    fs = float(c['fs'])
    with np.load(SETS / f'{cid}.npz') as f:
        term, q = f['acc'].astype(float), f['gate'].astype(float)
    sl = slice(int(round(start * fs)), int(round((start + length) * fs)))
    y, ok = worn(c, cid)
    band = (max(quiet.BAND[0], 1.0 / length), quiet.BAND[1])
    out = []
    for i in TRUNK:
        good = ok[i] & np.isfinite(acc[i]).all(1) & np.isfinite(term[i]).all(1)
        if not good[sl].all():
            continue
        outside = good.copy()
        outside[sl] = False
        parts = []
        edges = np.flatnonzero(np.diff(np.r_[False, outside, False]))
        for a, b in zip(edges[::2], edges[1::2]):
            if b - a >= vimu.MIN_SECONDS * fs:
                parts.append((vimu.band(acc[i][a:b], fs, 0.1, 6.0), vimu.band(y[i][a:b], fs, 0.1, 6.0)))
        if not parts:
            continue
        rot = vimu.rotation(np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts]))
        yb = vimu.band(y[i][sl], fs, *band)
        for m, x in (('body', acc[i][sl]), ('term', term[i][sl])):
            r, ratio = pair(vimu.band(x, fs, *band) @ rot, yb)
            out.append(dict(subject=row['subject'], clip_id=cid, task=row['task'], cohort=row['cohort'], site=vimu.NAMES[i],
                            length=length, weight=float(q[sl].mean()), method=m, r=r, ratio=ratio, worn_rms=float(np.sqrt(np.mean(yb ** 2)))))
    return out


def people(table, keys, values, draws=4000, seed=11):
    """Median within person, mean across people, interval by resampling people."""
    p = table.groupby(keys + ['subject'])[values].median().reset_index()
    rng = np.random.default_rng(seed)
    rows = []
    for key, g in p.groupby(keys):
        item = dict(zip(keys, key if isinstance(key, tuple) else (key,))) | dict(people=len(g))
        ix = rng.integers(len(g), size=(draws, len(g)))
        for v in values:
            x = g[v].to_numpy(float)
            item[v] = float(np.nanmean(x))
            item[v + '_lo'], item[v + '_hi'] = np.nanquantile(np.nanmean(x[ix], axis=1), [.025, .975])
        rows.append(item)
    return pd.DataFrame(rows)


def contrast(table, keys, a, b, value='r', draws=4000, seed=12):
    """Paired difference a - b of person medians, with an interval by resampling people."""
    p = table.groupby(keys + ['subject', 'method'])[value].median().unstack('method').dropna(subset=[a, b]).reset_index()
    rng = np.random.default_rng(seed)
    rows = []
    for key, g in p.groupby(keys):
        d = (g[a] - g[b]).to_numpy(float)
        ix = rng.integers(len(d), size=(draws, len(d)))
        lo, hi = np.quantile(d[ix].mean(1), [.025, .975])
        rows.append(dict(zip(keys, key if isinstance(key, tuple) else (key,))) | dict(candidate=a, comparator=b, people=len(d), delta=d.mean(), lo=lo, hi=hi))
    return pd.DataFrame(rows)


if __name__ == '__main__':
    cat = vimu.catalog()
    standing = cat[cat.task.eq('sway') & cat.cohort.eq('evaluation')].to_dict('records')
    with ProcessPoolExecutor(10) as pool:
        b = pd.DataFrame([x for part in pool.map(budget, standing, chunksize=2) for x in part])
        s = pd.DataFrame([x for part in pool.map(terms, standing, chunksize=2) for x in part])
        w = pd.DataFrame([x for part in pool.map(windows, standing, chunksize=2) for x in part])
        audit = pd.read_csv(HERE / 'private/cont_audit.csv')
        audit = audit[audit.task.ne('sway') & (audit.length > 0)]
        rows = cat.set_index('clip_id')
        jobs = [(rows.loc[r.clip_id].to_dict() | dict(clip_id=r.clip_id), r.start, r.length) for r in audit.itertuples()]
        p = pd.DataFrame([x for part in pool.map(pauses, jobs) for x in part])
    for label, table in (('budget', b), ('terms', s), ('windows', w), ('pauses', p)):
        table.to_csv(HERE / f'private/physics_{label}.csv', index=False)
    pd.set_option('display.width', 220, 'display.max_rows', 200)

    out = people(b, ['site', 'band'], ['ratio', 'r', 'share', 'predicted', 'height', 'worn_rms', 'lean_mrad'])
    out.to_csv(HERE / 'physics_budget.csv', index=False)
    print('budget: gravity term from the worn gyroscope against the worn accelerometer, horizontal axes')
    print(out[['site', 'band', 'people', 'height', 'ratio', 'ratio_lo', 'ratio_hi', 'predicted', 'r', 'share', 'worn_rms', 'lean_mrad']].round(3).to_string(index=False))

    trunk = s.groupby(['subject', 'clip_id', 'band', 'method'])[['r', 'ratio']].mean().reset_index()
    out = people(trunk, ['band', 'method'], ['r', 'ratio'])
    con = pd.concat([contrast(trunk, ['band'], 'both', m) for m in ('body', 'gravity', 'translation')] +
                    [contrast(trunk, ['band'], 'gravity', m) for m in ('translation', 'body')])
    out.to_csv(HERE / 'physics_terms.csv', index=False)
    con.to_csv(HERE / 'physics_terms_contrasts.csv', index=False)
    print('\nterms: virtual against worn, trunk mean, standing')
    print(out.pivot(index='band', columns='method', values='r').round(3).to_string())
    print(out.pivot(index='band', columns='method', values='ratio').round(2).to_string())
    print(con.round(3).to_string(index=False))

    trunk = w.groupby(['subject', 'clip_id', 'length', 'band', 'window', 'method'])[['r', 'ratio']].mean().reset_index()
    out = people(trunk, ['length', 'band', 'method'], ['r', 'ratio'])
    con = contrast(trunk, ['length', 'band'], 'term', 'body')
    out['windows'] = out.set_index(['length', 'band', 'method']).index.map(trunk.groupby(['length', 'band', 'method']).size())
    out.to_csv(HERE / 'physics_windows.csv', index=False)
    con.to_csv(HERE / 'physics_windows_contrasts.csv', index=False)
    print('\nwindows: the term on short windows of the standing stretches')
    print(out.round(3).to_string(index=False))
    print(con.round(3).to_string(index=False))

    if len(p):
        st = p.groupby(['clip_id', 'task', 'cohort', 'length', 'weight', 'method'])[['r', 'ratio', 'worn_rms']].mean().reset_index()
        wide = st.pivot(index=['clip_id', 'task', 'cohort', 'length', 'weight'], columns='method', values='r').reset_index()
        wide.drop(columns='clip_id').to_csv(HERE / 'private/physics_pause_stretches.csv', index=False)
        g = wide.groupby('task').agg(stretches=('term', 'size'), median_length=('length', 'median'), body=('body', 'mean'), term=('term', 'mean'),
                                     term_better=('term', lambda x: int((x > wide.loc[x.index, 'body']).sum())))
        g.loc['all'] = [len(wide), wide.length.median(), wide.body.mean(), wide.term.mean(), int((wide.term > wide.body).sum())]
        g.to_csv(HERE / 'physics_pauses.csv')
        print('\npauses inside the other tasks')
        print(wide.drop(columns='clip_id').round(3).to_string(index=False))
        print(g.round(3).to_string())
