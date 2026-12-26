"""Can stride-time variability be measured from the clips by pooling strides across them?

Reference strides: the study extractor on the full worn recording (as in T8, 08_stitching/run.py).
Three steps, each reported:
  A detection   strides found on a clip against the reference strides that lie inside the same clip
                (same side, start and end within 0.15 s): how many are found, and the error of their duration
  B pooled SD   per person and side, the SD of all strides pooled over the person's clips
  C agreement   rank agreement and ICC(A,1) of B with the worn reference, and its relation to frailty (CFS)
The rank composite over the two sides and the bootstrap follow T8.
Output: strides_detection.csv, strides_agreement.csv (aggregates); private/strides_people.csv
STRIDES_OUT=NAME writes NAME_detection.csv, NAME_agreement.csv and private/NAME_people.csv instead.
"""
import importlib.util
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

import features
import vimu

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TOL = 0.15
LEADS = {}
PREFIX = os.environ.get('STRIDES_OUT', 'strides')
MIN_STRIDES = 10          # per side, for a pooled SD (stated before scoring; 2 is shown as a sensitivity)


def t8():
    spec = importlib.util.spec_from_file_location('stitch', ROOT / '08_stitching/run.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _original(job):
    return t8().original(job)


def reference():
    cache = HERE / 'private/reference_cycles.csv.gz'
    if cache.exists():
        return pd.read_csv(cache)
    jobs = vimu.catalog().query("task=='walk'").groupby('subject').real_aligned_imu.first()
    with ProcessPoolExecutor(8) as pool:
        events = dict(pool.map(_original, jobs.items()))
    table = pd.concat([pd.DataFrame(dict(subject=s, start=e['a'], end=e['b'], value=e['value'], side=e['side']))
                       for s, e in events.items()], ignore_index=True)
    table.to_csv(cache, index=False)
    return table


def load(name):
    t = pd.read_csv(HERE / f'private/strides/{name}.csv.gz')
    return t


def match(found, ref, offset=0.0):
    """Greedy one-to-one match on start time, same side. offset: expected lead of the found event (s)."""
    rows = []
    for side in ('left', 'right'):
        f, r = found[found.side.eq(side)], ref[ref.side.eq(side)]
        used = set()
        for _, x in r.iterrows():
            d = (f.start + offset - x.start).abs()
            d = d[~d.index.isin(used) & (d < TOL) & ((f.end + offset - x.end).abs() < TOL)]
            if len(d):
                j = d.idxmin()
                used.add(j)
                rows.append((side, x.value, f.value[j], f.start[j] - x.start))
    return rows


def lead_of(name, ref):
    """Mid-swing peaks precede initial contact by a fixed part of the cycle: the median lead over all strides."""
    if not name.endswith(('_peaks', '_zeros')):
        return 0.0
    s = load(name)
    s = s[s.feature.eq('stride_time')]
    gaps = []
    for (subject, side), f in s.groupby(['subject', 'side']):
        r = np.sort(ref[(ref.subject == subject) & (ref.side == side)].start.to_numpy())
        if len(r):
            j = np.searchsorted(r, f.start.to_numpy()).clip(0, len(r) - 1)
            gaps.extend(r[j] - f.start.to_numpy())
    gaps = np.array(gaps)
    return float(np.median(gaps[(gaps > 0) & (gaps < 1.0)])) if len(gaps) else 0.0


def detection(name, ref):
    t = load(name)
    lead = lead_of(name, ref)
    clips = t.drop_duplicates('clip_id').set_index('clip_id')[['subject', 'clip_start', 'clip_end']]
    s = t[t.feature.eq('stride_time')]
    by_clip = dict(tuple(s.groupby('clip_id')))
    ref_by = dict(tuple(ref.groupby('subject')))
    rows, inside = [], []
    for cid, c in clips.iterrows():
        r = ref_by[c.subject]
        r = r[(r.start >= c.clip_start) & (r.end <= c.clip_end)]
        inside.append(r.assign(clip_id=cid))
        f = by_clip.get(cid, s.iloc[:0])
        m = match(f, r, lead)
        rows.append(dict(subject=c.subject, clip_id=cid, ref=len(r), found=len(f), matched=len(m),
                         err=[b - a for _, a, b, _ in m], onset=[d for *_, d in m]))
    d = pd.DataFrame(rows)
    err = np.array([e for x in d.err for e in x]) * 1000
    onset = np.array([e for x in d.onset for e in x]) * 1000
    person = d.groupby('subject')[['ref', 'found', 'matched']].sum()
    LEADS[name] = lead
    out = dict(source=name, lead_s=lead, clips=len(d), reference_strides=int(d.ref.sum()), found=int(d.found.sum()), matched=int(d.matched.sum()),
               recall=d.matched.sum() / d.ref.sum(), precision=d.matched.sum() / max(1, d.found.sum()),
               recall_person_median=(person.matched / person.ref).median(),
               duration_bias_ms=np.mean(err), duration_error_sd_ms=np.std(err), duration_error_mad_ms=1.4826 * np.median(abs(err - np.median(err))),
               onset_error_sd_ms=np.std(onset), strides_per_person_side=d.found.sum() / 80)
    return out, pd.concat(inside, ignore_index=True)


def pooled(strides, minimum):
    g = strides.groupby(['subject', 'side']).value
    out = g.std(ddof=1).where(g.size() >= minimum)
    return out.unstack('side')


def trimmed(strides, minimum, k=3.0):
    """SD after removing strides further than k scaled MADs from the person's median (same rule for every source)."""
    def sd(v):
        v = v.to_numpy()
        med = np.median(v)
        mad = 1.4826 * np.median(abs(v - med))
        keep = v[abs(v - med) <= k * max(mad, 1e-3)]
        return np.std(keep, ddof=1) if len(keep) >= minimum else np.nan
    return strides.groupby(['subject', 'side']).value.apply(sd).unstack('side')


def mad_sd(strides, minimum):
    def sd(v):
        v = v.to_numpy()
        return 1.4826 * np.median(abs(v - np.median(v))) if len(v) >= minimum else np.nan
    return strides.groupby(['subject', 'side']).value.apply(sd).unstack('side')


def matched_only(name, ref):
    """Diagnostic only (needs the reference): the source's own durations of the strides that match a reference stride."""
    t = load(name)
    s = t[t.feature.eq('stride_time')]
    ref_by = dict(tuple(ref.groupby('subject')))
    rows = []
    for (cid, subject), f in s.groupby(['clip_id', 'subject']):
        r = ref_by[subject]
        r = r[(r.start >= f.clip_start.iloc[0]) & (r.end <= f.clip_end.iloc[0])]
        rows += [dict(subject=subject, side=side, value=b) for side, _, b, _ in match(f, r, LEADS.get(name, 0.0))]
    return pd.DataFrame(rows)


def clip_median(strides):
    per = strides.groupby(['subject', 'side', 'clip_id']).value.agg(['std', 'size'])
    return per[per['size'] >= 2].groupby(['subject', 'side'])['std'].median().unstack('side')


def composite(x):
    """Mean rank over the two sides, complete cases only (as T8)."""
    return x.dropna().rank().mean(axis=1)


def rho(a, b):
    a, b = rankdata(a), rankdata(b)
    return float(np.corrcoef(a, b)[0, 1]) if np.ptp(a) > 0 and np.ptp(b) > 0 else np.nan


def interval(fn, n, draws=5000, seed=26):
    rng = np.random.default_rng(seed)
    values = [fn(rng.integers(n, size=n)) for _ in range(draws)]
    return np.nanquantile(values, [0.025, 0.975])


def agreement(name, est, refs, cfs):
    rows = []
    for ref_name, ref in refs.items():
        both = est.join(ref, lsuffix='_x', rsuffix='_y').dropna()
        if len(both) < 10:
            rows.append(dict(estimate=name, against=ref_name, people=len(both)))
            continue
        x = both[['left_x', 'right_x']].to_numpy()
        y = both[['left_y', 'right_y']].to_numpy()

        def stat(ix):
            return np.mean([rho(x[ix, k], y[ix, k]) for k in (0, 1)])

        def icc(ix):
            return np.mean([features.icc(y[ix, k], x[ix, k]) for k in (0, 1)])
        lo, hi = interval(stat, len(both))
        ilo, ihi = interval(icc, len(both))
        rows.append(dict(estimate=name, against=ref_name, people=len(both), rho=stat(np.arange(len(both))), rho_lo=lo, rho_hi=hi,
                         icc=icc(np.arange(len(both))), icc_lo=ilo, icc_hi=ihi, ratio=float(np.mean(x) / np.mean(y)),
                         median_sd_ms=1000 * float(np.median(x))))
    c = est.dropna().join(cfs, how='inner')
    if len(c) >= 10:
        v, f = c[['left', 'right']].to_numpy(), c.cfs.to_numpy()

        def link(ix):
            return rho(rankdata(v[ix], axis=0).mean(1), f[ix])
        lo, hi = interval(link, len(c))
        rows.append(dict(estimate=name, against='CFS', people=len(c), rho=link(np.arange(len(c))), rho_lo=lo, rho_hi=hi,
                         median_sd_ms=1000 * float(np.median(v))))
    return rows


if __name__ == '__main__':
    names = sys.argv[1:] or ['worn', 'body', 'rout', 'round2', 'recorder_stage']
    ref = reference()
    stitch = t8()
    cfs = stitch.clinical()
    win = pd.read_csv(ROOT / '08_stitching/private/windows.csv')
    refs = {k: win[win.method.eq(k)].pivot(index='subject', columns='side', values='sd') for k in ('full', 'union')}
    det, table, people = [], [], []
    inside = None
    for name in names:
        d, inside_now = detection(name, ref)
        det.append(d)
        inside = inside_now if inside is None else inside
    refs['reference strides inside the clips'] = pooled(inside, MIN_STRIDES)
    refs['reference inside clips, 3-MAD trimmed'] = trimmed(inside, MIN_STRIDES)
    for label, est in refs.items():
        table += agreement('worn reference: ' + label, est, {'full': refs['full']} if label != 'full' else {}, cfs)
        people.append(est.assign(estimate='reference: ' + label))
    def variants_of(name):
        s = load(name)
        s = s[s.feature.eq('stride_time')]
        return {'pooled over clips': pooled(s, MIN_STRIDES), 'pooled, 3-MAD trimmed': trimmed(s, MIN_STRIDES),
                'pooled, MAD-based SD': mad_sd(s, MIN_STRIDES),
                'pooled, matched strides only (diagnostic)': pooled(matched_only(name, ref), MIN_STRIDES),
                'median of clip SDs': clip_median(s)}

    def detector(name):
        return name.rpartition('_')[2] if name.endswith(('_peaks', '_zeros')) else 'extractor'

    worn_same = {detector(n): variants_of(n) for n in names if n.startswith('worn')}
    for name in names:
        for label, est in variants_of(name).items():
            targets = dict(refs)
            if not name.startswith('worn') and detector(name) in worn_same:
                # like for like: the worn sensors on the same clips, same detector, same estimator
                targets['worn sensors, same clips and method'] = worn_same[detector(name)][label]
            table += agreement(f'{name}: {label}', est, targets, cfs)
            people.append(est.assign(estimate=f'{name}: {label}'))
    det = pd.DataFrame(det)
    table = pd.DataFrame(table)
    det.to_csv(HERE / f'{PREFIX}_detection.csv', index=False)
    table.to_csv(HERE / f'{PREFIX}_agreement.csv', index=False)
    pd.concat(people).to_csv(HERE / f'private/{PREFIX}_people.csv')
    pd.set_option('display.width', 250, 'display.max_rows', 500, 'display.max_columns', 30)
    print(det.round(3).to_string(index=False))
    print(table[table.against.isin(['full', 'worn sensors, same clips and method', 'CFS'])].round(3).to_string(index=False))
