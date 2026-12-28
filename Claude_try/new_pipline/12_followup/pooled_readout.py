"""A read-out for short camera clips: events pooled over all of a person's clips. Exploratory; evaluation people.

The study extractor needs a long, clean stretch inside one clip. Here an event that repeats (a stride, a chair
transition, a turning step) is found in each source with that source's own signals, and a person's events from
all clips are pooled before anything is measured. The same code runs on worn and virtual sensors. No worn data
are used for a virtual source, and no feature is fitted.

STATUS OF THE DEFINITIONS. The walking features at the lumbar were looked at on 28 Dec 2026 in a scratch script
(five were tried; rms over all strides and rms of the repeating part agreed with worn, harmonic ratio and the
repeating share did not). Everything else below (sternum and forehead in walking, chair rise, turns) was written
here on 28 Dec 2026 before it was scored, and every feature defined is reported whatever its result.

WALKING (task walk). Strides: the mid-swing events of stride_peaks.py, each source its own, same shank.
  Each stride's accelerometer is cut at 64 phase points, in the sensor's own frame, stride mean removed. Per person
  and side, strides further than three scaled median deviations from the person's median duration are dropped;
  at least 10 strides are needed.
  amp_all      RMS over all strides and three axes (rotation-free, so no frame alignment is needed)
  amp_rep      RMS of the part that repeats from stride to stride: mean product of two random half-ensembles,
               which the noise of single strides does not inflate
  lumbar only, as tried in the scratch script:  rep_share = amp_rep^2 / amp_all^2;  hr = even over odd harmonics
  (1-10) of the vertical axis on the ensemble-mean stride
  Sites: lumbar (seen before), sternum and forehead (new).

CHAIR RISE (task sit_to_stand). Transitions: thigh gyroscope, 3 Hz low-pass, projected on its main axis; a
  transition is a peak of the absolute rate at least 0.6 s from the next and higher than half its 95th percentile
  (prominence 0.3 of it). The sign at the peak separates rising from lowering; which is which is not needed.
  Per person and thigh, at least 6 transitions:
  thigh_speed      median peak angular speed of the thigh (rad/s)
  transition_time  median width of the peak at half its height (s)
  sternum_speed    median of the largest sternum angular speed within 1 s of a transition (rad/s)
  amp_rep, amp_all of the lumbar and of the sternum accelerometer in windows of 1 s either side of a transition
               (128 points, window mean removed), computed per sign with at least 4 transitions and averaged

TURNS (tasks turn_360 and tug, scored separately). Turn: yaw rate = lumbar gyroscope along the clip's mean
  accelerometer direction, 1.5 Hz low-pass; a run above 15 degrees/s, runs of the same direction less than 0.5 s
  apart joined, total angle at least 90 degrees. Step: a peak of a shank's angular speed (5 Hz low-pass, vector
  magnitude) of at least 1.0 rad/s, prominence 0.5 rad/s, 0.35 s from the next of that shank. Per person and task,
  pooled over every turn (at least one turn and three steps):
  steps_per_turn   steps inside turns / (turned angle / 360 degrees)
  step_time        median interval between successive steps inside a turn, either leg (s)
  turn_rate        turned angle / time spent turning (degrees/s)

Scoring: rank agreement (Spearman) and ICC(A,1) with worn across people, mean over sides (or thighs); intervals
by resampling people 2,000 times; paired difference refined body minus GVHMR. Worn against worn on disjoint random
halves of the events is given where a person has enough events. Relation to the Clinical Frailty Scale beside it.

Usage: pooled_readout.py  ->  pooled_walk.csv, pooled_rise.csv, pooled_turn.csv (aggregates),
       private/pooled_*_people.csv
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, find_peaks, sosfiltfilt
from scipy.stats import spearmanr

import clinical
import features
import vimu

HERE = Path(__file__).resolve().parent
BODY = HERE.parent / '01b_body/private'
STRIDES = HERE / 'private/strides'
SRC = dict(worn='worn_all_peaks', gv='gv_peaks', htd='htdref_peaks')
FOLDER = dict(gv='gv', htd='htdref')
VIRTUAL = ('gv', 'htd')
P = 64
THIGH, SHANK = dict(left=3, right=4), dict(left=5, right=6)


def low(x, fs, hz):
    return sosfiltfilt(butter(2, hz, fs=fs, output='sos'), x, axis=0)


def sources(cid, c):
    """(acc, gyr, valid) per source: worn and the two virtual sets on the clip's samples."""
    out = dict(worn=(c['real_acc'].astype(float), c['real_gyr'].astype(float), c['real_valid']))
    for name, folder in FOLDER.items():
        path = BODY / folder / f'{cid}.npz'
        if path.exists():
            with np.load(path) as f:
                out[name] = (f['acc'].astype(float), f['gyr'].astype(float), c['body_valid'])
    return out


# ---------------------------------------------------------------- per-person measures
def repeating(x, rng, reps=60):
    """x (events, points, 3) with each event's mean removed -> (amp_all, amp_rep)."""
    plain = np.mean((x ** 2).sum(2))
    cross = []
    for _ in range(reps):
        p = rng.permutation(len(x))
        h = len(x) // 2
        cross.append(np.mean((x[p[:h]].mean(0) * x[p[h:]].mean(0)).sum(1)))
    return float(np.sqrt(plain)), float(np.sqrt(max(np.mean(cross), 1e-12)))


def harmonic(v):
    f = np.abs(np.fft.rfft(v - v.mean(-1, keepdims=True), axis=-1))[..., 1:11]
    return float(f[..., 1::2].sum(-1) / f[..., 0::2].sum(-1))


# ---------------------------------------------------------------- walking
def walk_clip(job):
    cid, rows = job
    c = vimu.load(cid)
    t = c['video_t'].astype(float)
    sig = {k: v[0] for k, v in sources(cid, c).items()}
    out = []
    for src, side, a, b, lag in rows:
        if src not in sig:
            continue
        shift = lag if src == 'worn' else 0.0
        q = np.linspace(a + shift, b + shift, P, endpoint=False)
        if q[0] < t[0] or q[-1] > t[-1]:
            continue
        w = np.stack([[np.interp(q, t, sig[src][i][:, k]) for k in range(3)] for i in (0, 1, 2)]).transpose(0, 2, 1)
        if np.isfinite(w).all():
            out.append((src, side, b - a, w))                         # w (3 sites, P, 3)
    return cid, out


def walk_measures(w, rng, lumbar):
    x = w - w.mean(1, keepdims=True)
    amp_all, amp_rep = repeating(x, rng)
    out = dict(amp_all=amp_all, amp_rep=amp_rep)
    if lumbar:
        up = w.mean((0, 1))
        out |= dict(rep_share=amp_rep ** 2 / amp_all ** 2, hr=harmonic((x @ (up / np.linalg.norm(up))).mean(0)))
    return out


def walking(members, pool, rng):
    tabs = []
    for src, name in SRC.items():
        d = pd.read_csv(STRIDES / f'{name}.csv.gz')
        tabs.append(d[d.feature.eq('stride_time') & d.subject.isin(members)].assign(src=src))
    clips = set.intersection(*[set(x.clip_id) for x in tabs])
    d = pd.concat(tabs)
    d = d[d.clip_id.isin(clips)]
    subject = d.drop_duplicates('clip_id').set_index('clip_id').subject
    jobs = [(cid, list(zip(g.src, g.side, g.start, g.end, g.lag_s))) for cid, g in d.groupby('clip_id')]
    bag = {}
    for cid, out in pool.map(walk_clip, jobs, chunksize=8):
        for src, side, dur, w in out:
            bag.setdefault((subject[cid], src, side), []).append((dur, w))
    rows, kept = [], {}
    for (s, src, side), items in bag.items():
        dur = np.array([i[0] for i in items])
        w = np.stack([i[1] for i in items])
        med = np.median(dur)
        keep = np.abs(dur - med) <= 3 * max(1.4826 * np.median(np.abs(dur - med)), 1e-3)
        if keep.sum() < 10:
            continue
        kept[s, src, side] = w[keep]
        for i, site in enumerate(('lumbar', 'sternum', 'forehead')):
            for f, v in walk_measures(w[keep][:, i], rng, i == 0).items():
                rows.append(dict(subject=s, src=src, unit=side, feature=f'{site}_{f}', value=v, events=int(keep.sum())))
    table = pd.DataFrame(rows)
    retest = []
    for rep in range(30):
        for (s, src, side), w in kept.items():
            if src != 'worn' or len(w) < 20:
                continue
            p = rng.permutation(len(w))
            for half, ix in (('a', p[:len(w) // 2]), ('b', p[len(w) // 2:])):
                for i, site in enumerate(('lumbar', 'sternum', 'forehead')):
                    for f, v in walk_measures(w[ix][:, i], rng, i == 0).items():
                        retest.append(dict(rep=rep, subject=s, unit=side, half=half, feature=f'{site}_{f}', value=v))
    return table, pd.DataFrame(retest)


# ---------------------------------------------------------------- chair rise
def transitions(gyr, fs):
    g = low(gyr - gyr.mean(0), fs, 3.0)
    s = g @ np.linalg.eigh(np.cov(g.T))[1][:, -1]
    a = np.abs(s)
    top = np.percentile(a, 95)
    peaks, _ = find_peaks(a, distance=max(1, int(0.6 * fs)), height=0.5 * top, prominence=0.3 * top)
    out = []
    for p in peaks:
        left, right = p, p
        while left > 0 and a[left] > a[p] / 2:
            left -= 1
        while right < len(a) - 1 and a[right] > a[p] / 2:
            right += 1
        out.append((int(p), float(a[p]), (right - left) / fs, int(np.sign(s[p]))))
    return out


def rise_clip(row):
    cid = row['clip_id']
    c = vimu.load(cid)
    fs = float(c['fs'])
    n = int(round(fs))
    grid = np.linspace(-1.0, 1.0, 128, endpoint=False)
    out = []
    for src, (acc, gyr, valid) in sources(cid, c).items():
        trunk_ok = valid[0] & valid[1] & np.isfinite(acc[[0, 1]]).all((0, 2)) & np.isfinite(gyr[1]).all(1)
        for side, i in THIGH.items():
            sl = vimu.longest(valid[i] & np.isfinite(gyr[i]).all(1) & trunk_ok)
            if sl.stop - sl.start < 4 * fs:
                continue
            sternum = np.linalg.norm(low(gyr[1][sl], fs, 3.0), axis=1)
            for p, peak, width, sign in transitions(gyr[i][sl], fs):
                if p - n < 0 or p + n > sl.stop - sl.start:
                    continue
                k = np.arange(p - n, p + n)
                tt = (k - p) / fs
                w = np.stack([[np.interp(grid, tt, acc[j][sl][k, a]) for a in range(3)] for j in (0, 1)]).transpose(0, 2, 1)
                out.append(dict(subject=row['subject'], src=src, unit=side, peak=peak, width=width, sign=sign,
                                sternum=float(sternum[k].max()), window=w))
    return out


def rise_measures(ev, rng, full=True):
    out = dict(thigh_speed=float(np.median([e['peak'] for e in ev])), transition_time=float(np.median([e['width'] for e in ev])),
               sternum_speed=float(np.median([e['sternum'] for e in ev])))
    if not full:
        return out
    for j, site in enumerate(('lumbar', 'sternum')):
        parts = []
        for sign in (-1, 1):
            w = np.stack([e['window'][j] for e in ev if e['sign'] == sign]) if any(e['sign'] == sign for e in ev) else np.empty((0,))
            if len(w) >= 4:
                parts.append(repeating(w - w.mean(1, keepdims=True), rng))
        if parts:
            out[f'{site}_amp_all'], out[f'{site}_amp_rep'] = [float(np.mean(v)) for v in zip(*parts)]
    return out


def rising(members, pool, rng):
    rows = vimu.catalog().query("task == 'sit_to_stand'")
    rows = rows[rows.subject.isin(members)].to_dict('records')
    bag = {}
    for out in pool.map(rise_clip, rows):
        for e in out:
            bag.setdefault((e['subject'], e['src'], e['unit']), []).append(e)
    table, retest = [], []
    for (s, src, unit), ev in bag.items():
        if len(ev) < 6:
            continue
        for f, v in rise_measures(ev, rng).items():
            table.append(dict(subject=s, src=src, unit=unit, feature=f, value=v, events=len(ev)))
        if src == 'worn' and len(ev) >= 8:
            for rep in range(30):
                p = rng.permutation(len(ev))
                for half, ix in (('a', p[:len(ev) // 2]), ('b', p[len(ev) // 2:])):
                    for f, v in rise_measures([ev[k] for k in ix], rng, False).items():
                        retest.append(dict(rep=rep, subject=s, unit=unit, half=half, feature=f, value=v))
    return pd.DataFrame(table), pd.DataFrame(retest)


# ---------------------------------------------------------------- turns
def find_turns(acc, gyr, fs):
    up = acc.mean(0)
    yaw = low(gyr @ (up / np.linalg.norm(up)), fs, 1.5)
    on = np.abs(yaw) > np.deg2rad(15)
    edges = np.flatnonzero(np.diff(np.r_[False, on, False]))
    runs = [[a, b, np.sign(yaw[a:b].mean())] for a, b in zip(edges[::2], edges[1::2])]
    joined = []
    for r in runs:
        if joined and r[2] == joined[-1][2] and r[0] - joined[-1][1] < 0.5 * fs:
            joined[-1][1] = r[1]
        else:
            joined.append(r)
    out = []
    for a, b, _ in joined:
        angle = abs(np.sum(yaw[a:b])) / fs
        if angle >= np.deg2rad(90):
            out.append((int(a), int(b), float(np.rad2deg(angle))))
    return out


def turn_clip(row):
    cid = row['clip_id']
    c = vimu.load(cid)
    fs = float(c['fs'])
    out = []
    for src, (acc, gyr, valid) in sources(cid, c).items():
        ok = valid[0] & valid[5] & valid[6] & np.isfinite(acc[0]).all(1) & np.isfinite(gyr[[0, 5, 6]]).all((0, 2))
        sl = vimu.longest(ok)
        if sl.stop - sl.start < 3 * fs:
            continue
        peaks = np.sort(np.concatenate([find_peaks(np.linalg.norm(low(gyr[i][sl], fs, 5.0), axis=1), distance=max(1, int(0.35 * fs)),
                                                   height=1.0, prominence=0.5)[0] for i in SHANK.values()]))
        for a, b, angle in find_turns(acc[0][sl], gyr[0][sl], fs):
            inside = peaks[(peaks >= a) & (peaks < b)]
            out.append(dict(subject=row['subject'], task=row['task'], src=src, angle=angle, seconds=(b - a) / fs,
                            steps=len(inside), gaps=np.diff(inside) / fs))
    return out


def turn_measures(turns):
    steps, angle = sum(t['steps'] for t in turns), sum(t['angle'] for t in turns)
    gaps = np.concatenate([t['gaps'] for t in turns]) if turns else np.empty(0)
    if steps < 3 or not len(gaps):
        return {}
    return dict(steps_per_turn=steps / (angle / 360.0), step_time=float(np.median(gaps)), turn_rate=angle / sum(t['seconds'] for t in turns))


def turning(members, pool, rng):
    rows = vimu.catalog().query("task in ('turn_360', 'tug')")
    rows = rows[rows.subject.isin(members)].to_dict('records')
    bag = {}
    for out in pool.map(turn_clip, rows, chunksize=4):
        for e in out:
            bag.setdefault((e['subject'], e['src'], e['task']), []).append(e)
    table, retest = [], []
    for (s, src, task), turns in bag.items():
        for f, v in turn_measures(turns).items():
            table.append(dict(subject=s, src=src, unit=task, feature=f, value=v, events=len(turns)))
        if src == 'worn' and len(turns) >= 2:
            for rep in range(30):
                p = rng.permutation(len(turns))
                for half, ix in (('a', p[:len(turns) // 2]), ('b', p[len(turns) // 2:])):
                    for f, v in turn_measures([turns[k] for k in ix]).items():
                        retest.append(dict(rep=rep, subject=s, unit=task, half=half, feature=f, value=v))
    return pd.DataFrame(table), pd.DataFrame(retest)


# ---------------------------------------------------------------- scoring
def rho(a, b):
    return spearmanr(a, b)[0] if len(a) >= 10 and np.ptp(a) > 0 and np.ptp(b) > 0 else np.nan


def agreement(table, retest, cfs, rng, split_units=False, draws=2000):
    """One row per feature (and unit when split_units): virtual against worn across people."""
    rows = []
    for f, g in table.groupby('feature'):
        wide = g.pivot_table(index=['subject', 'unit'], columns='src', values='value').dropna(subset=['worn'])
        groups = [(u, wide.xs(u, level='unit')) for u in sorted(set(wide.index.get_level_values('unit')))]
        for label, parts in ([(u, [w]) for u, w in groups] if split_units else [('', [w for _, w in groups])]):
            people = sorted(set().union(*[set(w.dropna(subset=list(VIRTUAL)).index) for w in parts]))
            if len(people) < 10:
                continue

            def stat(ids, which):
                vals = []
                for w in parts:
                    t = w.reindex(ids).dropna(subset=list(VIRTUAL))
                    if which == 'icc':
                        vals.append([features.icc(t.worn.to_numpy(), t[v].to_numpy()) if len(t) >= 10 else np.nan for v in VIRTUAL])
                    else:
                        vals.append([rho(t[v], t.worn) for v in VIRTUAL])
                return np.nanmean(np.array(vals, float), axis=0)

            item = dict(feature=f, unit=label, people=len(people), events=float(g[g.src.eq('worn')].events.median()))
            point = {k: stat(people, k) for k in ('rho', 'icc')}
            boot = np.array([stat(list(rng.choice(people, len(people))), 'rho') for _ in range(draws)])
            for j, v in enumerate(VIRTUAL):
                item[f'{v}_rho'], item[f'{v}_icc'] = point['rho'][j], point['icc'][j]
                item[f'{v}_lo'], item[f'{v}_hi'] = np.nanquantile(boot[:, j], [.025, .975])
                t = pd.concat([w.dropna(subset=list(VIRTUAL)) for w in parts])
                item[f'{v}_ratio'] = float((t[v] / t.worn).median())
            d = boot[:, 1] - boot[:, 0]
            item['delta'], item['delta_lo'], item['delta_hi'] = point['rho'][1] - point['rho'][0], *np.nanquantile(d, [.025, .975])
            mean = pd.concat([w.dropna(subset=list(VIRTUAL)) for w in parts]).groupby(level='subject').mean()
            for v in ('worn', *VIRTUAL):
                item[f'{v}_cfs'] = rho(mean[v], cfs.reindex(mean.index))
            if len(retest):
                r = retest[retest.feature.eq(f) & (retest.unit.eq(label) if split_units else True)]
                vals = []
                for (rep, unit), h in r.groupby(['rep', 'unit']):
                    t = h.pivot_table(index='subject', columns='half', values='value').dropna()
                    vals.append((rho(t.a, t.b), len(t)))
                good = [v for v in vals if np.isfinite(v[0])]
                if good:
                    item['worn_retest'], item['retest_people'] = float(np.mean([v[0] for v in good])), float(np.median([v[1] for v in good]))
            rows.append(item)
    return pd.DataFrame(rows)


if __name__ == '__main__':
    members = set(vimu.catalog('evaluation').subject)
    cfs = clinical.clinical()
    rng = np.random.default_rng(28)
    pd.set_option('display.width', 250, 'display.max_columns', 40)
    show = ['feature', 'unit', 'people', 'events', 'gv_rho', 'htd_rho', 'htd_lo', 'htd_hi', 'delta', 'delta_lo', 'delta_hi',
            'gv_icc', 'htd_icc', 'htd_ratio', 'worn_retest', 'worn_cfs', 'gv_cfs', 'htd_cfs']
    with ProcessPoolExecutor(10) as pool:
        for label, job, split in (('walk', walking, False), ('rise', rising, False), ('turn', turning, True)):
            table, retest = job(members, pool, rng)
            table.to_csv(HERE / f'private/pooled_{label}_people.csv', index=False)
            out = agreement(table, retest, cfs, rng, split)
            out.to_csv(HERE / f'pooled_{label}.csv', index=False)
            print(f'\n{label}')
            print(out.reindex(columns=show).round(3).to_string(index=False), flush=True)
