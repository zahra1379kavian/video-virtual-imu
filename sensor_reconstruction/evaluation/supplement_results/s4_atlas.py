"""Step 4. Full-catalogue reconstructability atlas.

For every paired IMU feature (participant mean over clips, main cohort): ICC(A,1) with a participant
bootstrap interval, bias in physical units and as a fraction of the between-person SD, and n. Each
feature is tagged with a type (timing, count, speed & range, posture angle, variability & symmetry,
sway magnitude, sway frequency & shape, sway complexity), its task and its sensor site; a Shapley
decomposition of R^2 says which of the three explains reconstructability.

The second half calibrates the reconstructability x fall-association map: univariate folded AUC
against two-year fall burden (previous + future >= 2) on the full labelled cohort, a label
permutation null for the number of features that are both reconstructable (ICC >= 0.75) and
associated (folded AUC >= 0.70), per-feature permutation p and BH q, and the number of independent
feature clusters (|Spearman| >= 0.9) so redundant sway variants do not inflate counts.

Run: /home/zkavian/fall_project/.venv/bin/python s4_atlas.py
"""
from itertools import combinations
import re

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import common_supp as c

OUT = c.OUT / 's4_atlas'
MIN_PAIRS = 10
ICC_OK, AUC_OK = 0.75, 0.70


def feature_type(task, feature, measure, unit):
    f, m = str(feature), str(measure)
    name = f + ' ' + m
    if task == 'sway' and f.startswith('sway'):
        if re.search(r'entropy|nonlinear|complexity|lempel|dfa|lyapunov', name):
            return 'Sway complexity'
        if re.search(r'frequency|spectral_(30|31|32|33|34|35|36|38)|zero_crossing|kurtosis|skewness|cross_correlation|pearson|geometric_mean', name):
            return 'Sway frequency & shape'
        if 'mean_angular_orientation' in name:
            return 'Posture angle'
        return 'Sway magnitude'
    if re.search(r'_cv$|_sd$|(?:^|_)ratio(?:_|$)|asymmetry|harmonic|regularity|freezing_index', f):
        return 'Variability & symmetry'
    if re.search(r'count', f):
        return 'Count'
    if re.search(r'duration|_time$|time_|cadence|percent|delay', f):
        return 'Timing'
    if f in ('head_pitch', 'neck_flexion_proxy', 'trunk_inclination_component'):
        return 'Posture angle'
    return 'Speed & range'


TYPE_ORDER = ['Timing', 'Count', 'Speed & range', 'Posture angle', 'Variability & symmetry', 'Sway magnitude', 'Sway frequency & shape', 'Sway complexity']
COARSE = {'Timing': 'Event timing & counts', 'Count': 'Event timing & counts', 'Speed & range': 'Movement speed, range & posture',
          'Posture angle': 'Movement speed, range & posture', 'Variability & symmetry': 'Variability & standing sway',
          'Sway magnitude': 'Variability & standing sway', 'Sway frequency & shape': 'Variability & standing sway', 'Sway complexity': 'Variability & standing sway'}


def site_group(tag):
    sensors = set(filter(None, str(tag).split(';')))
    if not sensors:
        return 'Unknown'
    if sensors <= {'6360'}:
        return 'Lumbar'
    if sensors & {'7507', '7490'}:
        return 'Head & sternum'
    if sensors <= {'7450', '7464', '7469', '7452'}:
        return 'Shanks & feet'
    if sensors <= {'6360', '6306', '6307'}:
        return 'Lumbar & thighs'
    return 'Lumbar & legs'


def sensor_map(clips):
    """(task, condition, feature) -> sensor tag, read from the per-clip extractor rows."""
    tags = {}
    for (task, condition), group in clips.groupby(['task', 'condition']):
        for folder in group.folder:
            rows = pd.read_csv(f'{folder}/comparison/real_features.csv', low_memory=False, usecols=lambda col: col in ('feature', 'sensors'))
            for feature, tag in zip(rows.feature, rows.sensors):
                tag = c.sensor_tag(feature, tag)
                if tag and (task, condition, feature) not in tags:
                    tags[(task, condition, feature)] = tag
    return tags


def participant_table():
    f = pd.read_csv(c.MAIN / 'report/features_by_clip.csv', low_memory=False)
    f = f[(f.status == 'available_same_interval') & f.feature.map(c.is_feature) & ~f.feature.str.contains('observed_continuous_standing_duration')].copy()
    f = f[~f.subject.isin(c.PILOTS)]
    for col in ['measure', 'side', 'axis', 'unit', 'signal_source']:
        f[col] = f[col].fillna('').astype(str)
    f['real'] = pd.to_numeric(f.real, errors='coerce')
    f['simulated'] = pd.to_numeric(f.simulated, errors='coerce')
    f = f.dropna(subset=['real', 'simulated'])
    dup = f.groupby(c.FEATURE_KEYS + ['subject', 'clip']).signal_source.nunique()
    if (dup > 1).any():
        raise ValueError('Feature keys collide across signal sources')
    return f.groupby(c.FEATURE_KEYS + ['subject'], as_index=False)[['real', 'simulated']].mean()


def agreement(P, tags):
    rows = []
    for key, g in P.groupby(c.FEATURE_KEYS):
        a, b = g.real.values, g.simulated.values
        if len(g) < MIN_PAIRS or np.std(a) == 0 or np.std(b) == 0:
            continue
        d = b - a
        sd = np.std(a, ddof=1)
        row = dict(zip(c.FEATURE_KEYS, key))
        icc = c.icc_a1(a, b)
        lo, hi = c.icc_ci(a, b, seed=len(rows))
        tag = tags.get((row['task'], row['condition'], row['feature']), c.sensor_tag(row['feature'], ''))
        ftype = feature_type(row['task'], row['feature'], row['measure'], row['unit'])
        row.update(n_pairs=len(g), icc=icc, icc_lo=lo, icc_hi=hi, pearson_r=float(np.corrcoef(a, b)[0, 1]),
                   spearman=float(spearmanr(a, b).statistic), bias=float(d.mean()), mae=float(np.abs(d).mean()),
                   loa_lower=float(d.mean() - 1.96 * d.std(ddof=1)), loa_upper=float(d.mean() + 1.96 * d.std(ddof=1)),
                   real_mean=float(a.mean()), real_between_sd=float(sd), standardized_bias=float(d.mean() / sd),
                   error_sd_over_between_sd=float(d.std(ddof=1) / sd), sensors=tag, site=site_group(tag), type=ftype,
                   coarse=COARSE[ftype], task_label=c.TASK_LABEL[(row['task'], row['condition'])])
        rows.append(row)
    return pd.DataFrame(rows)


def r2(y, frame, factors, weights):
    if not factors:
        return 0.0
    X = pd.get_dummies(frame[list(factors)].astype(str), drop_first=True).astype(float).values
    X = np.column_stack([np.ones(len(y)), X])
    w = np.sqrt(weights)
    beta, *_ = np.linalg.lstsq(X * w[:, None], y * w, rcond=None)
    fitted = X @ beta
    mean = np.average(y, weights=weights)
    return float(1 - np.sum(weights * (y - fitted) ** 2) / np.sum(weights * (y - mean) ** 2))


def shapley(frame, factors=('type', 'task_label', 'site'), weights=None):
    y = frame.icc.clip(-1, 1).values
    weights = np.ones(len(y)) if weights is None else np.asarray(weights, float)
    values, total = {}, r2(y, frame, factors, weights)
    from math import factorial
    n = len(factors)
    for factor in factors:
        others = [f for f in factors if f != factor]
        phi = 0.0
        for size in range(len(others) + 1):
            for subset in combinations(others, size):
                w = factorial(size) * factorial(n - size - 1) / factorial(n)
                phi += w * (r2(y, frame, list(subset) + [factor], weights) - r2(y, frame, list(subset), weights))
        values[factor] = phi
    values['total'] = total
    values['alone_' + factors[0]] = r2(y, frame, [factors[0]], weights)
    values['alone_' + factors[1]] = r2(y, frame, [factors[1]], weights)
    values['alone_' + factors[2]] = r2(y, frame, [factors[2]], weights)
    return values


def relevance(atlas, draws=5000, seed=7):
    """Folded univariate AUC on the full labelled cohort plus a joint label-permutation null."""
    X = pd.read_csv(c.MATRIX).set_index('subject')
    cat = pd.read_csv(c.CATALOG, dtype=str).fillna('')
    imu = cat[cat.modality == 'imu']
    keys = ['task', 'condition', 'feature', 'measure', 'side', 'axis', 'unit']
    merged = atlas.merge(imu[keys + ['feature_id']], on=keys, how='left')
    if merged.feature_id.notna().sum() and merged.duplicated(keys).any():
        merged = merged.drop_duplicates(keys)
    lab = c.labels()
    y = lab.recurrent.dropna()
    subjects = y.index.intersection(X.index)
    y = y.loc[subjects].values.astype(int)
    rng = np.random.default_rng(seed)
    perms = np.array([rng.permutation(y) for _ in range(draws)])
    observed, null_auc = [], []
    for fid in merged.feature_id:
        if not isinstance(fid, str) or fid not in X.columns:
            observed.append(np.nan)
            null_auc.append(np.full(draws, np.nan))
            continue
        values = X.loc[subjects, fid].values.astype(float)
        mask = np.isfinite(values)
        if mask.sum() < 15 or len(np.unique(y[mask])) < 2:
            observed.append(np.nan)
            null_auc.append(np.full(draws, np.nan))
            continue
        ranks = pd.Series(values[mask]).rank().values
        def aucs(labels):
            labels = np.atleast_2d(labels)
            n1 = labels.sum(1)
            n0 = mask.sum() - n1
            with np.errstate(invalid='ignore', divide='ignore'):
                return (labels @ ranks - n1 * (n1 + 1) / 2) / (n1 * n0)
        observed.append(float(aucs(y[mask])[0]))
        null_auc.append(aucs(perms[:, mask]))
    merged['auc_recurrent'] = observed
    merged['folded_auc'] = (merged.auc_recurrent - 0.5).abs() + 0.5
    null = np.abs(np.vstack(null_auc) - 0.5) + 0.5            # features x draws
    with np.errstate(invalid='ignore'):
        merged['perm_p'] = [(np.sum(null[i] >= merged.folded_auc.iloc[i]) + 1) / (draws + 1) if np.isfinite(merged.folded_auc.iloc[i]) else np.nan for i in range(len(merged))]
    p = merged.perm_p.values
    ok = np.isfinite(p)
    q = np.full(len(p), np.nan)
    order = np.argsort(p[ok])
    ranked = p[ok][order] * ok.sum() / (np.arange(ok.sum()) + 1)
    q_ok = np.minimum.accumulate(ranked[::-1])[::-1]
    tmp = np.empty(ok.sum())
    tmp[order] = np.minimum(q_ok, 1)
    q[ok] = tmp
    merged['bh_q'] = q
    in_map = np.isfinite(merged.folded_auc.values)
    recon = (merged.icc.values >= ICC_OK) & in_map
    assoc_obs = (merged.folded_auc.values >= AUC_OK) & in_map
    null_ok = np.nan_to_num(null, nan=0) >= AUC_OK
    corner_null = null_ok[recon].sum(0)
    assoc_null = null_ok[in_map].sum(0)
    summary = dict(features_in_map=int(in_map.sum()), labelled_subjects=int(len(y)), positives=int(y.sum()), draws=draws,
                   reconstructable=int(recon.sum()), associated_observed=int(assoc_obs.sum()),
                   associated_null_median=float(np.median(assoc_null)), associated_null_95=float(np.percentile(assoc_null, 95)),
                   associated_perm_p=float((np.sum(assoc_null >= assoc_obs.sum()) + 1) / (draws + 1)),
                   corner_observed=int((recon & assoc_obs).sum()), corner_null_median=float(np.median(corner_null)),
                   corner_null_95=float(np.percentile(corner_null, 95)),
                   corner_perm_p_high=float((np.sum(corner_null >= (recon & assoc_obs).sum()) + 1) / (draws + 1)),
                   expected_corner_if_independent=float(recon.sum() * assoc_obs.sum() / in_map.sum()),
                   min_bh_q=float(np.nanmin(q)) if ok.any() else None, features_q_below_0_1=int(np.nansum(q < 0.1)))
    return merged, summary, corner_null, assoc_null


def clusters(atlas, P, threshold=0.9):
    """Group features whose real participant values are near-duplicates (|Spearman| >= threshold)."""
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform
    wide = P.assign(key=P[c.FEATURE_KEYS].astype(str).agg('|'.join, axis=1)).pivot(index='subject', columns='key', values='real')
    keys = atlas[c.FEATURE_KEYS].astype(str).agg('|'.join, axis=1)
    wide = wide[keys]
    rho = wide.corr(method='spearman', min_periods=8).abs().fillna(0).values
    np.fill_diagonal(rho, 1)
    distance = np.clip(1 - rho, 0, 1)
    labels = np.zeros(len(keys), int)
    offset = 0
    for task, idx in atlas.groupby(['task', 'condition']).indices.items():
        if len(idx) == 1:
            labels[idx] = offset + 1
            offset += 1
            continue
        sub = squareform(distance[np.ix_(idx, idx)], checks=False)
        found = fcluster(linkage(sub, 'average'), 1 - threshold, criterion='distance')
        labels[idx] = found + offset
        offset += found.max()
    return labels


def figures(atlas, shap, summary, corner_null):
    plt = c.style()
    from matplotlib.lines import Line2D
    colours = {'Event timing & counts': c.BLUE, 'Movement speed, range & posture': c.AQUA, 'Variability & standing sway': c.ACCENT}
    # ---------------------------------------------------------------- ranked strips
    order = [c.TASK_LABEL[t] for t in c.TASKS]
    counts = atlas.groupby('task_label').size().reindex(order).fillna(0).values
    widths = np.maximum(np.sqrt(counts), 4.6)
    fig, axes = plt.subplots(1, len(order), figsize=(13.5, 3.9), sharey=True, gridspec_kw=dict(width_ratios=widths, wspace=0.06))
    highlight = {('walk', 'cadence'): 'cadence', ('walk', 'gait_speed'): 'gait speed', ('walk', 'stride_time_cv'): 'stride-time CV',
                 ('turn_360', 'turn_duration'): 'turn duration', ('turn_360', 'turn_peak_angular_speed'): 'peak turn speed',
                 ('sit_to_stand', 'five_rise_duration'): 'five-rise time', ('sit_to_stand', 'complete_rise_count'): 'rise count',
                 ('tug', 'tug_180_turn_duration'): '180° turn time'}
    sway_marks = {('sway', 'eyes_closed', 'sway_power_AP'): 'sway power AP', ('sway', 'eyes_open', 'sway_extended_lumbar_acceleration_mean_absolute_deviation_AP'): 'mean |acc| AP'}
    for ax, label in zip(axes, order):
        g = atlas[atlas.task_label == label].sort_values('icc', ascending=False).reset_index(drop=True)
        x = np.arange(len(g))
        ax.axhspan(ICC_OK, 1.02, color=c.NEUTRAL, zorder=0, lw=0)
        ax.vlines(x, g.icc_lo.clip(-0.5, 1), g.icc_hi.clip(-0.5, 1), color=[colours[k] for k in g.coarse], alpha=0.35, lw=0.8)
        ax.scatter(x, g.icc.clip(-0.5, 1), s=10 if len(g) > 60 else 16, c=[colours[k] for k in g.coarse], zorder=3, lw=0)
        ok = (g.icc >= ICC_OK).mean() * 100
        ax.set_title(f'{label}\n{ok:.0f}% of {len(g)}', fontsize=10)
        ax.set_xticks([])
        ax.set_xlim(-1, len(g))
        done = set()
        for i, r in g.iterrows():
            name = highlight.get((r.task, r.feature)) or sway_marks.get((r.task, r.condition, r.feature))
            if not name or name in done:
                continue
            done.add(name)
            y = max(r.icc, -0.5)
            ax.scatter([i], [y], s=34, facecolor='none', edgecolor=c.INK, lw=0.9, zorder=4)
            offsets = {'cadence': (8, -3), 'gait speed': (8, 4), 'stride-time CV': (8, -12), 'turn duration': (4, -13),
                       'peak turn speed': (6, -24), 'five-rise time': (6, -6), 'rise count': (-8, 6), '180° turn time': (6, -12),
                       'sway power AP': (8, 6), 'mean |acc| AP': (8, 8)}
            dx, dy = offsets.get(name, (6, 6))
            ax.annotate(name, (i, y), xytext=(dx, dy), textcoords='offset points', fontsize=8.5, color=c.INK,
                        ha='right' if dx < 0 else 'left', va='center')
    axes[0].set_ylabel('Agreement, ICC(A,1)')
    axes[0].set_ylim(-0.5, 1.02)
    for ax in axes[1:]:
        ax.spines['left'].set_visible(False)
        ax.tick_params(left=False)
    handles = [Line2D([], [], marker='o', ls='', color=v, label=k) for k, v in colours.items()]
    fig.legend(handles=handles, loc='lower center', ncol=3, bbox_to_anchor=(0.5, -0.07))
    fig.text(0.5, -0.115, 'Features ranked within each test by agreement; bars: 95% participant-bootstrap interval; grey band: ICC ≥ 0.75.', ha='center', fontsize=9, color=c.MUTED)
    c.save(fig, OUT / 'ranked_feature_agreement')
    plt.close(fig)
    # ---------------------------------------------------------------- by type + variance explained
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10.5, 3.9), gridspec_kw=dict(width_ratios=[2.3, 1], wspace=0.35))
    types = atlas.groupby('type').icc.median().reindex(TYPE_ORDER).dropna().sort_values().index.tolist()
    rng = np.random.default_rng(1)
    for i, t in enumerate(types):
        g = atlas[atlas.type == t]
        colour = colours[COARSE[t]]
        ax.scatter(g.icc.clip(-0.5, 1), i + rng.uniform(-0.18, 0.18, len(g)), s=8, color=colour, alpha=0.45, lw=0)
        q1, med, q3 = np.percentile(g.icc, [25, 50, 75])
        ax.plot([q1, q3], [i, i], color=c.INK, lw=2.2, solid_capstyle='round', zorder=4)
        ax.scatter([med], [i], s=46, color=c.WHITE, edgecolor=c.INK, lw=1.4, zorder=5)
        ax.text(1.04, i, f'{len(g)}', va='center', fontsize=9, color=c.MUTED, transform=ax.get_yaxis_transform())
    ax.axvline(ICC_OK, color=c.MUTED, lw=0.8, ls='--')
    ax.set_yticks(range(len(types)), types)
    ax.set_xlabel('Agreement, ICC(A,1)')
    ax.set_xlim(-0.5, 1)
    ax.text(1.04, len(types) - 0.35, 'n', fontsize=9, color=c.MUTED, transform=ax.get_yaxis_transform())
    names = {'type': 'Feature type', 'task_label': 'Test', 'site': 'Sensor site'}
    vals = [shap['all'][k] for k in names]
    best = int(np.argmax(vals))
    bx.barh(range(3), vals, color=[c.ACCENT if i == best else c.BLUE_LIGHT for i in range(3)], height=0.55)
    for i, v in enumerate(vals):
        bx.text(v + 0.005, i, f'{v:.2f}', va='center', fontsize=10)
    bx.set_yticks(range(3), list(names.values()))
    bx.invert_yaxis()
    bx.set_xlabel('Share of ICC variance explained\n(Shapley $R^2$)')
    bx.set_xlim(0, max(vals) * 1.3)
    c.save(fig, OUT / 'feature_agreement_by_measurement_type')
    plt.close(fig)
    # ---------------------------------------------------------------- calibrated relevance map
    m = atlas[np.isfinite(atlas.folded_auc)]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10.5, 4.0), gridspec_kw=dict(width_ratios=[2.2, 1], wspace=0.3))
    ax.add_patch(plt.Rectangle((ICC_OK, AUC_OK), 1.02 - ICC_OK, 0.95 - AUC_OK, color=c.NEUTRAL, lw=0, zorder=0))
    for coarse, colour in colours.items():
        g = m[m.coarse == coarse]
        ax.scatter(g.icc.clip(-0.3, 1), g.folded_auc, s=12, color=colour, alpha=0.6, lw=0, label=coarse)
    sig = m[m.bh_q < 0.1]
    if len(sig):
        ax.scatter(sig.icc.clip(-0.3, 1), sig.folded_auc, s=40, facecolor='none', edgecolor=c.INK, lw=0.9, label='FDR q < 0.10')
    ax.axvline(ICC_OK, color=c.MUTED, lw=0.8, ls='--')
    ax.axhline(AUC_OK, color=c.MUTED, lw=0.8, ls='--')
    ax.set_xlabel('Reconstructability, ICC(A,1)')
    ax.set_ylabel('Fall association, folded AUC')
    ax.set_xlim(-0.3, 1.02)
    ax.set_ylim(0.5, 0.95)
    ax.legend(loc='upper left', fontsize=9, handletextpad=0.2)
    if len(sig):
        ax.text(0.99, 0.02, f'{len(sig)} features pass FDR q < 0.10;\nall have ICC ≤ {sig.icc.max():.2f}', transform=ax.transAxes, ha='right', va='bottom', fontsize=9.5, color=c.INK)
    bins = np.arange(-0.5, max(corner_null.max(), summary['corner_observed']) + 1.5)
    bx.hist(corner_null, bins=bins, color=c.BLUE_LIGHT, edgecolor=c.WHITE)
    bx.axvline(summary['corner_observed'], color=c.ACCENT, lw=2)
    bx.text(summary['corner_observed'] + 0.3, bx.get_ylim()[1] * 0.9, f"observed {summary['corner_observed']}", color=c.ACCENT, fontsize=10)
    bx.set_xlabel('Features in the shaded corner\nunder shuffled fall labels')
    bx.set_ylabel('Permutations')
    c.save(fig, OUT / 'feature_relevance_vs_agreement')
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    clips = c.clip_table()
    tags = sensor_map(clips)
    P = participant_table()
    P.to_csv(OUT / 'participant_values.csv', index=False)
    atlas = agreement(P, tags)
    atlas['cluster'] = clusters(atlas, P)
    atlas, summary, corner_null, assoc_null = relevance(atlas)
    shap = {'all': shapley(atlas), 'dynamic_tests': shapley(atlas[atlas.task != 'sway']), 'standing_tests': shapley(atlas[atlas.task == 'sway'], factors=('type', 'task_label', 'site'))}
    weights = 1 / atlas.groupby('task_label').icc.transform('size')
    shap['all_task_weighted'] = shapley(atlas, weights=weights)
    pd.DataFrame(shap).T.to_csv(OUT / 'variance_explained.csv')
    tsum = atlas.groupby('type').agg(features=('icc', 'size'), clusters=('cluster', 'nunique'), median_icc=('icc', 'median'),
                                      q1=('icc', lambda v: np.percentile(v, 25)), q3=('icc', lambda v: np.percentile(v, 75)),
                                      share_icc_075=('icc', lambda v: float((v >= ICC_OK).mean())),
                                      share_lower_ci_075=('icc_lo', lambda v: float((v >= ICC_OK).mean())),
                                      median_abs_std_bias=('standardized_bias', lambda v: float(np.median(np.abs(v))))).reindex(TYPE_ORDER)
    tsum.to_csv(OUT / 'type_summary.csv')
    task_sum = atlas.groupby('task_label').agg(features=('icc', 'size'), clusters=('cluster', 'nunique'), median_icc=('icc', 'median'),
                                               share_icc_075=('icc', lambda v: float((v >= ICC_OK).mean())))
    task_sum.to_csv(OUT / 'task_summary.csv')
    site_sum = atlas.groupby('site').agg(features=('icc', 'size'), median_icc=('icc', 'median'), share_icc_075=('icc', lambda v: float((v >= ICC_OK).mean())))
    site_sum.to_csv(OUT / 'site_summary.csv')
    in_map = atlas[np.isfinite(atlas.folded_auc)]
    corner = in_map[(in_map.icc >= ICC_OK) & (in_map.folded_auc >= AUC_OK)]
    summary.update(features_total=int(len(atlas)), clusters_total=int(atlas.cluster.nunique()), min_pairs=MIN_PAIRS,
                   clusters_in_map=int(in_map.cluster.nunique()), clusters_reconstructable=int(in_map[in_map.icc >= ICC_OK].cluster.nunique()),
                   clusters_associated=int(in_map[in_map.folded_auc >= AUC_OK].cluster.nunique()), clusters_corner=int(corner.cluster.nunique()),
                   corner_features=corner[['task_label', 'feature', 'measure', 'axis', 'n_pairs', 'icc', 'folded_auc', 'perm_p']].to_dict('records'),
                   shapley=shap)
    atlas.to_csv(OUT / 'atlas.csv', index=False)
    pd.DataFrame(dict(corner_null=corner_null, associated_null=assoc_null)).to_csv(OUT / 'permutation_null_counts.csv', index=False)
    c.write_json(OUT / 'summary.json', summary)
    figures(atlas, shap, summary, corner_null)
    pd.set_option('display.width', 220)
    print(tsum.round(3).to_string())
    print(task_sum.round(3).to_string())
    print(site_sum.round(3).to_string())
    print(pd.DataFrame(shap).T.round(3).to_string())
    print({k: v for k, v in summary.items() if k not in ('corner_features', 'shapley')})
    print(pd.DataFrame(summary['corner_features']).round(3).to_string())


if __name__ == '__main__':
    main()
