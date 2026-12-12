"""Participant-level association statistics for the movement–clinical screen."""

import hashlib
import numpy as np
from scipy import stats


def rng_for(name, seed=20261026):
    return np.random.default_rng(seed + int(hashlib.sha256(name.encode()).hexdigest()[:8], 16))


def normalize(values, axis=0):
    centered = values - values.mean(axis=axis, keepdims=True)
    scale = np.sqrt((centered ** 2).sum(axis=axis, keepdims=True))
    return np.divide(centered, scale, out=np.full_like(centered, np.nan), where=scale > 0)


def adjust(pvalues, dependence=False):
    pvalues = np.asarray(pvalues, float)
    result = np.full(len(pvalues), np.nan)
    valid = np.flatnonzero(np.isfinite(pvalues))
    order = valid[np.argsort(pvalues[valid])]
    factor = np.sum(1 / np.arange(1, len(order) + 1)) if dependence else 1
    values = pvalues[order] * len(order) * factor / np.arange(1, len(order) + 1)
    result[order] = np.minimum(1, np.minimum.accumulate(values[::-1])[::-1])
    return result


def screen_group(x, y, covariates, name, binary=False, permutations=99999, bootstraps=999):
    """Columns share complete subjects; all resampling is across participants."""
    n, count = x.shape
    xr, yr = stats.rankdata(x, axis=0), stats.rankdata(y)
    xn, yn = normalize(xr), normalize(yr)
    rho = xn.T @ yn
    pearson = normalize(x).T @ normalize(y)
    rng = rng_for('permutation:' + name)
    exceed = np.zeros(count, int)
    for start in range(0, permutations, 5000):
        size = min(5000, permutations - start)
        indices = rng.random((size, n)).argsort(axis=1)
        null = yn[indices] @ xn
        exceed += (np.abs(null) >= np.abs(rho)[None, :] - 1e-12).sum(axis=0)
    pvalue = (exceed + 1) / (permutations + 1)
    rng = rng_for('bootstrap:' + name)
    indices = rng.integers(0, n, (bootstraps, n))
    yboot = normalize(stats.rankdata(y[indices], axis=1), axis=1)
    limits = np.full((2, count), np.nan)
    valid_boot = np.zeros(count, int)
    for start in range(0, count, 16):
        xb = normalize(stats.rankdata(x[indices, start:start + 16], axis=1), axis=1)
        effects = (xb * yboot[:, :, None]).sum(axis=1)
        limits[:, start:start + 16] = np.nanpercentile(effects, [2.5, 97.5], axis=0)
        valid_boot[start:start + 16] = np.isfinite(effects).sum(axis=0)
    loo = []
    for omitted in range(n):
        keep = np.arange(n) != omitted
        loo.append(normalize(stats.rankdata(x[keep], axis=0)).T @ normalize(stats.rankdata(y[keep])))
    loo = np.asarray(loo)
    results = dict(n=np.repeat(n, count), spearman_rho=rho, rho_ci_low=limits[0], rho_ci_high=limits[1], valid_bootstraps=valid_boot, pearson_r=pearson, p_permutation=pvalue, permutation_exceedances=exceed, loo_rho_min=np.nanmin(loo, axis=0), loo_rho_max=np.nanmax(loo, axis=0))
    if binary:
        first, second = y == 1, y == 0
        u = xr[first].sum(axis=0) - first.sum() * (first.sum() + 1) / 2
        biserial = 2 * u / (first.sum() * second.sum()) - 1
        group_rng = rng_for('binary-bootstrap:' + name)
        a = group_rng.integers(0, first.sum(), (bootstraps, first.sum()))
        b = group_rng.integers(0, second.sum(), (bootstraps, second.sum()))
        group_ci = np.full((2, count), np.nan)
        for column in range(count):
            aa, bb = x[first, column][a], x[second, column][b]
            differences = aa[:, :, None] - bb[:, None, :]
            effects = np.sign(differences).mean(axis=(1, 2))
            group_ci[:, column] = np.quantile(effects, [0.025, 0.975])
        results.update(n_group1=np.repeat(first.sum(), count), n_group0=np.repeat(second.sum(), count), median_group1=np.median(x[first], axis=0), median_group0=np.median(x[second], axis=0), rank_biserial=biserial, rank_biserial_ci_low=group_ci[0], rank_biserial_ci_high=group_ci[1])
    if n >= 25 and covariates is not None:
        design = np.column_stack([np.ones(n), stats.rankdata(covariates[:, 0]), covariates[:, 1]])
        if np.linalg.matrix_rank(design) == 3:
            residual_x = xr - design @ np.linalg.lstsq(design, xr, rcond=None)[0]
            residual_y = yr - design @ np.linalg.lstsq(design, yr, rcond=None)[0]
            partial = np.clip(normalize(residual_x).T @ normalize(residual_y), -1, 1)
            df = n - 4
            statistic = partial * np.sqrt(df / np.maximum(1 - partial ** 2, 1e-15))
            results.update(partial_rho_age_sex=partial, partial_p_approx=2 * stats.t.sf(np.abs(statistic), df), partial_n=np.repeat(n, count))
    return results


def simple_rho(x, y, binary=False):
    keep = np.isfinite(x) & np.isfinite(y)
    x, y = x[keep], y[keep]
    enough_groups = not binary or min((y == 0).sum(), (y == 1).sum()) >= 5
    valid = len(x) >= 10 and len(np.unique(x)) > 1 and len(np.unique(y)) > 1 and enough_groups
    return len(x), float(stats.spearmanr(x, y).statistic) if valid else np.nan


def agreement(x, y, name):
    difference, mean = x - y, (x + y) / 2
    bias, sd = difference.mean(), difference.std(ddof=1)
    rng = rng_for('agreement:' + name)
    bootstrap = difference[rng.integers(0, len(x), (1999, len(x)))]
    means, sds = bootstrap.mean(axis=1), bootstrap.std(axis=1, ddof=1)
    result = dict(n=len(x), bias=bias, difference_sd=sd, lower_limit=bias - 1.96 * sd, upper_limit=bias + 1.96 * sd, mae=np.abs(difference).mean(), rmse=np.sqrt((difference ** 2).mean()), difference_mean_rho=stats.spearmanr(difference, mean).statistic)
    for key, values in [('bias', means), ('lower_limit', means - 1.96 * sds), ('upper_limit', means + 1.96 * sds)]:
        result[key + '_ci_low'], result[key + '_ci_high'] = np.quantile(values, [0.025, 0.975])
    return result
