"""Participant-level statistics for the movement feature cohort report."""

import numpy as np
from scipy import optimize, stats


def bh_adjust(values):
    values = np.asarray(values, float)
    result = np.full(len(values), np.nan)
    valid = np.flatnonzero(np.isfinite(values))
    order = valid[np.argsort(values[valid])]
    result[order] = np.minimum(1, np.minimum.accumulate((values[order] * len(order) / np.arange(1, len(order) + 1))[::-1])[::-1])
    return result


def icc_components(values):
    """Balanced two-way ANOVA; signed ICCs and untruncated moment components."""
    values = np.asarray(values, float)
    n, k = values.shape[-2:]
    grand = values.mean(axis=(-2, -1), keepdims=True)
    subjects = values.mean(axis=-1, keepdims=True)
    views = values.mean(axis=-2, keepdims=True)
    ms_subject = k * ((subjects - grand) ** 2).sum(axis=(-2, -1)) / (n - 1)
    ms_view = n * ((views - grand) ** 2).sum(axis=(-2, -1)) / (k - 1)
    ms_error = ((values - subjects - views + grand) ** 2).sum(axis=(-2, -1)) / ((n - 1) * (k - 1))
    denominator = ms_subject + (k - 1) * ms_error + k * (ms_view - ms_error) / n
    with np.errstate(divide='ignore', invalid='ignore'):
        absolute = (ms_subject - ms_error) / denominator
        consistency = (ms_subject - ms_error) / (ms_subject + (k - 1) * ms_error)
    return absolute, consistency, (ms_subject - ms_error) / k, (ms_view - ms_error) / n, ms_error


def reliability(values, rng, samples=999):
    values = np.asarray(values, float)
    absolute, consistency, between, camera, residual = icc_components(values)
    index = rng.integers(0, len(values), (samples, len(values)))
    boot = icc_components(values[index])[0]
    boot = boot[np.isfinite(boot)]
    bounds = np.percentile(boot, [2.5, 97.5]) if len(boot) else [np.nan, np.nan]
    within = np.sqrt(np.mean(np.var(values, axis=1, ddof=1)))
    sem = np.sqrt(max(0, camera) + max(0, residual))
    return dict(n_subjects=len(values), n_views=values.shape[1], icc_absolute=absolute, icc_consistency=consistency, ci_low=bounds[0], ci_high=bounds[1], bootstrap_valid=len(boot), between_variance_raw=between, camera_variance_raw=camera, residual_variance=residual, within_subject_sd=within, sem_camera=sem, mdc95_camera=1.96 * np.sqrt(2) * sem)


def random_intercept(y, design, groups, reml=False):
    """Profile likelihood for y = X beta + subject intercept + residual."""
    y, design = np.asarray(y, float), np.asarray(design, float)
    _, codes = np.unique(groups, return_inverse=True)
    counts = np.bincount(codes)
    sums_x = np.zeros((len(counts), design.shape[1]))
    np.add.at(sums_x, codes, design)
    sums_y = np.bincount(codes, weights=y)
    n, p = design.shape

    def evaluate(ratio):
        weight = ratio / (1 + ratio * counts)
        inverse_x = design - weight[codes, None] * sums_x[codes]
        inverse_y = y - weight[codes] * sums_y[codes]
        information = design.T @ inverse_x
        beta = np.linalg.solve(information, design.T @ inverse_y)
        residual = y - design @ beta
        sums_residual = np.bincount(codes, weights=residual)
        quadratic = residual @ residual - np.sum(weight * sums_residual ** 2)
        variance = max(quadratic / (n - p if reml else n), np.finfo(float).tiny)
        logdet = np.log1p(ratio * counts).sum()
        objective = (n - p if reml else n) * (np.log(2 * np.pi * variance) + 1) + logdet
        if reml:
            objective += np.linalg.slogdet(information)[1]
        return objective / 2, beta, variance, np.linalg.inv(information) * variance

    fit = optimize.minimize_scalar(lambda log_ratio: evaluate(np.exp(log_ratio))[0], bounds=(-16, 16), method='bounded')
    ratio = np.exp(fit.x)
    if evaluate(0)[0] <= evaluate(ratio)[0]:
        ratio = 0
    objective, beta, variance, covariance = evaluate(ratio)
    return dict(beta=beta, covariance=covariance, residual_variance=variance, subject_variance=ratio * variance, log_likelihood=-objective, ratio=ratio, converged=bool(fit.success), upper_boundary=fit.x > 15.9)


def paired_effect(first, second, rng, samples=999):
    delta = np.asarray(second) - np.asarray(first)
    sd = np.std(delta, ddof=1)
    index = rng.integers(0, len(delta), (samples, len(delta)))
    bounds = np.percentile(delta[index].mean(axis=1), [2.5, 97.5])
    return dict(n_pairs=len(delta), mean_difference=delta.mean(), median_difference=np.median(delta), ci_low=bounds[0], ci_high=bounds[1], cohen_dz=delta.mean() / sd if sd > 0 else np.nan, p_value=stats.ttest_1samp(delta, 0).pvalue if sd > 0 else (1.0 if delta.mean() == 0 else np.nan))


def correlation(first, second, rng, samples=999):
    first, second = np.asarray(first, float), np.asarray(second, float)
    if len(first) < 6 or np.unique(first).size < 2 or np.unique(second).size < 2:
        return dict(n_subjects=len(first), pearson_r=np.nan, spearman_rho=np.nan, p_value=np.nan, ci_low=np.nan, ci_high=np.nan)
    rho, p = stats.spearmanr(first, second)
    index = rng.integers(0, len(first), (samples, len(first)))
    a, b = stats.rankdata(first[index], axis=1), stats.rankdata(second[index], axis=1)
    a, b = a - a.mean(axis=1, keepdims=True), b - b.mean(axis=1, keepdims=True)
    denominator = np.sqrt((a * a).sum(axis=1) * (b * b).sum(axis=1))
    boot = np.divide((a * b).sum(axis=1), denominator, out=np.full(samples, np.nan), where=denominator > 0)
    low, high = np.nanpercentile(boot, [2.5, 97.5])
    loo = [stats.spearmanr(np.delete(first, i), np.delete(second, i)).statistic for i in range(len(first))]
    return dict(n_subjects=len(first), pearson_r=stats.pearsonr(first, second).statistic, spearman_rho=rho, p_value=p, ci_low=low, ci_high=high, leave_one_out_low=np.nanmin(loo), leave_one_out_high=np.nanmax(loo))


def bland_altman(first, second, rng, samples=999):
    difference = np.asarray(first) - np.asarray(second)
    sd, bias = difference.std(ddof=1), difference.mean()
    index = rng.integers(0, len(difference), (samples, len(difference)))
    boot = difference[index]
    means, deviations = boot.mean(axis=1), boot.std(axis=1, ddof=1)
    bounds = [np.percentile(value, [2.5, 97.5]) for value in [means, means - 1.96 * deviations, means + 1.96 * deviations]]
    return dict(bias=bias, sd_difference=sd, loa_low=bias - 1.96 * sd, loa_high=bias + 1.96 * sd, bias_ci_low=bounds[0][0], bias_ci_high=bounds[0][1], lower_loa_ci_low=bounds[1][0], lower_loa_ci_high=bounds[1][1], upper_loa_ci_low=bounds[2][0], upper_loa_ci_high=bounds[2][1], empirical_difference_p025=np.percentile(difference, 2.5), empirical_difference_p975=np.percentile(difference, 97.5), difference_skew=stats.skew(difference) if sd > 0 else 0)
