"""Repeated leave-pair-out fits. Reuse only the label-independent transforms of each training split."""

from itertools import combinations

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit

from .. import evaluate as ev


def fit(train, y, test, strength):
    """Same L2 logistic loss, unpenalized intercept and L-BFGS settings as evaluate.ridge."""
    penalty = 1 / strength
    n = len(y)

    def objective(params):
        coef = params[:-1]
        logits = train @ coef + params[-1]
        loss = np.logaddexp(0, logits).sum() - y @ logits + .5 * penalty * (coef @ coef)
        residual = expit(logits) - y
        grad = np.empty_like(params)
        grad[:-1] = train.T @ residual + penalty * coef
        grad[-1] = residual.sum()
        return loss / n, grad / n

    options = dict(gtol=1e-6, ftol=64 * np.finfo(float).eps, maxls=50, maxiter=5000)
    result = minimize(objective, np.zeros(train.shape[1] + 1), method='L-BFGS-B', jac=True, options=options)
    if not result.success:
        return ev.ridge(train, y, test, strength)[1]
    return expit(test @ result.x[:-1] + result.x[-1])


def data(task, cohort, source):
    key = source, task
    where = ev.STATE['embedding_subjects'][key]
    matrix = ev.STATE['embedding'][key][[where.index(s) for s in cohort]]
    frame, catalog = ev.STATE['features'][key]
    construct = pd.factorize(catalog[ev.legacy.CONSTRUCT_KEYS].fillna('').astype(str).agg('|'.join, axis=1))[0]
    camera = catalog.channel.map(ev.legacy.channel_rank).to_numpy()
    return matrix, frame.loc[cohort].to_numpy(float), construct, camera


def transform(data, train, test):
    matrix, features, construct, camera = data
    encoded = ev.rotate(matrix[train], matrix[test])
    left, right = features[train], features[test]
    present = np.isfinite(left).sum(0)
    order = np.lexsort((camera, -present, construct))
    pick = np.sort(order[np.r_[True, np.diff(construct[order]) != 0]])
    keep = pick[present[pick] >= .75 * len(train)]
    left, right = left[:, keep], right[:, keep]
    median = np.nanmedian(left, axis=0)
    left = np.where(np.isfinite(left), left, median)
    right = np.where(np.isfinite(right), right, median)
    varying = left.std(0) > 1e-12
    left, right = left[:, varying], right[:, varying]
    mean, scale = left.mean(0), left.std(0)
    return encoded, (left - mean) / scale, (right - mean) / scale


def rankings(values, labels, counts):
    """Two-group ANOVA, evaluating all assignments for this split together."""
    cases = labels.sum(1, keepdims=True)
    controls = labels.shape[1] - cases
    positive = labels @ values
    negative = (1 - labels) @ values
    correction = (positive + negative) ** 2 / len(values)
    between = positive ** 2 / cases + negative ** 2 / controls - correction
    within = (values ** 2).sum(0) - correction - between
    with np.errstate(divide='ignore', invalid='ignore'):
        scores = between / (within / (len(values) - 2))
    scores = np.where(np.isnan(scores), 0., scores)
    order = np.argsort(-scores, axis=1, kind='stable')
    # Reproduce sklearn's summation order when rounding could break a selection tie.
    borderline = np.zeros(len(labels), dtype=bool)
    for count in counts:
        if 0 < count < order.shape[1]:
            edge = np.take_along_axis(scores, order[:, count-1:count+1], axis=1)
            borderline |= np.isclose(edge[:, 0], edge[:, 1], atol=1e-10, rtol=1e-10)
    for i in np.flatnonzero(borderline):
        order[i] = ev.ranking(values, labels[i])
    return order


def evaluate_pairs(task, cohort, labels, strengths, counts, first=0, step=1):
    """Each worker owns a disjoint set of pairs. Return correct counts by draw, model and use."""
    indices = np.arange(len(cohort))
    blocks = [data(task, cohort, source) for source in ['imu', 'video']]
    result = np.zeros((len(labels), 3, 3, len(counts)))
    total = np.zeros(len(labels), dtype=int)
    for pair, (a, b) in enumerate(combinations(indices, 2)):
        if pair % step != first:
            continue
        draws = np.flatnonzero(labels[:, a] != labels[:, b])
        if not len(draws):
            continue
        train = indices[(indices != a) & (indices != b)]
        y = labels[draws][:, train].astype(float)
        delta = np.empty((len(draws), 2, 2, len(counts)))
        for source, block in enumerate(blocks):
            (x, z), left, right = transform(block, train, [a, b])
            order = rankings(left, y, counts)
            for i, draw in enumerate(draws):
                strength = strengths[draw]
                scores = fit(x, y[i], z, strength)
                delta[i, source, 0] = scores[0] - scores[1]
                cache = {}
                for j, count in enumerate(counts):
                    size = min(count or left.shape[1], left.shape[1])
                    if size not in cache:
                        take = order[i, :size]
                        u, v = ev.rotate(left[:, take], right[:, take])
                        scores = fit(u, y[i], v, strength)
                        cache[size] = scores[0] - scores[1]
                    delta[i, source, 1, j] = cache[size]
        fused = np.concatenate([delta, delta.mean(axis=1, keepdims=True)], axis=1)
        fused = np.concatenate([fused, fused.mean(axis=2, keepdims=True)], axis=2)
        sign = 2 * labels[draws, a].astype(float) - 1
        result[draws] += .5 + .5 * np.sign(fused * sign[:, None, None, None])
        total[draws] += 1
    return result, total
