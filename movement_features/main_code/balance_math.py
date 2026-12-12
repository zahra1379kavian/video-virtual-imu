"""Covariance ellipses and sample entropy of continuous, filtered sway signals."""

import numpy as np
from scipy.spatial import cKDTree


SWAY_PARAMETERS = dict(ellipse_probability=0.95, covariance_ddof=1, entropy_fs_hz=10, entropy_min_duration_s=20, entropy_min_samples=201, entropy_embedding=2, entropy_tolerance_sd=0.2)
SWAY_METHOD = 'Sample covariance, ddof=1; 95% bivariate-normal data ellipse (chi-square(2)=5.991464547); SampEn on the first fixed 20 continuous seconds, 201 samples at 10 Hz, m=2, r=0.2 sample SD, Chebyshev distance, no self matches'
SWAY_PUBLICATION = 'https://pmc.ncbi.nlm.nih.gov/articles/PMC10145104/; local fixed-10-Hz sample-entropy adaptation'


def sample_entropy(values, embedding=2, tolerance_sd=0.2):
    values = np.asarray(values, dtype=float)
    if len(values) < embedding + 2 or not np.isfinite(values).all():
        return None
    tolerance = tolerance_sd * np.std(values, ddof=1)
    if tolerance <= 1e-12:
        return None
    templates = np.lib.stride_tricks.sliding_window_view(values, embedding + 1)
    matches = []
    for dimension in (embedding, embedding + 1):
        tree = cKDTree(templates[:, :dimension])
        matches.append((tree.count_neighbors(tree, tolerance, p=np.inf) - len(templates)) / 2)
    return float(-np.log(matches[1] / matches[0])) if min(matches) > 0 else None


def sway_shape(times, values, axes, squared_unit):
    covariance = np.cov(values, rowvar=False, ddof=1)
    eigenvalues = np.maximum(np.linalg.eigvalsh(covariance), 0)
    chi_square = -2 * np.log(1 - SWAY_PARAMETERS['ellipse_probability'])
    result = [(f'covariance_{axes[0]}_{axes[0]}', float(covariance[0, 0]), squared_unit), (f'covariance_{axes[0]}_{axes[1]}', float(covariance[0, 1]), squared_unit), (f'covariance_{axes[1]}_{axes[1]}', float(covariance[1, 1]), squared_unit)]
    result.append(('ellipse_95_area', float(np.pi * chi_square * np.sqrt(np.prod(eigenvalues))), squared_unit))
    duration = times[-1] - times[0]
    grid = times[0] + np.arange(SWAY_PARAMETERS['entropy_min_samples']) / SWAY_PARAMETERS['entropy_fs_hz']
    eligible = duration >= SWAY_PARAMETERS['entropy_min_duration_s'] - 1e-8
    for axis, signal in zip(axes, values.T):
        entropy = sample_entropy(np.interp(grid, times, signal)) if eligible else None
        result.append((f'sample_entropy_{axis}', entropy, 'nat'))
    return result
