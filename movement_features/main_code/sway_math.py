"""Sway descriptors for continuous position, acceleration and angle trajectories.

Inputs are already filtered, uniformly sampled, gap-free windows. Signal domain
is explicit: an acceleration trace is never relabelled as displacement.
"""

import numpy as np
from scipy.integrate import trapezoid
from scipy.signal import fftconvolve, periodogram
from scipy.spatial import ConvexHull, cKDTree
from scipy.stats import kurtosis, skew

from balance_math import sample_entropy
from sway_catalog import sway_row


SWAY_SETTINGS = dict(lowpass_hz=3.5, analysis_fs_hz=10, minimum_s=2, spectral_minimum_s=10, nonlinear_minimum_s=20, embedding=2, tolerance_sd=0.2, mse_scales=[1, 2, 3, 4, 5], mse_min_samples=40, nonlinear_window_s=20, moving_window_s=2, cwt_frequencies=32, cwt_cycles=6, lyapunov_embedding=3, lyapunov_delay_s=0.1, lyapunov_theiler_s=1, lyapunov_fit_s=[0.1, 1])
NONLINEAR_IDS = {'39', '42', '43', '44', '45', '46', '47', '48', '49'}
UNITS = {'displacement': ('px', 'px^2', 'px/s', 'px^2/s^5', 'px^2/s^6'), 'position_m': ('m', 'm^2', 'm/s', 'm^2/s^5', 'm^2/s^6'), 'acceleration': ('m/s^2', 'm^2/s^4', 'm/s^3', 'm^2/s^5', 'm^2/s^6'), 'angle': ('degree', 'degree^2', 'degree/s', '', '')}


def approximate_entropy(values, embedding=2, tolerance_sd=0.2):
    tolerance = tolerance_sd * np.std(values, ddof=1)
    if len(values) < embedding + 2 or tolerance <= 1e-12:
        return None
    phi = []
    for size in (embedding, embedding + 1):
        templates = np.lib.stride_tricks.sliding_window_view(values, size)
        counts = cKDTree(templates).query_ball_point(templates, tolerance, p=np.inf, return_length=True)
        phi.append(np.log(counts / len(templates)).mean())
    return float(phi[0] - phi[1])


def discrete_entropy(symbols):
    counts = np.unique(symbols, return_counts=True, axis=0)[1]
    probability = counts / counts.sum()
    return float(-np.sum(probability * np.log(probability)))


def entropy_rate(values, order=2):
    symbols = (values > np.median(values)).astype(int)
    if len(values) < 50 or np.ptp(values) <= 1e-12:
        return None
    words = np.lib.stride_tricks.sliding_window_view(symbols, order + 1)
    return max(0., discrete_entropy(words) - discrete_entropy(words[:, :-1]))


def lempel_ziv(values):
    """LZ76 exhaustive parsing; return c(n)*log2(n)/n (can exceed one)."""
    if len(values) < 50 or np.ptp(values) <= 1e-12:
        return None
    symbols = ''.join((values > np.median(values)).astype(int).astype(str))
    complexity, prefix, length = 1, 1, 1
    while prefix + length <= len(symbols):
        word = symbols[prefix:prefix + length]
        if word in symbols[:prefix + length - 1]:
            length += 1
        else:
            complexity += 1
            prefix += length
            length = 1
    if length > 1:
        complexity += 1
    return float(complexity * np.log2(len(symbols)) / len(symbols))


def dfa(values):
    if len(values) < 100 or np.std(values) <= 1e-12:
        return None
    integrated = np.cumsum(values - np.mean(values))
    scales = np.unique(np.geomspace(4, len(values) // 4, 12).astype(int))
    sizes, fluctuation = [], []
    for size in scales:
        blocks = integrated[:len(values) // size * size].reshape(-1, size)
        x = np.arange(size) - (size - 1) / 2
        trend = blocks.mean(axis=1)[:, None] + (blocks @ x / (x @ x))[:, None] * x
        rms = np.sqrt(np.mean((blocks - trend) ** 2))
        if rms > 1e-12:
            sizes.append(size)
            fluctuation.append(rms)
    return float(np.polyfit(np.log(sizes), np.log(fluctuation), 1)[0]) if len(sizes) >= 4 else None


def lyapunov(values, fs=10):
    """Rosenstein finite-time divergence slope; not proof of deterministic chaos."""
    dimension = SWAY_SETTINGS['lyapunov_embedding']
    delay = max(1, round(SWAY_SETTINGS['lyapunov_delay_s'] * fs))
    horizon = round(SWAY_SETTINGS['lyapunov_fit_s'][1] * fs)
    theiler = round(SWAY_SETTINGS['lyapunov_theiler_s'] * fs)
    count = len(values) - (dimension - 1) * delay - horizon
    if count < 50 or np.std(values) <= 1e-12:
        return None
    embedded = np.column_stack([values[i * delay:i * delay + count + horizon] for i in range(dimension)])
    candidates = min(count, 2 * theiler + 3)
    distances, neighbors = cKDTree(embedded[:count]).query(embedded[:count], k=candidates)
    reference = np.arange(count)
    eligible = (np.abs(neighbors - reference[:, None]) > theiler) & (distances > 1e-12)
    keep = eligible.any(axis=1)
    first = reference[keep]
    second = neighbors[keep, np.argmax(eligible[keep], axis=1)]
    if len(first) < 20:
        return None
    divergence = []
    for offset in range(horizon + 1):
        separation = np.linalg.norm(embedded[first + offset] - embedded[second + offset], axis=1)
        finite = separation > 1e-12
        divergence.append(np.log(separation[finite]).mean() if finite.sum() >= 20 else np.nan)
    times = np.arange(horizon + 1) / fs
    selected = (times >= SWAY_SETTINGS['lyapunov_fit_s'][0]) & np.isfinite(divergence)
    return float(np.polyfit(times[selected], np.asarray(divergence)[selected], 1)[0]) if selected.sum() >= 4 else None


def wavelet_entropy(values):
    """Haar detail and final approximation energy; periodic extension at odd levels."""
    current = values - np.mean(values)
    energy = []
    while len(current) > 1:
        if len(current) % 2:
            current = np.r_[current, current[0]]
        energy.append(np.sum(((current[::2] - current[1::2]) / np.sqrt(2)) ** 2))
        current = (current[::2] + current[1::2]) / np.sqrt(2)
    energy.append(np.sum(current ** 2))
    total = np.sum(energy)
    if total <= 1e-18:
        return None
    probability = np.asarray(energy) / total
    return float(-np.sum(probability[probability > 0] * np.log(probability[probability > 0])))


def wavelet_spectrogram(times, values, fs=10):
    frequencies = np.geomspace(0.1, min(3.5, fs * 0.45), SWAY_SETTINGS['cwt_frequencies'])
    power = np.empty((len(frequencies), len(values), values.shape[1]), dtype=np.float32)
    valid = np.empty((len(frequencies), len(values)), dtype=bool)
    centered = values - values.mean(axis=0)
    for i, frequency in enumerate(frequencies):
        scale = SWAY_SETTINGS['cwt_cycles'] * fs / (2 * np.pi * frequency)
        offsets = np.arange(-int(np.ceil(4 * scale)), int(np.ceil(4 * scale)) + 1)
        wavelet = np.exp(1j * SWAY_SETTINGS['cwt_cycles'] * offsets / scale) * np.exp(-0.5 * (offsets / scale) ** 2)
        wavelet /= np.sqrt(np.sum(np.abs(wavelet) ** 2))
        for axis in range(values.shape[1]):
            coefficient = fftconvolve(centered[:, axis], np.conj(wavelet[::-1]), mode='same')
            power[i, :, axis] = np.abs(coefficient) ** 2
        edge = np.sqrt(2) * scale / fs
        valid[i] = (times - times[0] >= edge) & (times[-1] - times >= edge)
    return dict(times_s=times, frequencies_hz=frequencies, power=power, outside_cone_of_influence=valid)


def spectral_features(times, values, fs, axes, squared_unit):
    rows = []
    minimum = SWAY_SETTINGS['spectral_minimum_s']
    eligible = times[-1] - times[0] >= minimum
    frequencies, density = periodogram(values, fs=fs, axis=0, window='hann', detrend='constant')
    band = (frequencies >= 0.1) & (frequencies <= min(3.5, fs / 2))
    frequency = frequencies[band]
    spectra = list(zip(axes, density[band].T)) + [('planar', density[band].sum(axis=1))]
    for axis, spectrum in spectra:
        total = float(spectrum.sum())
        positive = eligible and total > 1e-18 and len(frequency) > 1
        mean = float(spectrum @ frequency / total) if positive else None
        second = float(spectrum @ frequency ** 2 / total) if positive else None
        cdf = np.cumsum(spectrum) / total if positive else []
        metrics = {30: mean, 31: frequency[np.searchsorted(cdf, .5)] if positive else None, 32: frequency[min(np.searchsorted(cdf, .95), len(frequency) - 1)] if positive else None, 33: np.sqrt(second) if positive else None, 34: np.sqrt(np.clip(1 - mean ** 2 / second, 0, 1)) if positive else None, 35: frequency[np.argmax(spectrum)] if positive else None, 36: np.sqrt(max(0, second - mean ** 2)) if positive else None, 37: total * (frequencies[1] - frequencies[0]) if eligible else None}
        probability = spectrum / total if positive else np.array([])
        metrics[38] = -np.sum(probability[probability > 0] * np.log(probability[probability > 0])) / np.log(len(spectrum)) if positive else None
        for number, value in metrics.items():
            unit = squared_unit if number == 37 else 'normalized nat' if number == 38 else 'ratio' if number == 34 else 'Hz'
            reason = '' if value is not None else f'Requires >= {minimum} continuous seconds and nonzero band power (zero power is retained for #37).'
            method = 'Hann periodogram, 0.1-3.5 Hz; m_k=sum(f^k*PSD*df); mean=m1/m0; centroid=sqrt(m2/m0); dispersion=sqrt(1-m1^2/(m0*m2)); bandwidth=power-weighted frequency SD; entropy=-sum(p*ln(p))/ln(bins)'
            rows.append(sway_row(number, f'spectral_{number}_{axis}', value, unit, method, reason, axis=axis))
    return rows


def nonlinear_features(times, values, axes):
    rows = []
    minimum_s = SWAY_SETTINGS['nonlinear_window_s']
    minimum_n = round(minimum_s * SWAY_SETTINGS['analysis_fs_hz']) + 1
    coarse_minimum = SWAY_SETTINGS['mse_min_samples']
    duration = times[-1] - times[0]
    eligible = duration >= minimum_s - 1e-8 and len(times) >= minimum_n
    if eligible:
        times, values = times[:minimum_n], values[:minimum_n]
    short_reason = f'Requires {minimum_s} continuous seconds and {minimum_n} samples at 10 Hz; observed {duration:.6g} s, {len(times)} samples.'
    for axis, signal in zip(axes, values.T):
        varying = eligible and np.std(signal, ddof=1) > 1e-12
        metrics = {39: wavelet_entropy(signal) if varying else None, 42: approximate_entropy(signal) if varying else None, 43: sample_entropy(signal) if varying else None, 46: entropy_rate(signal) if varying else None, 47: lempel_ziv(signal) if varying else None, 48: dfa(signal) if varying else None, 49: lyapunov(signal) if varying else None}
        method = f'First fixed {minimum_s} continuous seconds, {minimum_n} samples at 10 Hz; ApEn/SampEn m=2 r=0.2 sample SD; Haar energy entropy; median binary order-2 conditional entropy; normalized LZ76; DFA1 scales 4..N/4; Rosenstein m=3 delay=0.1 s Theiler=1 s fit=0.1..1 s'
        for number, value in metrics.items():
            unit = '1/s' if number == 49 else 'ratio' if number in (47, 48) else 'nat/sample' if number == 46 else 'nat'
            reason = short_reason if not eligible else 'Constant signal; sample SD <= 1e-12.' if not varying else {39: 'No nonzero Haar energy.', 42: 'Entropy tolerance <= 1e-12.', 43: 'No matching template pairs at m=2 or m+1=3; SampEn is undefined.', 46: 'Insufficient binary words.', 47: 'Insufficient binary symbols.', 48: 'Fewer than four usable positive-fluctuation DFA scales.', 49: 'Insufficient nonzero temporally separated neighbor pairs or finite divergence fit points.'}[number]
            rows.append(sway_row(number, f'nonlinear_{number}_{axis}', value, unit, method, '' if value is not None else reason, axis=axis))
        tolerance = SWAY_SETTINGS['tolerance_sd'] * np.std(signal, ddof=1)
        entropies = []
        for scale in SWAY_SETTINGS['mse_scales']:
            coarse = signal[:len(signal) // scale * scale].reshape(-1, scale).mean(axis=1)
            sd = np.std(coarse, ddof=1) if len(coarse) > 1 else 0
            valid = varying and len(coarse) >= coarse_minimum and sd > 1e-12
            entropy = sample_entropy(coarse, tolerance_sd=tolerance / sd) if valid else None
            entropies.append(entropy)
            reason = short_reason if not eligible else 'Constant original signal; sample SD <= 1e-12.' if not varying else f'Scale {scale} requires >= {coarse_minimum} coarse samples; observed {len(coarse)}.' if len(coarse) < coarse_minimum else f'Constant coarse signal at scale {scale}; sample SD <= 1e-12.' if sd <= 1e-12 else f'No matching template pairs at scale {scale}; SampEn is undefined.'
            method = f'Nonoverlapping coarse means, m=2, fixed tolerance=0.2 original signal SD; >={coarse_minimum} coarse samples at each scale'
            rows.append(sway_row(44, f'multiscale_entropy_scale_{scale}_{axis}', entropy, 'nat', method, '' if entropy is not None else reason, axis=axis))
        complete = all(value is not None for value in entropies)
        missing = [scale for scale, value in zip(SWAY_SETTINGS['mse_scales'], entropies) if value is None]
        rows.append(sway_row(45, f'multiscale_complexity_index_{axis}', sum(entropies) if complete else None, 'nat', 'Sum of SampEn over ALL configured scales 1..5; no partial-scale sum', '' if complete else f'Required MSE scales unavailable: {missing}; no partial-scale sum.', axis=axis))
    for row in rows:
        row.update(n=len(times), start_s=float(times[0]), end_s=float(times[-1]))
        row['method'] = f'Fixed first {minimum_s} s of each continuous window; ' + row['method']
    return rows


def diffusion_features(times, values, axes, squared_unit):
    rows = []
    fs = 1 / np.median(np.diff(times))
    eligible = times[-1] - times[0] >= 20
    maximum = min(round(10 * fs), len(times) // 4)
    lags = np.unique(np.geomspace(1, max(1, maximum), 36).astype(int))
    signals = list(zip(axes, values.T)) + [('planar', values)]
    for axis, signal in signals:
        msd = np.asarray([np.mean((signal[lag:] - signal[:-lag]) ** 2) if signal.ndim == 1 else np.mean(np.sum((signal[lag:] - signal[:-lag]) ** 2, axis=1)) for lag in lags])
        keep = msd > 1e-18
        elapsed, msd = lags[keep] / fs, msd[keep]
        short, long, crossover = None, None, None
        if eligible and len(msd) >= 8:
            x, y = np.log(elapsed), np.log(msd)
            fits = []
            for split in range(3, len(x) - 3):
                early, late = np.polyfit(x[:split], y[:split], 1), np.polyfit(x[split:], y[split:], 1)
                residual = np.sum((y[:split] - np.polyval(early, x[:split])) ** 2) + np.sum((y[split:] - np.polyval(late, x[split:])) ** 2)
                fits.append((residual, split, early, late))
            _, split, early, late = min(fits, key=lambda item: item[0])
            if abs(early[0] - late[0]) > 1e-6:
                intersection = np.exp((late[1] - early[1]) / (early[0] - late[0]))
                if elapsed[split - 1] <= intersection <= elapsed[split]:
                    crossover = float(intersection)
                    short = float(np.polyfit(elapsed[:split], msd[:split], 1)[0])
                    long = float(late[0])
        for number, value, unit in [(50, short, squared_unit + '/s'), (51, long, 'ratio'), (52, crossover, 's')]:
            method = 'MSD at log-spaced lags 0.1..min(10,T/4) s; least-squares two-segment log-log fit with >=3 points each; require fitted intersection inside breakpoint bracket; short slope is d(MSD)/dt, long is d(log MSD)/d(log lag). Exploratory local adaptation.'
            rows.append(sway_row(number, f'diffusion_{number}_{axis}', value, unit, method, '' if value is not None else 'Requires >=20 s, positive MSD and two diffusion regimes with a resolved crossover.', axis=axis))
    return rows


def cross_features(first, second, fs=10, labels='axis_pair'):
    rows = []
    valid = len(first) == len(second) and len(first) >= 20 and np.isfinite(first).all() and np.isfinite(second).all()
    varying = valid and min(np.std(first, ddof=1), np.std(second, ddof=1)) > 1e-12
    x = (first - np.mean(first)) / np.std(first, ddof=1) if varying else np.array([])
    y = (second - np.mean(second)) / np.std(second, ddof=1) if varying else np.array([])
    correlation = float(np.corrcoef(first, second)[0, 1]) if varying else None
    rows.append(sway_row(53, f'pearson_{labels}', correlation, 'r', 'Pearson correlation on synchronous finite samples; constant signals unavailable'))
    coefficients, lags = [], []
    if varying:
        maximum = min(round(2 * fs), len(first) // 4)
        for lag in range(-maximum, maximum + 1):
            a, b = (x[lag:], y[:len(y) - lag]) if lag >= 0 else (x[:len(x) + lag], y[-lag:])
            norm = np.linalg.norm(a) * np.linalg.norm(b)
            if norm > 1e-12:
                coefficients.append(float(a @ b / norm))
                lags.append(lag / fs)
    best = int(np.argmax(np.abs(coefficients))) if coefficients else None
    for label, value, unit in [('peak', coefficients[best] if best is not None else None, 'r'), ('lag', lags[best] if best is not None else None, 's')]:
        rows.append(sway_row(54, f'cross_correlation_{label}_{labels}', value, unit, 'Globally demeaned, overlap-energy normalized cross-correlation, max |r| within +/-2 s; positive lag means first signal follows second'))
    cross_entropy = None
    if varying and len(first) >= 200:
        phi = []
        for size in (2, 3):
            a = np.lib.stride_tricks.sliding_window_view(x, size)
            b = np.lib.stride_tricks.sliding_window_view(y, size)
            forward = cKDTree(b).query_ball_point(a, 0.2, p=np.inf, return_length=True) / len(b)
            backward = cKDTree(a).query_ball_point(b, 0.2, p=np.inf, return_length=True) / len(a)
            phi.append(float((np.log(forward).mean() + np.log(backward).mean()) / 2) if min(forward.min(), backward.min()) > 0 else None)
        if all(value is not None for value in phi):
            cross_entropy = phi[0] - phi[1]
    rows.append(sway_row(55, f'cross_approximate_entropy_{labels}', cross_entropy, 'nat', 'Symmetric cross-ApEn, independently z-scored axes, m=2 r=0.2, >=200 samples; all template cross-match fractions must be positive. Local variant, not a synchronization index.', '' if cross_entropy is not None else 'Short/constant signals or a template without cross matches.'))
    return rows


def trajectory_features(times, values, axes, domain):
    times, values = np.asarray(times, float), np.asarray(values, float)
    if values.shape != (len(times), 2) or len(times) < 20 or not np.isfinite(values).all() or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError('Sway features need finite, continuous, increasing-time N x 2 samples')
    fs = 1 / np.median(np.diff(times))
    if not np.allclose(np.diff(times), 1 / fs, rtol=0.01, atol=1e-8):
        raise ValueError('Resample each continuous sway window uniformly before calculating features')
    if not np.isclose(fs, SWAY_SETTINGS['analysis_fs_hz']):
        raise ValueError('Extended sway descriptors use the declared fixed 10 Hz analysis grid')
    unit, squared, speed_unit, jerk_unit, normalized_jerk_unit = UNITS[domain]
    centered = values - values.mean(axis=0)
    duration = times[-1] - times[0]
    radius = np.linalg.norm(centered, axis=1)
    increments = np.linalg.norm(np.diff(values, axis=0), axis=1)
    path = float(increments.sum())
    rows = []
    rms_id = {'displacement': 2, 'position_m': 2, 'acceleration': 3, 'angle': 4}[domain]
    range_id = {'displacement': 7, 'position_m': 7, 'acceleration': 8, 'angle': 9}[domain]
    for axis, raw, signal in zip(axes, values.T, centered.T):
        sd = np.std(signal, ddof=1)
        metrics = [(rms_id, 'rms', np.sqrt(np.mean(signal ** 2)), unit), (6, 'sample_sd', sd, unit), (range_id, 'range', np.ptp(signal), unit), (11, 'mean_absolute_deviation', np.abs(signal).mean(), unit), (12, 'skewness', skew(signal, bias=False) if sd > 1e-12 else None, 'ratio'), (13, 'excess_kurtosis', kurtosis(signal, fisher=True, bias=False) if sd > 1e-12 else None, 'ratio')]
        if domain == 'acceleration':
            metrics.append((10, 'mean_absolute_acceleration', np.abs(signal).mean(), unit))
        if domain == 'angle':
            velocity = np.gradient(raw, times, edge_order=2)
            metrics.extend([(5, 'rms_angular_velocity', np.sqrt(np.mean(velocity ** 2)), speed_unit), (25, 'mean_absolute_angular_velocity', np.abs(np.diff(raw)).sum() / duration, speed_unit), (26, 'mean_angular_orientation', raw.mean(), unit)])
        nonzero = signal[signal != 0]
        crossings = np.count_nonzero(np.diff(np.signbit(nonzero)))
        metrics.append((59, 'zero_crossing_rate', crossings / duration, '1/s'))
        width = round(SWAY_SETTINGS['moving_window_s'] * fs)
        windows = np.lib.stride_tricks.sliding_window_view(signal, width) if len(signal) >= width else None
        metrics.extend([(60, 'moving_window_average_range', np.ptp(windows, axis=1).mean() if windows is not None else None, unit), (61, 'moving_window_average_variance', np.var(windows, axis=1, ddof=1).mean() if windows is not None else None, squared)])
        for number, label, value, output_unit in metrics:
            method = 'Per-axis; RMS/SD/MAD about window mean; SD ddof=1; corrected skewness and Fisher excess kurtosis; angular velocity from unwrapped angles; zero crossings about mean with zeros skipped; moving windows=2 s, stride=1 sample'
            if number == 10:
                method = 'Mean absolute window-centered acceleration; numerically identical to feature 11 MAD in the acceleration domain; not an independent predictor'
            rows.append(sway_row(number, f'{label}_{axis}', value, output_unit, method, axis=axis))
    planar_rms = np.sqrt(np.mean(radius ** 2))
    rows.extend([sway_row(1, 'mean_radius_planar', radius.mean(), unit, 'Mean Euclidean distance from trajectory mean'), sway_row(rms_id, 'rms_planar', planar_rms, unit, 'sqrt(mean(sum(centered_coordinates^2)))'), sway_row(14, 'path_length_planar', path, unit, 'Sum of Euclidean distances between successive samples')])
    speed = sway_row(15, 'time_normalized_path_planar', path / duration, speed_unit, 'Path/(last_time-first_time); equals mean trajectory speed, also #24 for displacement')
    if domain in ('displacement', 'position_m'):
        speed['sway_feature_id'] = '15;24'
    rows.append(speed)
    rows.append(sway_row(16, 'mean_successive_sway_length_planar', increments.mean(), unit, 'Path/(N-1). Local mean-increment convention; source-specific average-sway-length equivalence is unverified.'))
    covariance = np.cov(centered, rowvar=False, ddof=1)
    eigenvalues = np.maximum(np.linalg.eigvalsh(covariance), 0)
    ellipse = np.pi * (-2 * np.log(.05)) * np.sqrt(np.prod(eigenvalues))
    cross = centered[:-1, 0] * centered[1:, 1] - centered[:-1, 1] * centered[1:, 0]
    hull = float(ConvexHull(centered).volume) if np.linalg.matrix_rank(centered) == 2 else 0.
    shapes = [(17, 'ellipse_95_area', ellipse, squared, 'pi*chi2(2,.95)*sqrt(det(sample_covariance)); data ellipse, not CI for the mean'), (18, 'circular_95_area', np.pi * (radius.mean() + 1.645 * np.std(radius, ddof=1)) ** 2, squared, 'pi*(mean_radius+1.645*sample_SD(radius))^2; declared radial 95% convention'), (19, 'swept_area_per_second', .5 * np.abs(cross).sum() / duration, squared + '/s', 'Sum of absolute triangle areas about trajectory mean / elapsed time'), (20, 'range_product_area', np.prod(np.ptp(values, axis=0)), squared, 'Range(axis1)*range(axis2); image u/v or pitch/roll unless anatomical AP/ML established'), (21, 'convex_hull_area', hull, squared, 'Area of convex hull; rank-deficient trajectory has zero area')]
    rows.extend(sway_row(number, label, value, output_unit, method) for number, label, value, output_unit, method in shapes)
    if domain != 'angle':
        jerk = values.copy()
        for _ in range(1 if domain == 'acceleration' else 3):
            jerk = np.gradient(jerk, times, axis=0, edge_order=2)
        cost = .5 * trapezoid(np.sum(jerk ** 2, axis=1), times)
        rows.extend([sway_row(27, 'jerk_cost', cost, jerk_unit, '0.5*integral(sum(jerk^2))dt; jerk=d(acceleration)/dt or d^3(position)/dt^3'), sway_row(28, 'duration_normalized_jerk_cost', cost / duration, normalized_jerk_unit, 'Jerk cost / duration; dimensional duration normalization, no amplitude normalization')])
    rows.append(sway_row(29, 'geometric_mean_sway_frequency', path / (2 * np.pi * radius.mean() * duration) if radius.mean() > 1e-12 else None, 'Hz', 'Path/(2*pi*mean_radius*duration); not the geometric mean of FFT bins'))
    rows.extend(spectral_features(times, values, fs, axes, squared))
    rows.extend(nonlinear_features(times, values, axes))
    rows.extend(cross_features(values[:, 0], values[:, 1], fs, '_'.join(axes)))
    if domain in ('displacement', 'position_m'):
        rows.extend(diffusion_features(times, values, axes, squared))
    spectrum = wavelet_spectrogram(times, values, fs) if duration >= 10 else None
    for index, axis in enumerate(axes):
        valid = spectrum['outside_cone_of_influence'] if spectrum is not None else None
        power = float(spectrum['power'][:, :, index][valid].mean()) if valid is not None and np.any(valid) else None
        rows.append(sway_row(40, f'mean_wavelet_power_{axis}', power, squared, 'L2-normalized complex Morlet CWT, omega0=6, 32 log-spaced frequencies 0.1..3.5 Hz; mean power outside cone of influence; complete time-frequency array saved separately', '' if power is not None else 'Requires >=10 s and samples outside the wavelet cone of influence.', axis=axis))
    rows.append(sway_row(63, 'observed_continuous_standing_duration', duration, 's', 'Elapsed duration of this continuous usable standing segment; not a verified maximal or single-leg test outcome'))
    for row in rows:
        row['signal_domain'] = domain
    return rows, spectrum


def aggregate_sway(rows):
    """Summarize windows from ONE recording, camera, domain and condition."""
    groups = {}
    for row in rows:
        if row['value'] is not None and row['sway_feature_id'] not in ('63',) and not row.get('aggregate'):
            groups.setdefault((row['measure'], row['unit'], row.get('signal_domain', ''), row.get('signal_source', '')), []).append(row)
    result = []
    for (measure, unit, domain, source), group in groups.items():
        values = np.asarray([row['value'] for row in group])
        if len(values) < 2:
            continue
        summaries = [(65, 'mean', np.mean(values)), (66, 'minimum', np.min(values)), (67, 'maximum', np.max(values)), (68, 'median', np.median(values))]
        summaries.extend((69, f'p{percentile}', np.percentile(values, percentile)) for percentile in (5, 25, 75, 95))
        for number, label, value in summaries:
            result.append(sway_row(number, f'window_{label}_{measure}', value, unit, 'Unweighted summary of same-feature continuous windows within one recording/camera/domain; windows are not independent experimental repetitions', aggregate=True, signal_domain=domain, signal_source=source, n=len(values)))
    return result
