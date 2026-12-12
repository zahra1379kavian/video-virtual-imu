"""A9: the real-IMU steps of VSMP-IMU (paper section 3.8, A.4, A.5), fitted per fold on TRAINING participants only.

    1. convention alignment   one axis order / sign pattern / gravity convention per sensor, chosen from the
                              paper's prior (6 x 8 x 2 = 96) by best match to D_stat
    2. simulation-in-the-loop bounded cross-entropy method for the residual simulator parameters of every
                              generated sample and sensor (mounting roll/pitch/yaw, biases, noise scales)
    3. rank grounding         per sensor, task and channel: quantile mapping from the synthetic distribution
                              of the fold to the real distribution in D_rank

All numbers that the paper states are used as stated (Table 19, Eq. 26 weights, CEM settings, bands, lags).
What the paper leaves open is marked OUR CHOICE. The module only works on arrays and is independent of
the simulator: a candidate is applied to the already simulated signals (rotate the sensor axes, add bias
and noise), which is exact for a sensor rotated about its own attachment point.
"""
from itertools import permutations, product

import numpy as np
from scipy.spatial.transform import Rotation

RATE = 128.0
WINDOW = 256                                                  # 2 s covariance / statistics window
BANDS = [(0, .5), (.5, 1), (1, 2), (2, 4), (4, 8), (8, RATE / 2)]
LAGS = [1, 2, 5, 10, 20, 50]
WEIGHTS = dict(cov=1.0, psd=0.5, r=0.5)                       # lambda_Sigma, lambda_psd, lambda_r (Eq. 26)
CEM = dict(iterations=30, candidates=64, elite_fraction=.20)
BOUNDS = dict(angle_deg=np.array([10., 10, 15]), acc_bias=.5, gyro_bias=.05, noise=(.5, 2.0))      # Table 19
INITIAL_STD = dict(angle_deg=5., acc_bias=.25, gyro_bias=.02, noise=.10)
GRAVITY = 9.81
QUANTILES = np.linspace(0, 1, 1001)


# ----------------------------------------------------------------------------- statistics of Eq. 26

def to_windows(signal):
    """(..., N, 6) -> (..., W, 256, 6): non-overlapping 2 s windows; a signal shorter than 2 s is one window."""
    n = signal.shape[-2]
    if n < WINDOW:
        return signal[..., None, :, :]
    count = n // WINDOW
    return signal[..., :count * WINDOW, :].reshape(*signal.shape[:-2], count, WINDOW, 6)


def statistics(windows, scale):
    """Sigma, PSD and r of Eq. 26 for windows (..., W, L, 6), averaged over the W windows.

    OUR CHOICE (the paper defines the three terms in words only): channels are divided by `scale` (the
    per-channel standard deviation of D_stat) so that accelerometer and gyroscope terms are comparable;
    Sigma = 6 x 6 covariance within a window; PSD = share of each channel's power in the six bands
    (window mean removed); r = mean and SD of the accelerometer and gyroscope vector norms plus the
    autocorrelation of every channel at the six lags.
    """
    x = windows / scale
    centred = x - x.mean(-2, keepdims=True)
    length = x.shape[-2]
    cov = np.einsum('...ti,...tj->...ij', centred, centred) / length
    spectrum = np.abs(np.fft.rfft(centred, axis=-2)) ** 2
    frequency = np.fft.rfftfreq(length, 1 / RATE)
    total = spectrum.sum(-2) + 1e-12
    psd = np.stack([spectrum[..., (frequency > low if low > 0 else frequency >= 0) & (frequency <= high), :].sum(-2) / total for low, high in BANDS], axis=-2)
    energy = (centred ** 2).sum(-2) + 1e-12
    auto = np.stack([(centred[..., lag:, :] * centred[..., :-lag, :]).sum(-2) / energy if lag < length else np.zeros_like(energy) for lag in LAGS], axis=-2)
    norms = np.stack([np.linalg.norm(windows[..., :3], axis=-1) / scale[:3].mean(), np.linalg.norm(windows[..., 3:], axis=-1) / scale[3:].mean()], axis=-1)
    r = np.concatenate([norms.mean(-2), norms.std(-2), auto.reshape(*auto.shape[:-2], -1)], axis=-1)
    return dict(cov=cov.mean(-3), psd=psd.mean(-3), r=r.mean(-2))


def loss(candidate, target):
    """L_sim of Eq. 26 for a batch of candidate statistics against one target."""
    cov = np.sqrt(((candidate['cov'] - target['cov']) ** 2).sum((-1, -2)))
    psd = np.sqrt(((candidate['psd'] - target['psd']) ** 2).sum((-1, -2)))
    r = np.sqrt(((candidate['r'] - target['r']) ** 2).sum(-1))
    return WEIGHTS['cov'] * cov + WEIGHTS['psd'] * psd + WEIGHTS['r'] * r


# ----------------------------------------------------------------------------- 1. convention alignment

def conventions():
    """The paper's prior: 6 axis orders x 8 sign patterns x 2 gravity conventions (Table 20)."""
    out = []
    for order in permutations(range(3)):
        for signs in product([1., -1.], repeat=3):
            matrix = np.zeros((3, 3))
            for row, (axis, sign) in enumerate(zip(order, signs)):
                matrix[row, axis] = sign
            for gravity in ['included', 'removed']:
                out.append(dict(order=order, signs=signs, gravity=gravity, matrix=matrix))
    return out


KNOWN_CONVENTION = dict(order=(0, 1, 2), signs=(1., 1., 1.), gravity='included')


def apply_convention(signal, gravity_in_sensor, convention):
    """Signal (..., N, 6) in the simulator's sensor frame -> target convention. `gravity_in_sensor` (..., N, 3) is the
    simulated gravity reaction (+9.81 on the up axis at rest); it is subtracted for the 'removed' convention."""
    acc = signal[..., :3] - (gravity_in_sensor if convention['gravity'] == 'removed' else 0)
    return np.concatenate([acc @ convention['matrix'].T, signal[..., 3:] @ convention['matrix'].T], axis=-1)


def choose_convention(synthetic, gravity, targets):
    """Pick the convention with the lowest summed score over tasks.

    synthetic / gravity: task -> arrays (N, 6) / (N, 3) of pooled synthetic samples of the training participants.
    targets: task -> dict(stats, scale, mean) from D_stat.
    OUR CHOICE (the paper only says the 96 combinations are "considered"): score = L_sim plus the distance
    between the per-channel means, both on D_stat-scaled channels. The mean term is what identifies the
    direction of gravity; L_sim alone cannot tell a flipped axis from the original one. Every task counts
    equally: a task's 96 scores are divided by their median before they are summed (otherwise quiet standing,
    whose channels have a tiny standard deviation, decides alone).
    """
    options = conventions()
    scores = np.zeros(len(options))
    for task, signal in synthetic.items():
        target = targets[task]
        task_scores = np.zeros(len(options))
        for index, option in enumerate(options):
            aligned = apply_convention(signal, gravity[task], option)
            stats = statistics(to_windows(aligned), target['scale'])
            task_scores[index] = loss(stats, target['stats']) + np.linalg.norm((aligned.mean(0) - target['mean']) / target['scale'])
        scores += task_scores / max(float(np.median(task_scores)), 1e-12)
    best = int(np.argmin(scores))
    known = next(i for i, o in enumerate(options) if all(o[k] == KNOWN_CONVENTION[k] for k in KNOWN_CONVENTION))
    ranking = np.argsort(scores)
    return options[best], dict(score=float(scores[best]), known_convention_score=float(scores[known]),
                               equals_known_convention=bool(best == known), rank_of_known_convention=int(np.where(ranking == known)[0][0]) + 1)


# ----------------------------------------------------------------------------- 2. simulation-in-the-loop (bounded CEM)

def apply_eta(signal, eta, noise, nominal_noise):
    """Residual simulator parameters applied to simulated signals.

    signal (N, 6); eta (C, 11) = roll, pitch, yaw [deg], accelerometer bias (3), gyroscope bias (3), noise scales (2);
    noise (N, 6) fixed standard-normal draws (common random numbers, so the loss is a deterministic function of eta);
    nominal_noise (2,) accelerometer and gyroscope noise SD. Returns (C, N, 6).
    """
    eta = np.atleast_2d(eta)
    rotation = Rotation.from_euler('xyz', eta[:, :3], degrees=True).as_matrix()          # mounting offset: sensor axes turned
    acc = np.einsum('cij,nj->cni', rotation.transpose(0, 2, 1), signal[:, :3]) + eta[:, None, 3:6]
    gyro = np.einsum('cij,nj->cni', rotation.transpose(0, 2, 1), signal[:, 3:]) + eta[:, None, 6:9]
    acc = acc + eta[:, None, 9:10] * nominal_noise[0] * noise[None, :, :3]
    gyro = gyro + eta[:, None, 10:11] * nominal_noise[1] * noise[None, :, 3:]
    return np.concatenate([acc, gyro], axis=-1)


def rotate_gravity(gravity_in_sensor, eta):
    rotation = Rotation.from_euler('xyz', np.atleast_2d(eta)[:, :3], degrees=True).as_matrix()
    return np.einsum('cij,nj->cni', rotation.transpose(0, 2, 1), gravity_in_sensor)


def direct_loss(signal, gravity_in_sensor, convention, target, nominal_noise, noise, candidates):
    """L_sim of candidates computed the plain way: build every candidate signal, then its statistics."""
    simulated = apply_eta(signal, candidates, noise, nominal_noise)
    aligned = apply_convention(simulated, rotate_gravity(gravity_in_sensor, candidates), convention)
    return loss(statistics(to_windows(aligned), target['scale']), target['stats'])


class FastLoss:
    """The same L_sim as `direct_loss`, about 50 times faster.

    A candidate signal is a linear mix of twelve fixed series (accelerometer, accelerometer noise draw,
    gyroscope, gyroscope noise draw) plus constants. Covariance, band power and autocorrelation are
    quadratic in that mix, so they follow exactly from second moments of the twelve series, which are
    computed once per sample. Only the vector norms are evaluated on the time series.
    `tests/test_grounding.py` checks that both ways give the same loss.
    """

    def __init__(self, signal, gravity_in_sensor, convention, target, nominal_noise, noise):
        acc = signal[:, :3] - (gravity_in_sensor if convention['gravity'] == 'removed' else 0)
        series = to_windows12(np.concatenate([acc, noise[:, :3], signal[:, 3:], noise[:, 3:]], axis=1))       # (W, L, 12)
        centred = series - series.mean(1, keepdims=True)
        length = series.shape[1]
        self.series, self.matrix, self.target, self.sigma = series, convention['matrix'], target, nominal_noise
        self.cov = (centred.transpose(0, 2, 1) @ centred / length).mean(0)                                 # (12, 12)
        spectrum = np.fft.rfft(centred, axis=1)                                                             # (W, F, 12)
        frequency = np.fft.rfftfreq(length, 1 / RATE)
        masks = [(frequency > low if low > 0 else frequency >= 0) & (frequency <= high) for low, high in BANDS]
        bands = [np.einsum('wfi,wfj->wij', spectrum[:, m].conj(), spectrum[:, m]).real for m in masks]
        self.bands = np.stack(bands + [np.einsum('wfi,wfj->wij', spectrum.conj(), spectrum).real])         # (7, W, 12, 12)
        self.energy = centred.transpose(0, 2, 1) @ centred                                                 # (W, 12, 12)
        self.lags = np.stack([centred[:, lag:].transpose(0, 2, 1) @ centred[:, :-lag] if lag < length else np.zeros_like(self.energy) for lag in LAGS])

    def __call__(self, candidates):
        eta = np.atleast_2d(candidates)
        count = len(eta)
        rotation = Rotation.from_euler('xyz', eta[:, :3], degrees=True).as_matrix()
        turned = self.matrix @ rotation.transpose(0, 2, 1)                                                 # convention after mounting offset
        mix = np.zeros((count, 6, 12))
        mix[:, :3, :3] = mix[:, 3:, 6:9] = turned
        mix[:, :3, 3:6] = eta[:, 9, None, None] * self.sigma[0] * self.matrix
        mix[:, 3:, 9:12] = eta[:, 10, None, None] * self.sigma[1] * self.matrix
        scale = self.target['scale']
        mix = mix / scale[None, :, None]
        wide = lambda moments: mix[(slice(None),) + (None,) * (moments.ndim - 3)]
        quadratic = lambda moments: np.einsum('...ki,...ki->...k', wide(moments) @ moments, wide(moments))
        cov = mix @ self.cov @ mix.transpose(0, 2, 1)
        power = quadratic(self.bands[None])                                                                 # (C, 7, W, 6)
        psd = (power[:, :6] / (power[:, 6:] + 1e-12)).mean(2)                                               # (C, bands, 6)
        energy = quadratic(self.energy[None]) + 1e-12                                                       # (C, W, 6)
        auto = (quadratic(self.lags[None]) / energy[:, None]).mean(2)                                       # (C, lags, 6)
        acc = self.series[None, :, :, :3] @ rotation[:, None] + eta[:, None, None, 3:6] + (eta[:, 9] * self.sigma[0])[:, None, None, None] * self.series[None, :, :, 3:6]
        gyro = self.series[None, :, :, 6:9] @ rotation[:, None] + eta[:, None, None, 6:9] + (eta[:, 10] * self.sigma[1])[:, None, None, None] * self.series[None, :, :, 9:12]
        norms = np.stack([np.linalg.norm(acc, axis=-1) / scale[:3].mean(), np.linalg.norm(gyro, axis=-1) / scale[3:].mean()], axis=-1)   # (C, W, L, 2)
        r = np.concatenate([norms.mean(2).mean(1), norms.std(2).mean(1), auto.reshape(count, -1)], axis=1)
        return loss(dict(cov=cov, psd=psd, r=r), self.target['stats'])


def to_windows12(series):
    """(N, 12) -> (W, L, 12) with the same window rule as `to_windows`."""
    n = len(series)
    if n < WINDOW:
        return series[None]
    count = n // WINDOW
    return series[:count * WINDOW].reshape(count, WINDOW, series.shape[1])


def fit_eta(signal, gravity_in_sensor, convention, target, nominal_noise, seed, fast=True):
    """Bounded cross-entropy method: 30 iterations x 64 candidates, best 20 % kept (13 of 64; OUR CHOICE for the rounding).

    Start: no residual (angles and biases 0, noise scales 1) with the paper's initial search SDs. Candidates are
    clipped to the bounds of Table 19. The returned eta is the best candidate seen (OUR CHOICE; ties: the earliest).
    """
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal(signal.shape)
    low = np.concatenate([-BOUNDS['angle_deg'], -np.full(3, BOUNDS['acc_bias']), -np.full(3, BOUNDS['gyro_bias']), np.full(2, BOUNDS['noise'][0])])
    high = np.concatenate([BOUNDS['angle_deg'], np.full(3, BOUNDS['acc_bias']), np.full(3, BOUNDS['gyro_bias']), np.full(2, BOUNDS['noise'][1])])
    mean = np.concatenate([np.zeros(9), np.ones(2)])
    std = np.concatenate([np.full(3, INITIAL_STD['angle_deg']), np.full(3, INITIAL_STD['acc_bias']), np.full(3, INITIAL_STD['gyro_bias']), np.full(2, INITIAL_STD['noise'])])
    elites = int(np.ceil(CEM['elite_fraction'] * CEM['candidates']))
    if fast:
        evaluate = FastLoss(signal, gravity_in_sensor, convention, target, nominal_noise, noise)
    else:
        evaluate = lambda candidates: direct_loss(signal, gravity_in_sensor, convention, target, nominal_noise, noise, np.atleast_2d(candidates))

    best_eta, best_loss = mean.copy(), float(evaluate(mean[None])[0])
    start_loss = best_loss
    for _ in range(CEM['iterations']):
        candidates = np.clip(mean + std * rng.standard_normal((CEM['candidates'], 11)), low, high)
        values = evaluate(candidates)
        order = np.argsort(values, kind='stable')[:elites]
        if values[order[0]] < best_loss:
            best_eta, best_loss = candidates[order[0]].copy(), float(values[order[0]])
        mean, std = candidates[order].mean(0), candidates[order].std(0) + 1e-6
    final = apply_convention(apply_eta(signal, best_eta, noise, nominal_noise), rotate_gravity(gravity_in_sensor, best_eta), convention)[0]
    return best_eta, final, dict(loss_start=start_loss, loss_end=best_loss)


# ----------------------------------------------------------------------------- 3. rank grounding

class RankMap:
    """x_r = G_r^{-1}(F_v(x_v)) per channel (Eq. 30-31): synthetic value -> its percentile in the synthetic
    distribution of the fold -> the real value at that percentile in D_rank. Linear interpolation between
    1,001 quantiles; values outside the synthetic range take the real extremes (OUR CHOICE for both)."""

    def __init__(self, synthetic, real):
        self.synthetic = np.quantile(synthetic, QUANTILES, axis=0)          # (1001, 6)
        self.real = np.quantile(real, QUANTILES, axis=0)

    def __call__(self, signal):
        out = np.empty_like(signal)
        for channel in range(signal.shape[-1]):
            grid = self.synthetic[:, channel]
            strict = np.maximum.accumulate(grid + np.arange(len(grid)) * 1e-12)       # strictly increasing for interpolation
            out[..., channel] = np.interp(signal[..., channel], strict, self.real[:, channel])
        return out


# ----------------------------------------------------------------------------- D_stat / D_rank and targets

def split_windows(windows, seed):
    """50 % / 50 % split of the real 2 s windows of one task and sensor into D_stat and D_rank (paper A.4)."""
    order = np.random.default_rng(seed).permutation(len(windows))
    half = (len(windows) + 1) // 2
    return windows[np.sort(order[:half])], windows[np.sort(order[half:])]


def stat_target(d_stat):
    """Target statistics of one task and sensor from D_stat windows (W, 256, 6)."""
    flat = d_stat.reshape(-1, 6)
    scale = flat.std(0) + 1e-9
    return dict(stats=statistics(d_stat, scale), scale=scale, mean=flat.mean(0), windows=len(d_stat))


def nominal_noise(quiet_windows_by_subject):
    """Nominal accelerometer / gyroscope noise SD: median over training participants of the SD in each participant's
    quietest 2 s standing window (PLAN.md A9). Input: subject -> windows (W, 256, 6) of quiet standing."""
    acc, gyro = [], []
    for windows in quiet_windows_by_subject.values():
        if not len(windows):
            continue
        sd = windows.std(1)                                              # (W, 6)
        quietest = int(np.argmin(sd[:, :3].mean(1) / GRAVITY + sd[:, 3:].mean(1)))
        acc.append(sd[quietest, :3].mean())
        gyro.append(sd[quietest, 3:].mean())
    return np.array([np.median(acc), np.median(gyro)])
