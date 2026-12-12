"""Forward–backward standing A/B/C ablation using the three visible segment angles."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import expm

from shared.background import view_data
from shared.evaluation import band, load_pair, longest
from shared.inputs import PARTS, RUN, catalog
from motion import standing_inputs
from simulate_track_imu import split_jobs


def smooth_angles(values, dt):
    n = len(values)
    rate = 2 * np.pi * .9
    generator = np.array([[0., 1., 0.], [0., 0., 1.], [-rate ** 3, -3 * rate ** 2, -3 * rate]])
    noise = np.diag([0., 0., 1.])
    block = np.block([[generator, noise], [np.zeros_like(generator), -generator.T]])
    discretized = expm(block * dt)
    transition = discretized[:3, :3]
    process = discretized[:3, 3:] @ transition.T
    states = np.zeros((n, 3, values.shape[1]))
    cov = np.zeros((n, 3, 3))
    x, p = np.zeros_like(states[0]), np.eye(3)
    for i, measurement in enumerate(values):
        x, p = transition @ x, transition @ p @ transition.T + process
        gain = p[:, 0] / (p[0, 0] + 1e-5)
        x += gain[:, None] * (measurement - x[0])
        p -= np.outer(gain, p[0])
        states[i], cov[i] = x, p
    for i in range(n - 2, -1, -1):
        forecast = transition @ cov[i] @ transition.T + process
        gain = np.linalg.solve(forecast, transition @ cov[i]).T
        states[i] += gain @ (states[i + 1] - transition @ states[i])
    return states


def prepare(job):
    row, cams, output = job
    real, baseline = load_pair(row)
    fs = real['fs']
    t = real['video_t']
    views = view_data(row, cams, output)
    with np.load(Path(row['clip']) / 'simulation/kinematics.npz') as z:
        k = {key: z[key] for key in ['joints', *[sid + '_position' for sid in PARTS]]}
    patch, trackers, _, _ = standing_inputs(row, views, t, k)
    if patch['7490'] is None or trackers['lk'] is None:
        return None
    sides = [('7450', '6306', '7469', 7, 4, 1), ('7464', '6307', '7452', 8, 5, 2)]
    side = next((s for s in sides if patch[s[0]] is not None and all(sid in real['sensors'] for sid in s[:2] + ('7490', '6360'))), None)
    if side is None:
        return None
    shin, thigh, foot, ankle, knee, hip = side
    body = k['joints']
    scale = row['height_m'] / row['mesh_height_m'] if np.isfinite(row['height_m']) and np.isfinite(row['mesh_height_m']) else 1.
    length = lambda a, b: np.median(np.linalg.norm(a - b, axis=1)) * scale
    shin_length = length(body[:, knee], body[:, ankle])
    thigh_length = length(body[:, hip], body[:, knee])
    shin_height = length(k[shin + '_position'], body[:, ankle])
    trunk = length(k['7490_position'], body[:, [1, 2]].mean(1))
    lumbar_height = max(.025, min(.25, length(k['6360_position'], body[:, 0])))
    if min(shin_length, thigh_length, shin_height, trunk) < .065:
        return None
    pelvis = trackers['lk'][:, 0]
    q_shin = patch[shin][:, 0] / shin_height
    q_thigh = (pelvis - shin_length * q_shin) / thigh_length
    q_mean = (patch['7490'][:, 0] - pelvis) / trunk
    camera = np.column_stack([q_shin, q_thigh, q_mean])
    valid = real['valid'] & baseline['valid']
    for sensor in [shin, thigh, '6360', '7490']:
        valid &= real['sensors'][sensor]['valid']
    sl = longest(valid)
    if sl.stop - sl.start < 10 * fs:
        return None
    signals = real['sensors']
    a = signals['6360']['values']['Accelerometer'][sl, 0]
    gyro = np.column_stack([signals[s]['values']['Gyroscope'][sl, 1] for s in ['6360', '7490', thigh, shin]])
    original = baseline['sensors']['6360']['values']['Accelerometer'][sl, 0]
    if not np.isfinite(np.column_stack([a, gyro, original])).all():
        return None
    a, original = band(np.column_stack([a, original]), fs, .1, 3.5).T
    gyro = band(gyro, fs, .1, 3.5)
    q, v, acc = smooth_angles(camera[sl], 1 / fs).transpose(1, 0, 2)
    pelvis_acc = acc[:, 0] * shin_length + acc[:, 1] * thigh_length
    base = pelvis_acc + lumbar_height * acc[:, 2] - 9.80665 * q[:, 2]
    factor = 1 - np.clip(lumbar_height / trunk, .2, .7)
    diffs = lambda x: np.column_stack([x[:, 2] - x[:, 1], x[:, 1] - x[:, 0]])
    x_acc = factor * (lumbar_height * diffs(acc) - 9.80665 * diffs(q))
    x_pitch = factor * diffs(v)
    return dict(subject=row['subject'], condition=row['condition'], cohort=row['cohort'], base=base, original=original, pitch=v[:, 2], actual=a, gyro=gyro, x_acc=x_acc, x_pitch=x_pitch, x_bend=diffs(v), v=v)


def regress(rows, multi):
    design, target = [], []
    for d in rows:
        q, a = d['x_acc'], d['actual'] - d['base']
        v, rate = d['x_pitch'], d['gyro'][:, 0] - d['pitch']
        blocks = [(q, a, .07), (v, rate, .04)]
        if multi:
            bend = d['gyro'][:, 0] - d['gyro'][:, 1]
            blocks.append((d['x_bend'], bend, .03))
        for x, y, scale in blocks:
            weight = 1 / (scale * np.sqrt(len(x)))
            design.append(weight * x)
            target.append(weight * y)
    x = np.vstack(design)
    y = np.concatenate(target)
    cov = x.T @ x
    regularization = .05 * np.trace(cov) / 2 + 1e-6
    return np.linalg.solve(cov + np.eye(2) * regularization, x.T @ y).clip(-2, 2)


def score(d, beta, method, acc=None):
    candidate = d['base'] + d['x_acc'] @ beta if acc is None else acc
    pitch = d['pitch'] + d['x_pitch'] @ beta
    bend = d['x_bend'] @ beta
    real_bend = d['gyro'][:, 0] - d['gyro'][:, 1]
    correlation = np.corrcoef(d['actual'], candidate)[0, 1] if min(d['actual'].std(), candidate.std()) > 1e-10 else np.nan
    return dict(subject=d['subject'], condition=d['condition'], cohort=d['cohort'], method=method, correlation=correlation, rmse=float(np.sqrt(np.mean((d['actual'] - candidate) ** 2))), pitch_rate_correlation=np.corrcoef(d['gyro'][:, 0], pitch)[0, 1], bend_share=1 - np.sum((real_bend - bend) ** 2) / max(np.sum(real_bend ** 2), 1e-10), beta_hip=beta[0], beta_knee=beta[1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=RUN)
    parser.add_argument('--workers', type=int, default=5)
    args = parser.parse_args()
    clips = catalog().query("task == 'sway'")
    jobs = split_jobs(clips, pd.read_csv(args.output / 'manifest.csv'), args.output)
    with ProcessPoolExecutor(args.workers) as pool:
        data = [d for d in pool.map(prepare, jobs) if d is not None]
    results = []
    for d in data:
        peers = [x for x in data if x['subject'] != d['subject'] and x['cohort'] == d['cohort']]
        if len({x['subject'] for x in peers}) < 2:
            continue
        for name, beta, acc in [('A', np.zeros(2), None), ('B', regress(peers, False), None), ('C', regress(peers, True), None), ('baseline', np.zeros(2), d['original'])]:
            results.append(score(d, beta, name, acc))
    table = pd.DataFrame(results)
    table.to_csv(args.output / 'sway_bending_clips.csv', index=False)
    table.groupby(['cohort', 'condition', 'method']).agg(n=('subject', 'size'), median_r=('correlation', 'median'), median_rmse=('rmse', 'median'), median_bend_share=('bend_share', 'median')).to_csv(args.output / 'sway_bending_summary.csv')
    fields = table.query("cohort == 'evaluation' and condition == 'eyes_closed'")
    pivot = fields.pivot(index='subject', columns='method', values=['correlation', 'rmse']).dropna()
    rng = np.random.default_rng(19)
    intervals = []
    for metric in ['correlation', 'rmse']:
        for control in ['B', 'baseline']:
            changes = (pivot[metric]['C'] - pivot[metric][control]).to_numpy()
            draws = rng.choice(changes, (2000, len(changes)), replace=True).mean(1)
            lower, upper = np.quantile(draws, [.025, .975])
            intervals.append(dict(relative_to=control, metric=metric, participants=len(changes), mean_change=changes.mean(), ci_lower=lower, ci_upper=upper))
    pd.DataFrame(intervals).to_csv(args.output / 'sway_bending_bootstrap.csv', index=False)
    print(f'Sway bending A/B/C assessed on {len(data)} standing clips', flush=True)


if __name__ == '__main__':
    main()
