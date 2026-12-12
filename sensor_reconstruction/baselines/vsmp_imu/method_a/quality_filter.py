"""A10: the quality filter of VSMP-IMU (paper section 3.8, A.6), fitted per fold on training participants only.

  plausibility   a_max = min(6 g, Q0.999(|a|) + 3 MAD(|a|)), w_max = min(35 rad/s, Q0.999(|w|) + 3 MAD(|w|)),
                 no joint moving more than 0.20 body heights between generated frames,
                 motion energy E >= max(1e-4, Q0.01(E)); thresholds per task from recorded training windows,
                 with the fold-wide fallback when a task has fewer than 100 windows
  class match    random forest on 15-level ECDF features of recorded 2 s windows (all 15 sensors), 5 task
                 classes; keep when the top class is the intended task with probability >= 0.60
  redundancy     only defined for augmented variants (Phase 6); not applied to the main comparison

Nothing is dropped from the main comparison (PLAN.md A10): the result is a pass/fail record per generated
piece and seed, and the report also gives the agreement on passing samples only.
OUR CHOICES (paper silent): the filter unit is a 2 s window; a piece passes when all its windows pass;
MAD is the unscaled median absolute deviation; quantiles are taken over samples.

Run:  $PY -m method_a.quality_filter --scope dev            (after run_grounding)
"""
import argparse

import numpy as np
import pandas as pd

from sensor_reconstruction.evaluation.route_comparison import folds, manifest, paths, real_bank

G = 9.81
WINDOW = 256
TASKS = ['walk', 'turn_360', 'sit_to_stand', 'tug', 'sway']
LEVELS = np.linspace(0, 1, 15)
CLASS_THRESHOLD = 0.60
SENSOR_IDS = list(paths.SENSOR_SITES)


def clip_windows(acc, gyro):
    """(15, N, 3) + (15, N, 3) -> (W, 256, 15, 6) non-overlapping 2 s windows."""
    signal = np.concatenate([acc, gyro], axis=-1).transpose(1, 0, 2)          # (N, 15, 6)
    count = len(signal) // WINDOW
    return signal[:count * WINDOW].reshape(count, WINDOW, 15, 6)


def ecdf_features(windows):
    """15 ECDF levels + mean per channel (the feature set the paper uses for its random forest)."""
    flat = windows.reshape(len(windows), WINDOW, -1)
    quantiles = np.quantile(flat, LEVELS, axis=1).transpose(1, 2, 0).reshape(len(windows), -1)
    return np.concatenate([quantiles, flat.mean(1)], axis=1)


def energy(windows):
    """E(X) = mean_t(|a_t - mean a|^2 + 0.1 |w_t - mean w|^2) per window and sensor -> (W, 15)."""
    centred = windows - windows.mean(1, keepdims=True)
    return ((centred[..., :3] ** 2).sum(-1) + .1 * (centred[..., 3:] ** 2).sum(-1)).mean(1)


def mad(values):
    return float(np.median(np.abs(values - np.median(values))))


def thresholds(windows):
    """Per sensor: a_max, w_max, E_min from recorded windows (W, 256, 15, 6)."""
    out = np.zeros((15, 3))
    e = energy(windows)
    for s in range(15):
        a = np.linalg.norm(windows[:, :, s, :3], axis=-1).ravel()
        w = np.linalg.norm(windows[:, :, s, 3:], axis=-1).ravel()
        out[s] = (min(6 * G, np.quantile(a, .999) + 3 * mad(a)), min(35., np.quantile(w, .999) + 3 * mad(w)), max(1e-4, np.quantile(e[:, s], .01)))
    return out


def fit_fold(scope, fold):
    from sklearn.ensemble import RandomForestClassifier
    train = folds.training_subjects(scope, fold)
    heldout = set(folds.heldout_subjects(scope, fold))
    clips = manifest.load('clips', scope)
    clips = clips[clips.subject.isin(train)]
    if set(clips.subject) & heldout:
        raise RuntimeError('A held-out participant reached the filter fit')
    by_task = {task: [] for task in TASKS}
    for row in clips.itertuples():
        data = real_bank.load(scope, row.clip_id)
        by_task[row.task].append(clip_windows(data['acc'], data['gyro']))
    by_task = {task: np.concatenate(parts) for task, parts in by_task.items() if parts}
    everything = np.concatenate(list(by_task.values()))
    limits = {task: thresholds(windows if len(windows) >= 100 else everything) for task, windows in by_task.items()}
    features = np.concatenate([ecdf_features(windows) for windows in by_task.values()])
    labels = np.concatenate([[task] * len(windows) for task, windows in by_task.items()])
    forest = RandomForestClassifier(n_estimators=300, random_state=20261110, n_jobs=8, class_weight='balanced').fit(features, labels)
    return dict(limits=limits, forest=forest, windows={task: len(w) for task, w in by_task.items()}, train=train)


def judge(fit, task, acc, gyro, max_jump, height):
    """One generated sample (one seed of one piece). Returns the pass record."""
    windows = clip_windows(acc, gyro)
    if not len(windows):
        return dict(windows=0, passed=False, plausibility=False, class_match=False)
    limit = fit['limits'][task]
    a = np.linalg.norm(windows[..., :3], axis=-1).max(1)            # (W, 15)
    w = np.linalg.norm(windows[..., 3:], axis=-1).max(1)
    e = energy(windows)
    ok_a, ok_w, ok_e = (a <= limit[:, 0]).all(1), (w <= limit[:, 1]).all(1), (e >= limit[:, 2]).all(1)
    ok_jump = bool(max_jump <= .20 * height)
    probability = fit['forest'].predict_proba(ecdf_features(windows))
    classes = list(fit['forest'].classes_)
    top = probability.argmax(1)
    ok_class = (probability.max(1) >= CLASS_THRESHOLD) & (np.array(classes)[top] == task)
    plausible = ok_a & ok_w & ok_e & ok_jump
    return dict(windows=len(windows), acceleration_ok=float(ok_a.mean()), angular_rate_ok=float(ok_w.mean()), energy_ok=float(ok_e.mean()),
                joint_jump_ok=ok_jump, plausibility_window_share=float(plausible.mean()), class_match_window_share=float(ok_class.mean()),
                task_probability=float(probability[:, classes.index(task)].mean()) if task in classes else 0.0,
                plausibility=bool(plausible.all()), class_match=bool(ok_class.all()), passed=bool((plausible & ok_class).all()))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--scope', choices=['dev', 'eval'], required=True)
    parser.add_argument('--route', choices=['A', 'A-known', 'A-text', 'A-text-known'], default='A')
    args = parser.parse_args()
    pieces = manifest.load('a_pieces', args.scope)
    fold_of = folds.fold_of(args.scope)
    rows = []
    for fold in folds.fold_ids(args.scope):
        fit = fit_fold(args.scope, fold)
        for row in pieces[pieces.subject.map(fold_of) == fold].itertuples():
            grounded = paths.ROUTES / args.route / args.scope / 'grounded' / f'fold_{fold}' / 'pieces' / f'{row.part_id}.npz'
            raw = paths.ROUTES / args.route.removesuffix('-known') / args.scope / 'imu/pieces' / f'{row.part_id}.npz'
            if not grounded.is_file():
                continue
            data, source = np.load(grounded), np.load(raw)
            for index, seed in enumerate(data['seeds']):
                record = judge(fit, row.task, data['acc'][index].astype(float), data['gyro'][index].astype(float),
                               float(source['max_joint_jump_m'][index]), float(source['skeleton_height_m']))
                rows.append(dict(part_id=row.part_id, clip_id=row.clip_id, subject=row.subject, task=row.task, condition=row.condition,
                                 fold=fold, seed=int(seed), **record))
    table = pd.DataFrame(rows)
    output = paths.RESULTS / 'method_a'
    table.to_csv(output / f'{args.scope}_{args.route}_filter.csv', index=False)
    summary = table.groupby('task')[['plausibility', 'class_match', 'passed']].mean().round(3)
    summary.loc['all'] = table[['plausibility', 'class_match', 'passed']].mean().round(3)
    summary.to_csv(output / f'{args.scope}_{args.route}_filter_summary.csv')
    print(summary.to_string())


if __name__ == '__main__':
    main()
