"""Phase 5, item 5: the frozen fall-history classifier arms for every route, with R0's participants and folds.

Same five primary features, same model (`classify_reconstruction.fit_predictions`: training-fold median
imputation, scaling, logistic regression C = 1, balanced classes, seed 20261027), same 32 participants, labels
and five folds as R0 (`classification/predictions.csv` of the existing run). Label: at least one fall in the
year before recording.

    A  recorded -> recorded     train and test on recorded features (identical for every route; reproduces R0's 0.557)
    B  recorded -> virtual      train on recorded, test on the route's virtual features
    C  virtual  -> virtual      train and test on the route's virtual features

A participant's virtual value is the mean over seeds. For routes with fold-fitted steps (A, A-known, B, B-folds)
the virtual features of every participant inside fold k come from the fit of fold k, so the held-out participant
never contributes to the steps that produce the training features.

Two AUCs are given: the pooled five-fold AUC of the existing figure, and the leave-pair-out AUC (every
positive/negative pair held out once, the model refitted on the others; Airola et al. 2011), which is the
project's reported AUC since 6 November. For leave-pair-out the held-out view of the virtual features is used
(refitting the fold-fitted steps for each of the pairs is not feasible); this is stated in the output.

Run:  $PY -m route_comparison.classify --routes R0 A-camera A A-known B-camera B-folds B      (extractor environment)
"""
import argparse

import numpy as np
import pandas as pd

from . import folds, paths, summarize

FEATURES = summarize.PRIMARY
ARMS = ['A_real_to_real', 'B_real_to_virtual', 'C_virtual_to_virtual']


def frozen():
    paths.use_frozen_project()
    from sensor_reconstruction.classify_reconstruction import fit_predictions, metrics
    return fit_predictions, metrics


def matrix(table, subjects, column):
    """subjects x 5 matrix of one column of a primary_by_participant table (every number is used, as in the frozen classifier)."""
    values = pd.to_numeric(table[column], errors='coerce')
    wide = table.assign(value=values).pivot_table(index='subject', columns='feature', values='value', aggfunc='mean')
    return wide.reindex(index=subjects, columns=FEATURES).to_numpy(float)


def virtual_matrix(route, subjects, fold=None):
    """Seed-mean virtual features. fold=None: held-out view; fold=k: everyone under the fit of fold k."""
    if route == 'R0':
        return matrix(pd.read_csv(paths.MAIN / 'report/primary_by_participant.csv'), subjects, 'simulated')
    stack = []
    for seed in paths.SEEDS:
        path = summarize.pooled_folder(route, 'eval', seed, fold) / 'report/primary_by_participant.csv'
        if path.is_file():
            stack.append(matrix(pd.read_csv(path), subjects, 'simulated'))
    if not stack:
        raise FileNotFoundError(f'No pooled features for route {route}, fold {fold}')
    with np.errstate(invalid='ignore'):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            return np.nanmean(np.stack(stack), axis=0)


def leave_pair_out(train_x, test_x, labels, fit_predictions):
    """Pair-outcome matrix (positives x negatives): 1 if the positive scores higher, 0.5 for a tie, 0 otherwise."""
    positives, negatives = np.flatnonzero(labels == 1), np.flatnonzero(labels == 0)
    wins = np.zeros((len(positives), len(negatives)))
    everyone = np.arange(len(labels))
    for i, p in enumerate(positives):
        for j, n in enumerate(negatives):
            keep = (everyone != p) & (everyone != n)
            scores = fit_predictions(train_x[keep], labels[keep], test_x[[p, n]])[0]
            wins[i, j] = 1.0 if scores[0] > scores[1] else 0.5 if scores[0] == scores[1] else 0.0
    return wins


def pair_ci(wins, draws=2000, seed=20261027):
    """Stratified participant bootstrap of the pair-outcome matrix (models are not refitted)."""
    rng = np.random.default_rng(seed)
    rows = rng.integers(0, wins.shape[0], (draws, wins.shape[0]))
    columns = rng.integers(0, wins.shape[1], (draws, wins.shape[1]))
    values = np.array([wins[np.ix_(r, c)].mean() for r, c in zip(rows, columns)])
    return float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))


def classify(route):
    fit_predictions, metrics = frozen()
    reference = pd.read_csv(paths.MAIN / 'classification/predictions.csv')
    subjects, labels, fold = list(reference.subject), reference.baseline_faller.to_numpy(int), reference.fold.to_numpy(int)
    real = matrix(pd.read_csv(paths.MAIN / 'report/primary_by_participant.csv'), subjects, 'real')
    heldout = virtual_matrix(route, subjects)
    fold_fitted = route in summarize.FOLD_FITTED
    predictions = np.zeros((len(subjects), 3))
    for k in sorted(set(fold)):
        test, train = fold == k, fold != k
        virtual_k = virtual_matrix(route, subjects, k) if fold_fitted else heldout
        predictions[test, 0], predictions[test, 1] = fit_predictions(real[train], labels[train], real[test], heldout[test])
        if np.isfinite(virtual_k[train]).any():
            predictions[test, 2] = fit_predictions(virtual_k[train], labels[train], virtual_k[test])[0]
        else:
            predictions[test, 2] = .5
    results = {arm: metrics(labels, predictions[:, i]) for i, arm in enumerate(ARMS)}
    rng = np.random.default_rng(20261027)
    samples = {arm: [] for arm in ARMS}
    for _ in range(2000):
        index = rng.integers(0, len(labels), len(labels))
        if len(np.unique(labels[index])) == 2:
            for i, arm in enumerate(ARMS):
                samples[arm].append(metrics(labels[index], predictions[index, i])['auc'])
    for arm in ARMS:
        results[arm]['auc_ci95'] = np.percentile(samples[arm], [2.5, 97.5]).tolist()
    pairs = dict(A_real_to_real=leave_pair_out(real, real, labels, fit_predictions),
                 B_real_to_virtual=leave_pair_out(real, heldout, labels, fit_predictions),
                 C_virtual_to_virtual=leave_pair_out(heldout, heldout, labels, fit_predictions) if np.isfinite(heldout).any() else None)
    for arm, wins in pairs.items():
        if wins is not None:
            results[arm]['lpo_auc'] = float(wins.mean())
            results[arm]['lpo_auc_ci95'] = list(pair_ci(wins))
    same = float(np.mean((predictions[:, 0] >= .5) == (predictions[:, 1] >= .5)))
    available = {feature: int(np.isfinite(heldout[:, i]).sum()) for i, feature in enumerate(FEATURES)}
    output = paths.RESULTS / 'routes' / 'eval' / route
    output.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(dict(subject=subjects, baseline_faller=labels, fold=fold, **{arm: predictions[:, i] for i, arm in enumerate(ARMS)}))
    table.to_csv(output / 'classifier_predictions.csv', index=False)
    summary = dict(route=route, participants=len(subjects), positives=int(labels.sum()), features=FEATURES, experiments=results,
                   A_vs_B_same_decision_fraction=same, participants_with_virtual_feature=available,
                   participants_without_any_virtual_feature=int((~np.isfinite(heldout).any(1)).sum()),
                   folds='R0 folds (classification/predictions.csv); fold-fitted steps refitted per fold' if fold_fitted else 'R0 folds',
                   leave_pair_out='virtual features in the held-out view; fold-fitted steps are not refitted per pair' if fold_fitted else 'frozen model refitted per pair',
                   endpoint='at least one fall in the year before recording (not prospective)')
    paths.write_json(output / 'classification.json', summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--routes', nargs='+', required=True)
    args = parser.parse_args()
    rows = []
    for route in args.routes:
        if route in summarize.FOLD_FITTED:
            summarize.pool_route(route, 'eval', all_folds=True)
        summary = classify(route)
        for arm in ARMS:
            e = summary['experiments'][arm]
            rows.append(dict(route=route, arm=arm, auc=e['auc'], auc_ci_low=e['auc_ci95'][0], auc_ci_high=e['auc_ci95'][1], lpo_auc=e.get('lpo_auc'),
                             lpo_ci_low=e.get('lpo_auc_ci95', [None, None])[0], lpo_ci_high=e.get('lpo_auc_ci95', [None, None])[1],
                             balanced_accuracy=e['balanced_accuracy'], brier=e['brier'], same_decision_A_B=summary['A_vs_B_same_decision_fraction']))
    table = pd.DataFrame(rows)
    path = paths.RESULTS / 'routes' / 'eval' / 'classification_all_routes.csv'
    if path.is_file():
        old = pd.read_csv(path)
        table = pd.concat([old[~old.route.isin(set(table.route))], table], ignore_index=True)
    table.to_csv(path, index=False)
    print(table.round(3).to_string(index=False))


if __name__ == '__main__':
    main()
