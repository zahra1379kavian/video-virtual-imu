"""Compare real and reconstructed features with identical participant-level folds."""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .common import number, read_csv, sha256, write_csv, write_json
from .pilot import AUDIT, PILOTS
from .report_pilot import TARGETS


def baseline_group(row):
    previous = number(row.get('previous_falls'))
    if previous is None:
        return 'Unclassified'
    if previous < 0 or previous != int(previous):
        raise ValueError('Prior-year falls must be a nonnegative integer')
    return 'Healthy' if previous == 0 else 'Patients'


def fit_predictions(train, labels, *tests):
    available = np.isfinite(train).any(0)
    if not available.any():
        raise ValueError('No observed training features; a classifier cannot be fitted')
    model = make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), LogisticRegression(C=1, class_weight='balanced', max_iter=2000, random_state=20261027))
    model.fit(train[:, available], labels)
    return [model.predict_proba(test[:, available])[:, 1] for test in tests]


def metrics(labels, probability):
    return dict(auc=float(roc_auc_score(labels, probability)), balanced_accuracy=float(balanced_accuracy_score(labels, probability >= .5)), brier=float(brier_score_loss(labels, probability)))


def compare(features, cohort, output):
    output.mkdir(parents=True, exist_ok=False)
    rows, groups = read_csv(features), {r['subject']: r for r in read_csv(cohort)}
    subjects = sorted({r['subject'] for r in rows})
    if set(subjects) & set(PILOTS):
        raise ValueError('Pilot participants must not enter classification training or evaluation')
    names = list(TARGETS)
    cases, exclusions, real, simulated, labels = [], [], [], [], []
    for subject in subjects:
        values = {r['feature']: r for r in rows if r['subject'] == subject}
        arrays = [[number(values.get(feature, {}).get(source)) for feature in names] for source in ['real', 'simulated']]
        arrays = [np.array([np.nan if x is None else x for x in row]) for row in arrays]
        group = baseline_group(groups[subject])
        if group not in ['Healthy', 'Patients'] or any(np.isfinite(row).sum() < 2 for row in arrays):
            exclusions.append(dict(subject=subject, reason='Unknown baseline fall group or fewer than two available primary features in either modality', real_features=int(np.isfinite(arrays[0]).sum()), simulated_features=int(np.isfinite(arrays[1]).sum())))
            continue
        cases.append(subject)
        real.append(arrays[0])
        simulated.append(arrays[1])
        labels.append(int(group == 'Patients'))
    real, simulated, labels = np.array(real), np.array(simulated), np.array(labels)
    if len(np.unique(labels)) != 2 or min(np.bincount(labels)) < 2:
        raise ValueError('Insufficient eligible participants in both baseline fall groups')
    folds = min(5, int(min(np.bincount(labels))))
    predictions = np.zeros((len(labels), 3))
    assignments = np.zeros(len(labels), int)
    for fold, (train, test) in enumerate(StratifiedKFold(folds, shuffle=True, random_state=20261027).split(real, labels), 1):
        predictions[test, 0], predictions[test, 1] = fit_predictions(real[train], labels[train], real[test], simulated[test])
        predictions[test, 2] = fit_predictions(simulated[train], labels[train], simulated[test])[0]
        assignments[test] = fold
    experiments = ['A_real_to_real', 'B_real_to_simulated', 'C_simulated_to_simulated']
    results = {name: metrics(labels, predictions[:, index]) for index, name in enumerate(experiments)}
    rng = np.random.default_rng(20261027)
    resamples = {name: [] for name in experiments}
    differences = []
    for _ in range(2000):
        sample = rng.integers(0, len(labels), len(labels))
        if len(np.unique(labels[sample])) != 2:
            continue
        sampled = [metrics(labels[sample], predictions[sample, index]) for index in range(3)]
        for name, value in zip(experiments, sampled):
            resamples[name].append(value)
        differences.append(sampled[1]['auc'] - sampled[0]['auc'])
    for name in experiments:
        for metric in ['auc', 'balanced_accuracy', 'brier']:
            results[name][metric + '_ci95'] = np.percentile([r[metric] for r in resamples[name]], [2.5, 97.5]).tolist()
    consistency = dict(same_decision_fraction=float(np.mean((predictions[:, 0] >= .5) == (predictions[:, 1] >= .5))), mean_absolute_probability_difference=float(np.mean(abs(predictions[:, 0] - predictions[:, 1]))), probability_correlation=float(np.corrcoef(predictions[:, :2].T)[0, 1]) if min(predictions[:, :2].std(0)) > 1e-10 else None, auc_difference_B_minus_A=results[experiments[1]]['auc'] - results[experiments[0]]['auc'], auc_difference_ci95=np.percentile(differences, [2.5, 97.5]).tolist())
    output_rows = [dict(subject=subject, baseline_faller=int(labels[index]), fold=int(assignments[index]), **{name: float(predictions[index, j]) for j, name in enumerate(experiments)}) for index, subject in enumerate(cases)]
    write_csv(output / 'predictions.csv', output_rows)
    write_csv(output / 'exclusions.csv', exclusions, ['subject', 'reason', 'real_features', 'simulated_features'])
    label_rows = [dict(subject=subject, previous_falls=row.get('previous_falls', ''), legacy_snapshot_group=row.get('group', ''), baseline_group=baseline_group(row), pilot=subject in PILOTS, classifier_eligible=subject in cases) for subject, row in sorted(groups.items())]
    write_csv(output / 'label_audit.csv', label_rows)
    write_json(output / 'results.json', dict(participants=len(cases), pilot_participants_excluded=sorted(PILOTS), endpoint='Recorded baseline prior-year falls: zero versus at least one; not prospective fall prediction', label_source='Derived directly from frozen previous_falls; legacy group and follow-up codes are not classification labels', corrected_legacy_groups=[row['subject'] for row in label_rows if row['baseline_group'] != row['legacy_snapshot_group']], features=names, folds=folds, seed=20261027, model='LogisticRegression C=1, balanced class weights; training-fold median imputation and standardization; threshold 0.5', feature_missingness='Fewer than two observed primary features in either modality excludes the participant; remaining missing values use training-fold medians. Features entirely missing in a training fold are omitted in that fold.', experiments=results, A_vs_B=consistency, confidence_intervals='Paired participant bootstrap of fixed out-of-fold predictions; does not include full model-refitting uncertainty', feature_sha256=sha256(features), cohort_sha256=sha256(cohort), interpretation='Secondary exploratory fall-history classification; similar predictions do not establish sensor equivalence or future-fall-risk validity.'))
    print(json.dumps(dict(experiments=results, A_vs_B=consistency), indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--features', type=Path, required=True)
    parser.add_argument('--cohort', type=Path, default=AUDIT / 'snapshot/cohort.csv')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    compare(args.features, args.cohort, args.output)


if __name__ == '__main__':
    main()
