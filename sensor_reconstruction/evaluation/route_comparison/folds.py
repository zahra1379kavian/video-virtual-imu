"""Participant folds for every step that is fitted on recorded IMU of other participants.

eval   the five folds of the frozen classifier (R0's `classification/predictions.csv`, seed 20261027), so
       fold-fitted steps are refitted inside each classifier fold. Evaluation participants that the frozen
       classifier did not include are spread over the folds in name order; they are only ever held out.
dev    leave-one-participant-out over the five development participants.

`training_subjects(scope, fold)` is the single place that decides who may be used for fitting.
Output: results/folds/<scope>_folds.csv
"""
import pandas as pd

from . import manifest, paths


def build(scope):
    subjects = sorted(manifest.load('clips', scope).subject.unique())
    if scope == 'dev':
        table = pd.DataFrame(dict(subject=subjects, fold=range(1, len(subjects) + 1), in_frozen_classifier=False))
    else:
        frozen = pd.read_csv(paths.MAIN / 'classification/predictions.csv')[['subject', 'fold']]
        known = dict(zip(frozen.subject, frozen.fold))
        extra = [s for s in subjects if s not in known]
        rows = [dict(subject=s, fold=int(known[s]), in_frozen_classifier=True) for s in subjects if s in known]
        rows += [dict(subject=s, fold=1 + index % 5, in_frozen_classifier=False) for index, s in enumerate(extra)]
        table = pd.DataFrame(rows).sort_values('subject')
        missing = sorted(set(known) - set(subjects))
        if missing:
            raise ValueError(f'Classifier participants without clips: {missing}')
    output = paths.RESULTS / 'folds'
    output.mkdir(parents=True, exist_ok=True)
    table.to_csv(output / f'{scope}_folds.csv', index=False)
    return table


def load(scope):
    path = paths.RESULTS / 'folds' / f'{scope}_folds.csv'
    return pd.read_csv(path) if path.is_file() else build(scope)


def fold_ids(scope):
    return sorted(load(scope).fold.unique())


def training_subjects(scope, fold):
    table = load(scope)
    return sorted(table[table.fold != fold].subject)


def heldout_subjects(scope, fold):
    table = load(scope)
    return sorted(table[table.fold == fold].subject)


def fold_of(scope):
    return dict(zip(load(scope).subject, load(scope).fold))


if __name__ == '__main__':
    for scope in ['dev', 'eval']:
        table = build(scope)
        print(scope, table.groupby('fold').subject.count().to_dict(), 'not in frozen classifier:', list(table[~table.in_frozen_classifier].subject) if scope == 'eval' else '-')
