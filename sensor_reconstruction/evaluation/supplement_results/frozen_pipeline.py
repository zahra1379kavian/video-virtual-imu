"""The frozen recurrent-label pipeline (univariate top-20 + ridge, C = 0.1) applied to any matrix.

Imports prepare/fit_predict from classification_predictio_task.algorithms.small_panel_prediction so the availability filter,
median imputation, standardisation, selector and head are byte-for-byte the published ones. Adds one
option the published runner does not have: a separate test-source matrix, so a classifier trained on
one measurement source (e.g. real IMU) is applied to another (virtual or degraded) for the held-out
participants. Splits, seeds and repeats follow config.py (recurrent: 4 folds x 10 repeats, seeds 42..51).
Run with /var/tmp/fall_experiments_zkavian/tabpfn35/bin/python (the environment of the published runs).
"""
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

import common_supp as c

sys.path.insert(0, str(c.PROJECT))
from classification_predictio_task.algorithms.small_panel_prediction import config as C          # noqa: E402
from classification_predictio_task.algorithms.small_panel_prediction.evaluate import fit_predict, prepare   # noqa: E402

warnings.filterwarnings('ignore')


def run(train_source, y, test_source=None, repeats=C.REPEATS, k=20, selector='univariate', head='ridge', n_splits=None,
        inner=True, seed0=C.SEED0):
    """Return per-(repeat, subject) held-out scores and per-fold selected columns."""
    y = y.dropna().astype(int)
    subjects = y.index
    columns = train_source.columns
    Xtr_all = train_source.reindex(index=subjects, columns=columns)
    Xte_all = (train_source if test_source is None else test_source).reindex(index=subjects, columns=columns)
    meta = pd.DataFrame({'movement_group': 'all'}, index=columns)
    yv = y.values
    n_splits = n_splits or C.LABELS['recurrent']['n_splits']
    rows, selected = [], []
    for r in range(repeats):
        seed = seed0 + r
        for f, (tr, te) in enumerate(StratifiedKFold(n_splits, shuffle=True, random_state=seed).split(Xtr_all, yv)):
            Xtr, Xte, Xtr_raw, cols, groups = prepare(Xtr_all.iloc[tr], Xte_all.iloc[te], meta)
            score, idx, _ = fit_predict(selector, k, head, seed, 'cpu', Xtr, Xte, yv[tr], Xtr_raw, groups, None)
            thr = np.nan
            if inner:
                inner_scores = np.full(len(tr), np.nan)
                for itr, ite in StratifiedKFold(C.INNER_SPLITS, shuffle=True, random_state=seed).split(Xtr, yv[tr]):
                    A, B, A_raw, _, ig = prepare(Xtr_all.iloc[tr].iloc[itr], Xtr_all.iloc[tr].iloc[ite], meta)
                    s, _, _ = fit_predict(selector, k, head, seed, 'cpu', A, B, yv[tr][itr], A_raw, ig, None)
                    inner_scores[ite] = s
                thr = float(np.quantile(inner_scores, 1 - yv[tr].mean()))
            for j, i in enumerate(te):
                rows.append(dict(repeat=r, fold=f, subject=subjects[i], y=int(yv[i]), score=float(score[j]), threshold=thr))
            selected.append(list(cols[idx]))
    return pd.DataFrame(rows), selected


def summarize(pred, draws=2000, seed=0):
    """Subject-mean-score AUC (primary, as in ABLATION.md) with bootstrap CI, per-repeat AUC, decisions."""
    per_subject = pred.groupby('subject').agg(y=('y', 'first'), score=('score', 'mean'),
                                              positive_votes=('score', lambda s: 0)).reset_index()
    if pred.threshold.notna().all():
        votes = (pred.score >= pred.threshold).groupby(pred.subject).mean()
        per_subject['decision'] = (per_subject.subject.map(votes) >= 0.5).astype(int)
    per_subject = per_subject.drop(columns='positive_votes')
    y, s = per_subject.y.values, per_subject.score.values
    out = dict(n=int(len(y)), positives=int(y.sum()), subject_auc=c.auc(y, s))
    out['subject_auc_lo'], out['subject_auc_hi'] = c.bootstrap_auc(y, s, draws=draws, seed=seed)
    reps = [c.auc(g.y, g.score) for _, g in pred.groupby('repeat')]
    out['repeat_auc_mean'], out['repeat_auc_sd'] = float(np.mean(reps)), float(np.std(reps))
    if 'decision' in per_subject:
        d = per_subject.decision.values
        out.update(sensitivity=float(d[y == 1].mean()), specificity=float(1 - d[y == 0].mean()),
                   tp=int(((d == 1) & (y == 1)).sum()), fp=int(((d == 1) & (y == 0)).sum()),
                   fn=int(((d == 0) & (y == 1)).sum()), tn=int(((d == 0) & (y == 0)).sum()))
    return out, per_subject


def permutation_p(train_source, y, test_source=None, n=200, repeats=10, seed=0, observed=None):
    """Re-run the whole pipeline on permuted labels; p for the subject-mean AUC."""
    rng = np.random.default_rng(seed)
    y = y.dropna().astype(int)
    null = []
    for _ in range(n):
        yp = pd.Series(rng.permutation(y.values), index=y.index)
        pred, _ = run(train_source, yp, test_source, repeats=repeats, inner=False)
        s = pred.groupby('subject').agg(y=('y', 'first'), score=('score', 'mean'))
        null.append(c.auc(s.y, s.score))
    null = np.array(null)
    return float((np.sum(null >= observed) + 1) / (n + 1)), null
