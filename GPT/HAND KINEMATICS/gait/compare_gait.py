"""Participant-separated folds and paired summaries shared by both experiments."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from smoke import SEED, paired

from prepare import read

OUT = Path(__file__).resolve().parent / "results"
GROUPS = ("both", "left", "right")


def walks(folder):
    all_walks = read(folder)
    data = [w for w in all_walks if w["cohort"] == "evaluation"]
    assert len(data) == 792 and len({w["person"] for w in data}) == 35
    OUT.mkdir(exist_ok=True)
    return data


def folds(data):
    people = np.unique([w["person"] for w in data])
    for k, (training, testing) in enumerate(
        KFold(5, shuffle=True, random_state=SEED).split(people), 1
    ):
        train, test = set(people[training]), set(people[testing])
        assert train.isdisjoint(test)
        yield k, train, test


def strata(df):
    for side in GROUPS:
        yield side, df if side == "both" else df[df.side == side]


def ratios(counts):
    """Compute metrics once per participant. Include false alarms in empty clips."""
    total = counts.groupby("person")[["ref", "pred", "tp"]].sum()
    return pd.DataFrame(
        {
            "precision": total.tp / total.pred.clip(lower=1),
            "recall": total.tp / total.ref.replace(0, np.nan),
            "f1": 2 * total.tp / (total.ref + total.pred).replace(0, np.nan),
        }
    )


def paired_stats(df, method, baseline):
    """Compare two absolute errors or scores on their exact shared support."""
    common = df[[method, baseline]].dropna()
    if common.empty:
        raise ValueError("No shared observations")
    return paired(common[method], common[baseline])
