"""Read prior-year recurrent-fall labels from an authorized cohort export."""

import pandas as pd

from study_paths import FALL_LABELS


def recurrent_fallers(path=FALL_LABELS):
    labels = pd.read_csv(path, dtype={"subject": str})
    counts = pd.to_numeric(labels["prior_year_falls"], errors="raise")
    if labels["subject"].isna().any() or labels["subject"].duplicated().any():
        raise ValueError("Fall labels require a unique subject ID in each row.")
    if not (counts.notna() & counts.ge(0) & counts.mod(1).eq(0)).all():
        raise ValueError("Prior-year fall counts must be nonnegative integers.")
    return set(labels.loc[counts.ge(2), "subject"])
