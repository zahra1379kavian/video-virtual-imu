"""Read prior-year recurrent-fall labels from an authorized cohort export."""

import pandas as pd

from study_paths import FALL_LABELS


def prior_year_fall_counts(path=FALL_LABELS):
    labels = pd.read_csv(path, dtype={"subject": str})
    column = "prior_year_falls" if "prior_year_falls" in labels else "previous_count"
    counts = pd.to_numeric(labels[column], errors="raise")
    if labels["subject"].isna().any() or labels["subject"].duplicated().any():
        raise ValueError("Fall labels require a unique subject ID in each row.")
    if not (counts.notna() & counts.ge(0) & counts.mod(1).eq(0)).all():
        raise ValueError("Prior-year fall counts must be nonnegative integers.")
    return pd.Series(
        counts.to_numpy(), index=labels["subject"], name="prior_year_falls"
    )


def recurrent_fallers(path=FALL_LABELS):
    counts = prior_year_fall_counts(path)
    return set(counts.index[counts.ge(2)])
