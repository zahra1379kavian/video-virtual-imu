"""Inputs shared by the numbered reviewer analyses. Use the paper's evaluation cohort."""

from pathlib import Path

import numpy as np
import pandas as pd
import score
import study
from study import REF

HERE = Path(__file__).resolve().parent
LOCAL = study.PRIVATE / "reviewer_checks"
OUT = HERE / "tables"
PLOTS = HERE / "plots"
for directory in [OUT, LOCAL, PLOTS]:
    directory.mkdir(mode=0o700, exist_ok=True)

K = score.K
METHODS = ["gv", REF]
SOURCES = ["worn", *METHODS]
PEOPLE = ["subject", *K]
SEED = 20261228


def definitions():
    data = pd.read_csv(study.FOLLOW / "all_entries_keys.csv", dtype=str, keep_default_na=False)
    keys = data.loc[data.method.eq(REF), [*K, "group"]]
    assert len(keys) == 71 and not keys.duplicated(K).any()
    assert len(keys[["group", "feature"]].drop_duplicates()) == 48
    return keys


def paired(extended=False):
    cat = study.cohort()
    people = score.pair(METHODS).merge(definitions(), how="left", on=K, validate="many_to_one")
    people = people[people.subject.isin(cat.subject)].copy()
    people["paper_key"] = people.group.notna()
    if extended:
        extra = people.loc[~people.paper_key]
        assert extra.feature.str.startswith("turn_").all()
        people.loc[extra.index, "group"] = extra.task + "_turns_extra"
    else:
        people = people.loc[people.paper_key]
    assert people.subject.nunique() == 35 and not people.duplicated(PEOPLE).any()
    assert people.groupby(K).ngroups == (81 if extended else 71)
    assert np.isfinite(people[SOURCES]).all().all()
    return people


def clips(people):
    """Reconstruct the exact rows before score.pair takes medians, including the camera."""
    raw = pd.concat([score.table(m) for m in SOURCES], ignore_index=True)
    keys = people[[*K, "group", "paper_key"]].drop_duplicates()
    raw = raw.merge(keys, on=K, validate="many_to_one")
    cat = study.cohort()[["subject", "clip_id", "task", "condition", "camera"]]
    raw = raw.merge(cat, on=["subject", "clip_id", "task", "condition"], validate="many_to_one")
    ix = ["clip_id", *PEOPLE, "camera", "group", "paper_key"]
    wide = raw.pivot(index=ix, columns="method", values="value")[SOURCES].dropna().reset_index()
    g = wide.groupby(PEOPLE)
    rebuilt = g[SOURCES].median().assign(clips=g.size())
    expected = people.set_index(PEOPLE)[[*SOURCES, "clips"]].sort_index()
    pd.testing.assert_frame_equal(rebuilt, expected, check_names=False, check_exact=True)
    return wide


def save(frame, name):
    assert not {"clip_id", "subject"}.intersection(frame.columns)
    path = OUT / (name + ".csv")
    tmp = path.with_suffix(".tmp")
    frame.to_csv(tmp, index=False)
    tmp.replace(path)
    print(name, len(frame), "rows", flush=True)
