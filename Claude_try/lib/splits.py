"""Participant splits, fixed once before any model was fitted (23 Dec 2026).

development   the study's five development people. Free to use for any choice.
explore       23 evaluation people. All iteration (model choice, cut-offs, ablations) happens here,
              with participant-grouped cross-validation.
confirm       12 evaluation people drawn at random with the seed below. They are not scored until a
              recipe is frozen; then the recipe is trained on development + explore and scored once.

Folds never split a person: every clip, site and task of a participant is on one side.
"""
import numpy as np

import vimu

SEED = 20261223
N_CONFIRM = 12
FOLDS = 5


def people():
    cat = vimu.catalog()
    dev = sorted(cat[cat.cohort.eq("development")].subject.unique())
    ev = sorted(cat[cat.cohort.eq("evaluation")].subject.unique())
    order = np.random.default_rng(SEED).permutation(len(ev))
    confirm = sorted(ev[i] for i in order[:N_CONFIRM])
    explore = sorted(ev[i] for i in order[N_CONFIRM:])
    return dict(development=dev, explore=explore, confirm=confirm)


def folds(subjects, k=FOLDS, seed=SEED):
    """Deterministic k folds of a subject list: list of (train_subjects, test_subjects)."""
    subjects = sorted(subjects)
    order = np.random.default_rng(seed + 1).permutation(len(subjects))
    parts = [sorted(subjects[i] for i in order[j::k]) for j in range(k)]
    return [(sorted(set(subjects) - set(part)), part) for part in parts]


def role(subject, split=None):
    split = split or people()
    for name, members in split.items():
        if subject in members:
            return name
    raise KeyError(subject)


if __name__ == "__main__":
    split = people()
    cat = vimu.catalog()
    cat["role"] = cat.subject.map(lambda s: role(s, split))
    print({k: len(v) for k, v in split.items()})
    print(cat.groupby(["role", "task"]).agg(clips=("clip_id", "size"), people=("subject", "nunique")).unstack(0).to_string())
    for i, (train, test) in enumerate(folds(split["explore"])):
        print("explore fold", i, "test people", len(test))
