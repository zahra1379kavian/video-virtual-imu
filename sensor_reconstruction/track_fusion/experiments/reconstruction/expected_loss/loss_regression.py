"""Expected-loss routing: for every unit, use the pathway with the smallest predicted loss.

Unit u      one sensor, one signal type (accelerometer or gyroscope), one frequency band, in one clip.
Pathways    fixed ways of making the virtual signal. The first one is the default (the 3D body).
Loss        L_k(u) = share of the worn signal's power that pathway k does not explain in that band
            (1 - the Stage 0 waveform score), clipped to [0, 2]. Known only on paired clips.
Input x(u)  numbers measured from the video alone. No task label, no worn IMU.
Router      for every pathway k other than the default, a regression d_k(x) ~ E[ L_k - L_default | x ].
Route       r(x) = argmin over { 0 for the default, d_k(x) }. A tie goes to the default.

Why this is enough: the expected loss of a router, E[ L_r(x) ], is smallest when every x goes to the pathway
with the smallest conditional expected loss. The pathways are fixed and every pathway's loss is known on
the training clips, so the router is trained by plain regression. Nothing is sampled, there is no temperature.

Three router types are compared. They differ only in what they may look at:
  movement  one input (movement of the 3D body in the unit's band), monotone: more movement can only make the
            tracks look worse. This is a learned threshold.
  linear    all inputs, ridge regression.
  boosted   all inputs, gradient-boosted trees.
The type is chosen with the training people only (person-wise 5-fold, lowest risk); a tie goes to the simpler type.
No task label is used in training or in this choice.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import RidgeCV

KINDS = ("movement", "linear", "boosted")  # simplest first: the order decides ties
CLIP = 2.0
FOLDS = 5


def losses(share):
    """Waveform score -> loss, clipped so that one very bad clip cannot dominate the fit."""
    return (1 - share).clip(0, CLIP)


def fit(kind, train, inputs, paths):
    """Fit one regression per non-default pathway. Returns predict(frame) -> (units, len(paths) - 1)."""
    models = []
    for k in paths[1:]:
        y = (train["L_" + k] - train["L_" + paths[0]]).to_numpy(float)
        if kind == "movement":
            m = IsotonicRegression(increasing=True, out_of_bounds="clip").fit(
                train["mv"].to_numpy(float), y
            )
            models.append(lambda f, m=m: m.predict(f["mv"].to_numpy(float)))
        elif kind == "linear":
            m = RidgeCV(alphas=np.logspace(-2, 3, 12)).fit(
                train[inputs].to_numpy(float), y
            )
            models.append(lambda f, m=m: m.predict(f[inputs].to_numpy(float)))
        elif kind == "boosted":
            m = HistGradientBoostingRegressor(
                max_depth=3, max_iter=150, learning_rate=0.05, random_state=0
            ).fit(train[inputs].to_numpy(float), y)
            models.append(lambda f, m=m: m.predict(f[inputs].to_numpy(float)))
        else:
            raise ValueError(kind)
    return lambda f: np.column_stack([m(f) for m in models])


def route(predicted):
    """Index of the chosen pathway (0 = default). argmin keeps the first of equal values, so ties go to the default."""
    return np.column_stack([np.zeros(len(predicted)), predicted]).argmin(1)


def routed_loss(frame, index, paths):
    table = frame[["L_" + p for p in paths]].to_numpy(float)
    return table[np.arange(len(table)), index]


def risk(frame, index, paths):
    """Mean over people of each person's mean loss on the chosen pathways. No task label enters."""
    return (
        pd.Series(routed_loss(frame, index, paths), index=frame["subject"].to_numpy())
        .groupby(level=0)
        .mean()
        .mean()
    )


def folds(people, k=FOLDS):
    """People sorted by name, every k-th person in the same fold. No random number is involved."""
    people = sorted(people)
    return [people[i::k] for i in range(k)]


def choose_kind(train, inputs, paths):
    """Router type chosen inside the training people: each training person is routed by routers fitted on the
    other folds, and the type with the lowest risk wins."""
    index = {kind: np.zeros(len(train), int) for kind in KINDS}
    for held in folds(train["subject"].unique()):
        test = train["subject"].isin(held).to_numpy()
        for kind in KINDS:
            index[kind][test] = route(
                fit(kind, train[~test], inputs, paths)(train[test])
            )
    risks = {kind: risk(train, index[kind], paths) for kind in KINDS}
    return min(KINDS, key=lambda kind: (risks[kind], KINDS.index(kind))), risks


def task_choice(train, test, paths):
    """Reference that IS allowed to see the task: one pathway per task and condition, picked on the training people."""
    out = np.zeros(len(test), int)
    for key, g in train.groupby(["task", "condition"]):
        here = ((test["task"] == key[0]) & (test["condition"] == key[1])).to_numpy()
        if here.any():
            out[here] = int(
                np.argmin(
                    [risk(g, np.full(len(g), j), paths) for j in range(len(paths))]
                )
            )
    return out


def held_out_routes(
    units, people, train_people, inputs, paths, group=("signal", "band")
):
    """Route the units of `people` with routers trained on `train_people` only. One router per signal type and band.

    Returns (routes, picks). routes has one row per unit: the route of every router type, the route of the type
    chosen inside the training people ('route'), the task-specific reference, the best possible route, and the
    predicted loss differences of the chosen type. picks says which type was chosen and with what risks.
    """
    people, train_people = set(people), set(train_people)
    assert not people & train_people, "a routed person is also a training person"
    keys = ["clip_id", "subject", "sensor", "signal", "band"]
    rows, picks = [], []
    for name, g in units.groupby(list(group)):
        train, test = g[g["subject"].isin(train_people)], g[g["subject"].isin(people)]
        if not len(test):
            continue
        assert not set(train["subject"]) & set(test["subject"])
        kind, risks = choose_kind(train, inputs, paths)
        out = test[keys].copy()
        for k in KINDS:
            predicted = fit(k, train, inputs, paths)(test)
            out["route_" + k] = route(predicted)
            if k == kind:
                out["route"] = out["route_" + k]
                for j, p in enumerate(paths[1:]):
                    out["predicted_" + p] = predicted[:, j]
        out["route_task"] = task_choice(train, test, paths)
        out["route_perfect"] = test[["L_" + p for p in paths]].to_numpy(float).argmin(1)
        out["kind"] = kind
        rows.append(out)
        picks.append(
            dict(zip(group, name))
            | dict(
                routed=",".join(sorted(people)),
                training_people=train["subject"].nunique(),
                training_units=len(train),
                chosen=kind,
            )
            | {"risk_" + k: v for k, v in risks.items()}
        )
    return pd.concat(rows), pd.DataFrame(picks)
