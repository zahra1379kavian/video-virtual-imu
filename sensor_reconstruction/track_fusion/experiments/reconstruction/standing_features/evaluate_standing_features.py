from fall_labels import recurrent_fallers

import sys, ast
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fusion_workflow import *
from sklearn.metrics import roc_auc_score


def measure(t, sids):
    fs = t["fs"]
    signal = "Accelerometer" if len(sids) == 1 else "Gyroscope"
    vals = [t["sensors"][s]["values"][signal][:, :2] for s in sids]
    sl = longest(
        t["valid"]
        & np.logical_and.reduce(
            [
                t["sensors"][s]["valid"] & np.isfinite(x).all(1)
                for s, x in zip(sids, vals)
            ]
        )
    )
    if sl.stop - sl.start < 2.5 * fs:
        return {}
    if len(sids) == 1:
        return {sids[0] + "_acc_rms": rms(band(vals[0][sl], fs, 0.1, 2))}
    out = {}
    for lo, hi in [(0.1, 1), (1, 2)]:
        a, b, c = [band(x[sl], fs, lo, hi) for x in vals]
        product = a * (b + c) / 2
        out[f"counter_{lo}_{hi}"] = (
            np.maximum(-product, 0).sum() / abs(product).sum()
            if abs(product).sum() > 0
            else np.nan
        )
    return out


SITES = [("7490",), ("7507",), ("6360", "6306", "6307")]
# The four features in the layout of the feature map (FEATURE_KEYS). signal_source 'stage4' marks them: they
# are not in the frozen 578-feature atlas, so Stages 8 and 10 report them as their own group.
MAP_KEYS = {
    "7490_acc_rms": (
        "7490_acc_rms",
        "horizontal_rms_0.1_2Hz",
        "",
        "",
        "m/s^2",
        "7490",
        "stage4",
        "",
    ),
    "7507_acc_rms": (
        "7507_acc_rms",
        "horizontal_rms_0.1_2Hz",
        "",
        "",
        "m/s^2",
        "7507",
        "stage4",
        "",
    ),
    "counter_0.1_1": (
        "counter_0.1_1",
        "counter_movement_share_0.1_1Hz",
        "",
        "",
        "ratio",
        "6360;6306;6307",
        "stage4",
        "",
    ),
    "counter_1_2": (
        "counter_1_2",
        "counter_movement_share_1_2Hz",
        "",
        "",
        "ratio",
        "6360;6306;6307",
        "stage4",
        "",
    ),
}


def map_values(trial):
    """The four features of one trial, keyed like the rows of the feature map (used by Stages 8 and 10)."""
    return {
        MAP_KEYS[k]: float(v)
        for sids in SITES
        for k, v in measure(trial, sids).items()
        if np.isfinite(v)
    }


def map_rows(row, name, trial):
    """Same layout as pipeline.features(), so the four features can sit beside the atlas features."""
    rows = [
        dict(zip(FEATURE_KEYS, k)) | dict(value=v) for k, v in map_values(trial).items()
    ]
    return pd.DataFrame(rows, columns=FEATURE_KEYS + ["value"]).assign(
        **{k: row[k] for k in CLIP_KEYS}, method=name
    )


def job(row):
    ts = trials(row)
    routes = {"real": ts["real"]}
    step2 = read(cache(2, row))
    for m in TRACKERS:
        routes[m] = replace(ts[m], step2[m])
    return [
        dict(
            subject=row["subject"],
            cohort=row["cohort"],
            condition=row["condition"],
            method=m,
            feature=k,
            value=v,
        )
        for m, t in routes.items()
        for sids in SITES
        for k, v in measure(t, sids).items()
    ]


def main():
    a = pd.DataFrame(
        [
            v
            for g in pool_map(job, catalog().query("task=='sway'").to_dict("records"))
            for v in g
        ]
    )
    a.to_csv(STAGES[4] / "values.csv", index=False)

    fallers = recurrent_fallers()
    w = a.pivot(
        index=["cohort", "subject", "condition", "feature"],
        columns="method",
        values="value",
    ).reset_index()
    rows = []
    for c in ["development", "evaluation", "all"]:
        for (cond, k), g in (w if c == "all" else w[w.cohort == c]).groupby(
            ["condition", "feature"]
        ):
            for m in ["real", *TRACKERS]:
                sub = g.dropna(subset=["real", m])
                labels = sub.subject.isin(fallers)
                auc = roc_auc_score(labels, sub[m]) if labels.nunique() == 2 else np.nan
                rows.append(
                    dict(
                        cohort=c,
                        condition=cond,
                        feature=k,
                        method=m,
                        fallers=labels.sum(),
                        nonfallers=(~labels).sum(),
                        auc=auc,
                    )
                    | agreement(sub.real, sub[m])
                )
    pd.DataFrame(rows).to_csv(STAGES[4] / "agreement.csv", index=False)


if __name__ == "__main__":
    main()
