import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fusion_workflow import *
from matplotlib import pyplot as plt
from matplotlib.font_manager import findfont, FontProperties


def icc_cols(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    n = ok.sum(0)
    a = np.where(ok, a, np.nan)
    b = np.where(ok, b, np.nan)
    ma, mb = np.nanmean(a, 0), np.nanmean(b, 0)
    va, vb = np.nanvar(a, 0), np.nanvar(b, 0)
    cov = np.nanmean((a - ma) * (b - mb), 0)
    den = (
        va
        + vb
        + (ma - mb) ** 2 * (n - 1) / np.maximum(n, 1)
        - (va + vb - 2 * cov) / np.maximum(n, 1)
    )
    return np.divide(
        2 * cov,
        den,
        out=np.full(n.shape, np.nan),
        where=(n >= 3) & (den > 1e-15) & (va > 0) & (vb > 0),
    )


def clip_features():
    raw = []
    for scope in ["sway", "moving"]:
        x = csv(OLD / scope / "features.csv")
        if "side" not in x:
            x["side"] = ""
        raw.append(x[x.method.isin(["real", "baseline", "lk"])])
    raw.append(pd.read_pickle(STAGES[7] / "features.pkl"))
    raw.append(pd.read_pickle(STAGES[7] / "comparator_features.pkl"))
    d = pd.read_pickle(STAGES[2] / "features.pkl")
    raw.append(d[d.method == "dev_lk"].assign(method="standing_cal"))
    raw = pd.concat(raw, ignore_index=True)
    atlas = (
        csv(OLD / "feature_agreement.csv")
        .query(
            "method=='lk' and support=='common' and cohort=='all' and atlas_eligible"
        )
        .copy()
    )
    atlas = atlas[pd.to_numeric(atlas.icc, errors="coerce").notna()]
    return raw.merge(atlas[KEYS], on=KEYS, validate="many_to_one")


def main():
    import warnings

    warnings.filterwarnings("ignore", category=RuntimeWarning)
    import zlib

    raw = clip_features()
    scores = pd.read_pickle(STAGES[7] / "signals.pkl").query(
        "cohort=='evaluation' and signal=='Accelerometer' and band=='slow'"
    )
    rows = []
    for (task, cond), g in raw.query("cohort=='evaluation'").groupby(
        ["task", "condition"]
    ):
        prior = "standing_cal" if task == "sway" else "lk"
        methods = ["real", "join_lk", "baseline", "fine_lk", prior]
        wide = g.pivot(
            index=["subject", "clip_id", *FEATURE_KEYS],
            columns="method",
            values="value",
        )
        p = wide.reindex(columns=methods).dropna().reset_index()
        people = (
            p.groupby(["subject", *FEATURE_KEYS])[methods].mean().unstack(FEATURE_KEYS)
        )
        # Track-only route as Stage 10 builds it (frozen body). It has its own common support, so that the
        # three comparisons above keep theirs.
        frozen = (
            wide.reindex(columns=["real", "join_lk", "tracks_frozen"])
            .dropna()
            .reset_index()
        )
        frozen = (
            frozen.groupby(["subject", *FEATURE_KEYS])[
                ["real", "join_lk", "tracks_frozen"]
            ]
            .mean()
            .unstack(FEATURE_KEYS)
        )
        sg = (
            scores[(scores.task == task) & (scores.condition == cond)]
            .groupby(["subject", "method"])
            .waveform_share.median()
            .unstack()
        )
        # In standing the prior route is Step 2 for the features, so its waveform is compared as well ('same').
        pairs = [
            ("baseline", "coarse"),
            ("fine_lk", "fine_lk"),
            (prior, "previous"),
            ("tracks_frozen", "tracks_frozen"),
        ] + ([(prior, "standing_cal")] if task == "sway" else [])
        for other, col in pairs:
            for metric in ["feature_icc", "slow_acceleration"]:
                if (other, col) == (
                    "standing_cal",
                    "standing_cal",
                ) and metric == "feature_icc":
                    continue
                if metric == "feature_icc":
                    table = frozen if other == "tracks_frozen" else people
                    if not len(table):
                        continue
                    a, b, c = [
                        table[m].to_numpy(float) for m in ["real", "join_lk", other]
                    ]
                    ind = np.arange(len(a))

                    def statistic(i):
                        j, k = icc_cols(a[i], b[i]), icc_cols(a[i], c[i])
                        good = np.isfinite(j) & np.isfinite(k)
                        return (
                            np.median(j[good]) - np.median(k[good])
                            if good.any()
                            else np.nan
                        )
                else:
                    # 'previous' is the archived Stage 9 LK signal; 'standing_cal' is the Step 2 standing route.
                    v = (sg.join_lk - sg[col]).dropna().to_numpy()
                    ind = np.arange(len(v))

                    def statistic(i):
                        return np.median(v[i])

                # One seed per row, so a row does not change when another comparison is added.
                rng = np.random.default_rng(
                    zlib.crc32(f"{task}|{cond}|{metric}|{other}|{col}".encode())
                )
                change = statistic(ind)
                draws = [statistic(rng.choice(ind, len(ind))) for _ in range(2000)]
                lo, hi = np.nanquantile(draws, [0.025, 0.975])
                rows.append(
                    dict(
                        task=task,
                        condition=cond,
                        metric=metric,
                        against=other if metric == "feature_icc" else col,
                        n=len(ind),
                        change=change,
                        lower=lo,
                        upper=hi,
                        loss=hi < 0,
                    )
                )
    pd.DataFrame(rows).to_csv(STAGES[7] / "gate.csv", index=False)
    w = pd.read_csv(STAGES[7] / "weights.csv").query("tracker=='lk' and mode=='join'")
    plt.rcParams["font.family"] = "Times New Roman"
    findfont(FontProperties(family="Times New Roman"), fallback_to_default=False)
    fig, ax = plt.subplots(figsize=(4.8, 3.1))
    for task, g in w.merge(catalog()[["clip_id", "task"]], on="clip_id").groupby(
        "task"
    ):
        p = g.groupby("clip_id")[["movement", "fine_weight"]].median()
        ax.scatter(1000 * p.movement, p.fine_weight, s=10, alpha=0.65, label=task)
    ax.set(
        xscale="log",
        xlabel="Coarse band displacement (mm RMS)",
        ylabel="Weight on point tracks",
        ylim=(-0.03, 1.03),
    )
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(STAGES[7] / "weights.png", dpi=240)
    print(pd.DataFrame(rows).groupby(["task", "condition"]).loss.sum())


if __name__ == "__main__":
    main()
