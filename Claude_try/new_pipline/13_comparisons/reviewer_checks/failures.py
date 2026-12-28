"""7. Three lowest revised lumbar scores per task, with the worst example in four tasks."""

import clinical_heatmap as heat
import example_signals as example
import layout
import numpy as np
import pandas as pd
import study
import vimu
from labels import TASK
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from review_data import LOCAL, METHODS, PLOTS, REF, save

N = 3
DISPLAY = ["walk", "tug", "sit_to_stand", "sway"]


def ranked():
    cat = study.cohort()
    wide = {}
    for name in METHODS:
        w = pd.read_pickle(study.PRIVATE / (name + "_waves.pkl"))
        include = w.site.eq(0) & w.signal.eq("acc") & w.band.eq("full") & w.method.eq(name)
        wide[name] = w[include].set_index(["clip_id", "subject", "task"], verify_integrity=True).r
    scores = pd.DataFrame(wide).dropna().reset_index()
    assert len(scores) == 968 and len(set(cat.clip_id) - set(scores.clip_id)) == 1
    fields = ["clip_id", "subject", "task", "condition", "camera", "kind"]
    cat["duration_s"] = cat.paired_end_s - cat.paired_start_s
    df = scores.merge(cat[[*fields, "duration_s"]], validate="one_to_one")
    demo = pd.read_csv(heat.CLINICAL, usecols=["subject", "cfs", "slow_gait_0_8"])
    df = df.merge(demo, on="subject", validate="many_to_one")
    assert len(df) == len(scores) and df.cfs.notna().all()
    df = df.sort_values(["task", REF, "clip_id"]).copy()
    df["rank"] = df.groupby("task").cumcount() + 1
    df["subset"] = np.where(df["rank"] <= N, "worst", "other")
    return df


def describe(df):
    rows = []
    for (task, group), g in df.groupby(["task", "subset"]):
        person = g.drop_duplicates("subject")
        rows.append(
            dict(
                task=task,
                subset=group,
                clips=len(g),
                people=len(person),
                min_r=g[REF].min(),
                median_r=g[REF].median(),
                max_r=g[REF].max(),
                gv_median_r=g.gv.median(),
                revised_below_gv=(g[REF] < g.gv).sum(),
                median_duration_s=g.duration_s.median(),
                min_duration_s=g.duration_s.min(),
                max_duration_s=g.duration_s.max(),
                median_cfs=person.cfs.median(),
                cfs_ge4_people=person.cfs.ge(4).sum(),
                slow_people=int(person.slow_gait_0_8.sum()),
                **{cam: g.camera.eq(cam).sum() for cam in sorted(df.camera.unique())},
            )
        )
    save(pd.DataFrame(rows), "07_failure_summary")
    worst = df[df.subset.eq("worst")].copy()
    assert len(worst) == N * len(vimu.TASKS)
    traces = {}
    for _, row in worst.iterrows():
        fs, x, r = example.signals(row.clip_id)
        for method in METHODS:
            np.testing.assert_allclose(r[method], row[method], rtol=0, atol=1e-9)
        worst.loc[row.name, "valid_s"] = len(x["worn"]) / fs
        if row["rank"] == 1:
            traces[row.task] = fs, x, r
    worst["plotted"] = worst.task.isin(DISPLAY) & worst["rank"].eq(1)
    worst.to_csv(LOCAL / "07_worst_clips.csv", index=False)
    print(len(worst), "verified traces,", worst.subject.nunique(), "participants")
    return traces


def draw(traces):
    fig = layout.canvas(943, 354)
    axes = fig.subplots(
        2,
        len(DISPLAY),
        sharex="col",
        sharey="col",
        gridspec_kw={
            "left": 0.08,
            "right": 0.99,
            "bottom": 0.15,
            "top": 0.79,
            "wspace": 0.27,
            "hspace": 0.22,
        },
    )
    colors = {"gv": layout.BLUE, REF: layout.TEAL}
    for j, task in enumerate(DISPLAY):
        fs, x, r = traces[task]
        t = np.arange(len(x["worn"])) / fs
        for i, method in enumerate(METHODS):
            ax = axes[i, j]
            ax.plot(t, x["worn"], color=example.WORN, lw=1.35)
            ax.plot(t, x[method], color=colors[method], lw=1.0)
            ax.set_xlim(0, t[-1])
            ax.xaxis.set_major_locator(MaxNLocator(5))
            ax.yaxis.set_major_locator(MaxNLocator(4))
            ax.grid(axis="y", color=layout.GRID, lw=0.6)
            ax.set_axisbelow(True)
            ax.tick_params(length=3)
            ax.text(
                0.98,
                0.98,
                f"r = {r[method]:.2f}".replace("-", "−"),
                transform=ax.transAxes,
                ha="right",
                va="top",
                fontsize=13,
                color=colors[method],
            )
        low, high = axes[0, j].get_ylim()
        axes[0, j].set_ylim(low, high + 0.32 * (high - low))
        axes[0, j].set_title(TASK[task], fontweight="bold", fontsize=15, pad=7)
    fig.supylabel("Lumbar acceleration (m/s²)", x=0.004, size=15)
    fig.supxlabel("Time in valid stretch (s)", y=0.012, size=15)
    fig.legend(
        [Line2D([], [], lw=2, color=c) for c in (example.WORN, layout.BLUE, layout.TEAL)],
        ["Worn IMU", "GVHMR", "HTD-Refine + quiet stance"],
        ncol=3,
        loc="upper center",
    )
    fig.savefig(PLOTS / "07_worst_signals.png", dpi=235, bbox_inches="tight", pad_inches=0.06)


def pauses():
    source = pd.read_csv(study.FOLLOW / "physics_pauses.csv")
    pieces = pd.read_csv(study.FOLLOW / "private/physics_pauses.csv")
    assert set(pieces.cohort) == {"evaluation"}
    means = (
        pieces.groupby(["clip_id", "task", "subject", "length", "method"]).r.mean().unstack().reset_index()
    )
    counts = []
    for row in source.itertuples():
        t = means if row.task == "all" else means[means.task.eq(row.task)]
        assert row.stretches == len(t) and row.term_better == (t.term > t.body).sum()
        np.testing.assert_allclose([row.body, row.term], [t.body.mean(), t.term.mean()])
        counts.append(t.subject.nunique())
    save(source.assign(people=counts), "07_pauses")


if __name__ == "__main__":
    draw(describe(ranked()))
    pauses()
