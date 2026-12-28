"""3. Bland–Altman estimates per exact key and within-session walking repeatability."""

import layout
import numpy as np
import pandas as pd
import retest
from matplotlib.lines import Line2D

from review_data import METHODS, PLOTS, REF, SEED, SOURCES, K, clips, paired, save


def limits(people):
    rows = []
    for key, t in people.groupby(["group", *K]):
        for method in METHODS:
            d = t[method] - t.worn
            mean, sd = d.mean(), d.std(ddof=1)
            lo, hi = mean - 1.96 * sd, mean + 1.96 * sd
            rows.append(
                dict(
                    zip(["group", *K], key),
                    paper_key=t.paper_key.iloc[0],
                    method=method,
                    n=len(t),
                    paired_clips=t.clips.sum(),
                    worn_mean=t.worn.mean(),
                    virtual_mean=t[method].mean(),
                    bias=mean,
                    sd_difference=sd,
                    loa_low=lo,
                    loa_high=hi,
                    outside=int((~d.between(lo, hi)).sum()),
                    mae=d.abs().mean(),
                    median_absolute_error=d.abs().median(),
                )
            )
    return pd.DataFrame(rows)


def walking(table):
    # Replay the paper's split order and initial bootstrap draw consumption.
    members = sorted(table.subject.unique())
    rng = np.random.default_rng(SEED)
    rng.integers(len(members), size=(retest.DRAWS, len(members)))
    rows = []
    for key, t in table[table.task.eq("walk")].groupby(K):
        x = retest.halves(t, members, SOURCES, rng)
        valid = np.isfinite(x[0, :, 0, 0])
        assert valid.sum() >= retest.MIN_PEOPLE
        # Each participant counts once per split. Average the variance estimates,
        # never pool the 200 repetitions as independent people.
        delta = x[:, valid, 1, :] - x[:, valid, 0, :]
        sd = np.sqrt(delta.var(axis=1, ddof=1).mean(axis=0))
        repeats = t.groupby("subject")[SOURCES].var(ddof=1).dropna()
        assert len(repeats) == valid.sum()
        for j, method in enumerate(SOURCES):
            within = np.sqrt(repeats[method].mean())
            rows.append(
                dict(
                    zip(K, key),
                    paper_key=t.paper_key.iloc[0],
                    method=method,
                    n=valid.sum(),
                    median_clips=t.groupby("subject").size().loc[repeats.index].median(),
                    splits=retest.SPLITS,
                    split_sd_difference=sd[j],
                    split_sem=sd[j] / np.sqrt(2),
                    split_mdc95=1.96 * sd[j],
                    single_clip_within_sd=within,
                    single_clip_mdc95=1.96 * np.sqrt(2) * within,
                )
            )
    return pd.DataFrame(rows)


def draw(people):
    panels = [
        ("walking", "gait_speed", "left", "Gait speed, left (m/s)"),
        ("walking", "cadence", "", "Cadence (steps/min)"),
        ("tug", "tug_180_turn_duration", "", "TUG 180° turn (s)"),
        ("sit_to_stand", "five_rise_duration", "", "Five chair rises (s)"),
        ("sway_eyes_open", "sway_acceleration_rms_horizontal", "", "Horizontal RMS, eyes open (m/s²)"),
        ("sway_eyes_closed", "sway_acceleration_rms_horizontal", "", "Horizontal RMS, eyes closed (m/s²)"),
    ]
    fig = layout.canvas(854, 493)
    axes = fig.subplots(
        2,
        3,
        gridspec_kw={
            "left": 0.094,
            "right": 0.985,
            "bottom": 0.12,
            "top": 0.84,
            "wspace": 0.32,
            "hspace": 0.46,
        },
    )
    for ax, (g, f, side, title) in zip(axes.flat, panels):
        t = people[people.group.eq(g) & people.feature.eq(f) & people.side.eq(side)]
        assert t.subject.is_unique and len(t) >= 10
        d = t[REF] - t.worn
        ax.axhline(0, color=layout.RULE, lw=0.85)
        ax.scatter((t[REF] + t.worn) / 2, d, color=layout.TEAL, s=23, alpha=0.8, linewidth=0)
        for z in (-1.96, 0, 1.96):
            ax.axhline(
                d.mean() + z * d.std(), color=layout.RUST if z else layout.BLUE, ls="--" if z else "-", lw=1.2
            )
        ax.margins(0.07, 0.12)
        ax.set_title(title, fontweight="bold", size=14)
        ax.locator_params(nbins=4)
    fig.supylabel("Revised − worn", x=0.003, size=16)
    fig.supxlabel("Mean of revised and worn values", y=0.012, size=16)
    fig.legend(
        [
            Line2D([], [], ls="none", marker="o", color=layout.TEAL),
            Line2D([], [], color=layout.BLUE),
            Line2D([], [], color=layout.RUST, ls="--"),
        ],
        ["Participant", "Mean difference", "95% limits of agreement"],
        ncol=3,
        loc="upper center",
        bbox_to_anchor=(0.53, 1),
    )
    fig.savefig(PLOTS / "03_agreement.png", dpi=210, bbox_inches="tight", pad_inches=0.06)


if __name__ == "__main__":
    people = paired(extended=True)
    table = clips(people)
    print(
        len(people),
        "participant-key pairs from",
        len(table),
        "observations on",
        table.clip_id.nunique(),
        "clips",
    )
    save(limits(people), "03_limits")
    save(walking(table), "03_walking_mdc")
    draw(people)
