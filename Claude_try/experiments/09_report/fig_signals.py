"""Report spectra and waveform examples for worn and virtual IMUs.

Uses explore people only (out-of-fold predictions). The example clip is not hand-picked: it is the walking clip whose
lumbar accelerometer correlation for the recommended method is closest to the median over all explore walking clips.
"""
import argparse
import os
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
from scipy.signal import welch

import dataset
import score
import splits
import style
import vimu

ROOT = Path(os.environ["CLAUDE_TRY"])
F = ROOT / "figures"
style.setup()
SITES = [("lumbar", 0), ("wrist_R", 12), ("shank_L", 5), ("foot_L", 7)]
SITE_LABEL = {"lumbar": "Lumbar", "wrist_R": "Right wrist", "shank_L": "Left shank", "foot_L": "Left foot"}
SITE_LAYOUT = (
    ("forehead", "sternum", "lumbar"),
    ("upperarm_L", "wrist_L", "hand_L"),
    ("upperarm_R", "wrist_R", "hand_R"),
    ("thigh_L", "shank_L", "foot_L"),
    ("thigh_R", "shank_R", "foot_R"),
)
TASK_TRACES = (
    ("Worn sensor", style.INK, 1.45),
    ("Body model (report)", "#909090", 1.15),
    ("Hybrid (recommended)", style.SERIES[0], 1.25),
)


def sources(recommended):
    return [("worn", "Worn sensor", style.INK, 1.8), ("body", "Body model (report)", style.NEUTRAL, 1.4),
            ("r_mount_eq2", "Calibration only", style.SERIES[1], 1.4), (recommended, "Hybrid (recommended)", style.SERIES[0], 1.8)]


def signals(name, d, clip):
    if name == "worn":
        return clip["real_acc"].astype(float), clip["real_gyr"].astype(float)
    return score.estimate(name, clip, d["clip_id"])


def spectra(recommended="hyb5"):
    series = sources(recommended)
    data = [d for d in dataset.load() if d["subject"] in splits.people()["explore"] and d["task"] == "walk" and len(d["y_dyn"]) >= 640]
    rows = []
    for d in data:
        clip = vimu.load(d["clip_id"])
        for name, *_ in series:
            est = signals(name, d, clip)
            if est is None:
                continue
            for k, signal in enumerate(("acc", "gyr")):
                for site, i in SITES:
                    x = est[k][i] - est[k][i].mean(0)
                    f, p = welch(x, fs=d["fs"], nperseg=256, noverlap=128, axis=0)
                    rows.append(dict(subject=d["subject"], source=name, signal=signal, site=site, p=p.sum(1)))
    freq = f
    table = pd.DataFrame(rows)
    fig, axes = plt.subplots(2, 4, figsize=(11.5, 5.2), sharex=True)
    for r_, (signal, unit) in enumerate((("acc", "(m/s²)²/Hz"), ("gyr", "(rad/s)²/Hz"))):
        for c_, (site, _) in enumerate(SITES):
            ax = axes[r_, c_]
            for name, label, color, lw in series:
                g = table[(table.source == name) & (table.signal == signal) & (table.site == site)]
                person = np.stack(g.groupby("subject").p.apply(lambda v: np.mean(np.stack(v), 0)).to_numpy())
                keep = (freq >= 0.5) & (freq <= 12)
                ax.plot(freq[keep], np.median(person, 0)[keep], color=color, lw=lw, label=label)
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.axvline(6, color=style.MUTED, lw=0.6, ls=(0, (4, 3)))
            ax.set_xticks([0.5, 1, 2, 4, 6, 12], ["0.5", "1", "2", "4", "6", "12"])
            ax.minorticks_off()
            if r_ == 0:
                ax.set_title(SITE_LABEL[site])
            if c_ == 0:
                ax.set_ylabel(("Accelerometer" if signal == "acc" else "Gyroscope") + "\npower " + unit)
            if r_ == 1:
                ax.set_xlabel("Frequency (Hz)")
    handles, names = axes[0, 0].get_legend_handles_labels()
    fig.suptitle("Power spectra in walking: worn against virtual", x=0.01, y=1.0, ha="left", fontsize=11, fontweight="bold")
    fig.legend(handles, names, loc="upper left", bbox_to_anchor=(0.005, 0.955), ncol=4, fontsize=8)
    fig.text(0.01, -0.01, "Median over 23 explore people (out-of-fold predictions), three axes summed, 2 s Welch segments. Dashed line: 6 Hz, above which the body model holds no motion.",
             fontsize=7.5, color=style.MUTED)
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    style.save(fig, F / "fig8_spectra_walking.png")


def example(recommended="hyb5"):
    table = score.score(recommended, ("explore",))
    series = sources(recommended)
    t = table[(table.task == "walk") & (table.signal == "acc") & (table.site == "lumbar") & (table.band == "full") & (table.seconds >= 6)]
    clip_id = t.iloc[(t.r - t.r.median()).abs().argsort().iloc[0]].clip_id
    d = next(x for x in dataset.load() if x["clip_id"] == clip_id)
    clip = vimu.load(clip_id)
    fs = d["fs"]
    panels = [("acc", 0, "Lumbar accelerometer", "m/s²"), ("gyr", 5, "Left shank gyroscope", "rad/s"), ("acc", 12, "Right wrist accelerometer", "m/s²")]
    fig, axes = plt.subplots(len(panels), 1, figsize=(9.5, 6.4), sharex=True)
    time = clip["t"] - clip["t"][0]
    for ax, (signal, site, title, unit) in zip(axes, panels):
        k = 0 if signal == "acc" else 1
        worn = vimu.band(clip[f"real_{signal}"][site], fs, 0.1, 6)
        axis = int(np.argmax(worn.std(0)))                       # the worn axis with the most motion
        ax.plot(time, worn[:, axis], color=style.INK, lw=1.6, label="Worn sensor")
        notes = []
        for name, label, color, lw in series[1:]:
            if name == "r_mount_eq2":
                continue
            est = vimu.band(signals(name, d, clip)[k][site], fs, 0.1, 6)
            aligned = vimu.cross_half(est, worn)
            r = vimu.scores(aligned, worn)["r"]
            ax.plot(time, aligned[:, axis], color=color, lw=1.3, label=label)
            notes.append(f"{label.split(' (')[0]}: r = {r:.2f}")
        ax.set_title(f"{title}, axis with the most worn motion    " + "   ".join(notes), fontsize=9)
        ax.set_ylabel(unit)
        ax.grid(axis="x", visible=False)
    axes[-1].set_xlabel("Time in clip (s)")
    handles, names = axes[0].get_legend_handles_labels()
    fig.suptitle("One walking clip at the median of the recommended method's lumbar agreement", x=0.01, y=1.0, ha="left", fontsize=11, fontweight="bold")
    fig.legend(handles, names, loc="upper left", bbox_to_anchor=(0.005, 0.965), ncol=3, fontsize=8)
    fig.text(0.01, -0.01, "0.1–6 Hz. Virtual signals rotated to the worn axes with the report's cross-half rotation; r is over all three axes.", fontsize=7.5, color=style.MUTED)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    style.save(fig, F / "fig9_example_walking_clip.png")


def site_label(name):
    site, _, side = name.partition("_")
    site = site.replace("upperarm", "upper arm")
    prefix = {"L": "Left ", "R": "Right ", "": ""}[side]
    return (prefix + site).capitalize()


def plot_task_signal(task, condition, signal, clip, hybrid, out):
    fs = float(clip["fs"])
    time = clip["t"] - clip["t"][0]
    fig, axes = plt.subplots(len(SITE_LAYOUT), len(SITE_LAYOUT[0]), figsize=(14.5, 11.2), sharex=True)
    for row, sites in zip(axes, SITE_LAYOUT):
        for ax, name in zip(row, sites):
            site = vimu.NAMES.index(name)
            paired, body, worn = vimu.paired(clip, "body", site, signal, extra=(hybrid[site],))
            ax.set_title(site_label(name), y=1.18, pad=0)
            ax.grid(axis="x", visible=False)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
            if paired.stop - paired.start < vimu.MIN_SECONDS * fs:
                ax.text(0.5, 0.5, "Insufficient paired data", ha="center", va="center", transform=ax.transAxes)
                ax.tick_params(left=False, labelleft=False)
                continue

            worn, body, estimate = (vimu.band(x[paired], fs, *vimu.BANDS["full"]) for x in (worn, body, hybrid[site]))
            axis = int(np.argmax(worn.std(axis=0)))
            body, estimate = (vimu.cross_half(x, worn) for x in (body, estimate))
            for trace, (_, color, width) in zip((worn, body, estimate), TASK_TRACES):
                ax.plot(time[paired], trace[:, axis], color=color, lw=width)
            ax.set_title(f"{site_label(name)} · {'XYZ'[axis]} axis", y=1.18, pad=0)
            body_r, hybrid_r = (vimu.scores(x, worn)["r"] for x in (body, estimate))
            ax.text(0, 1.025, f"Body model r = {body_r:.2f}    Hybrid r = {hybrid_r:.2f}",
                    transform=ax.transAxes, fontsize=12, va="bottom", color=style.MUTED)

    axes[-1, 0].set_xlim(0, time[-1])
    axes[-1, 0].xaxis.set_major_locator(MaxNLocator(nbins=5))
    fig.subplots_adjust(left=0.092, right=0.986, bottom=0.093, top=0.851, wspace=0.29, hspace=0.59)
    task_label = style.TASK_LABEL[task]
    if task == "sway":
        task_label += f" ({condition.replace('_', ' ')})"
    fig.suptitle(f"{task_label} · {vimu.SIGNALS[signal]}", x=0.018, y=0.985, ha="left", fontsize=22, fontweight="bold")
    handles = [Line2D([], [], label=label, color=color, lw=width) for label, color, width in TASK_TRACES]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.018, 0.946), ncol=3, borderaxespad=0)
    fig.supxlabel("Time in clip (s)", y=0.044, fontsize=15)
    unit = {"acc": "m/s²", "gyr": "rad/s"}[signal]
    fig.supylabel(f"{vimu.SIGNALS[signal]} ({unit})", x=0.017, fontsize=15)
    fig.text(0.018, 0.013, "0.1–6 Hz · Highest-variance worn axis shown · r across all three axes after cross-half rotation",
             fontsize=12, color=style.MUTED)
    style.save(fig, out / f"{task}_{vimu.SIGNALS[signal].lower()}.png")


def task_examples(recommended, walking_clip=None):
    table = score.score(recommended, ("explore",))
    lumbar = table.loc[table.signal.eq("acc") & table.site.eq("lumbar") & table.band.eq("full") & table.r.notna()]
    out = vimu.PRIVATE / "figures" / "task_waveforms"
    with plt.rc_context({"font.family": "Times New Roman", "font.size": 14, "axes.titlesize": 15,
                         "xtick.labelsize": 12, "ytick.labelsize": 12, "savefig.pad_inches": 0.08}):
        for task in style.TASK_ORDER:
            eligible = lumbar.loc[lumbar.task.eq(task)]
            if task == "walk" and walking_clip:
                eligible = eligible.loc[eligible.clip_id.eq(walking_clip)]
            if eligible.empty:
                raise ValueError(f"No eligible {style.TASK_LABEL[task]} example for {recommended}")
            nearest = (eligible.r - eligible.r.median()).abs().idxmin()
            row = eligible.loc[nearest]
            clip = vimu.load(row.clip_id)
            estimate = score.estimate(recommended, clip, row.clip_id)
            if estimate is None:
                raise FileNotFoundError(f"Missing {recommended} waveform for {row.clip_id}")
            for signal, hybrid in zip(vimu.SIGNALS, estimate):
                plot_task_signal(task, row.condition, signal, clip, hybrid, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recommended", nargs="?", default="hyb5", help="Recommended method's prediction folder")
    parser.add_argument("--task-examples", action="store_true", help="Plot the 15 sites for both signals and all five tasks")
    parser.add_argument("--walking-clip", help="Reuse a specific walking clip in the task examples")
    args = parser.parse_args()
    if args.task_examples:
        task_examples(args.recommended, args.walking_clip)
    else:
        spectra(args.recommended)
        example(args.recommended)
