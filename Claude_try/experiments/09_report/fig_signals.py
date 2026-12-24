"""Figures 8-9: spectra of worn and virtual signals, and one representative walking clip.

Uses explore people only (out-of-fold predictions). The example clip is not hand-picked: it is the walking clip whose
lumbar accelerometer correlation for the recommended method is closest to the median over all explore walking clips.
"""
import os
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import welch

import dataset
import score
import splits
import style
import vimu

ROOT = Path(os.environ["CLAUDE_TRY"])
RECOMMENDED = sys.argv[1] if len(sys.argv) > 1 else "hyb5"
F = ROOT / "figures"
style.setup()
SOURCES = [("worn", "Worn sensor", style.INK, 1.8), ("body", "Body model (report)", style.NEUTRAL, 1.4),
           ("r_mount_eq2", "Calibration only", style.SERIES[1], 1.4), (RECOMMENDED, "Hybrid (recommended)", style.SERIES[0], 1.8)]
SITES = [("lumbar", 0), ("wrist_R", 12), ("shank_L", 5), ("foot_L", 7)]
SITE_LABEL = {"lumbar": "Lumbar", "wrist_R": "Right wrist", "shank_L": "Left shank", "foot_L": "Left foot"}


def signals(name, d, clip):
    if name == "worn":
        return clip["real_acc"].astype(float), clip["real_gyr"].astype(float)
    return score.estimate(name, clip, d["clip_id"])


def spectra():
    data = [d for d in dataset.load() if d["subject"] in splits.people()["explore"] and d["task"] == "walk" and len(d["y_dyn"]) >= 640]
    rows = []
    for d in data:
        clip = vimu.load(d["clip_id"])
        for name, *_ in SOURCES:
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
            for name, label, color, lw in SOURCES:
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


def example():
    table = score.score(RECOMMENDED, ("explore",))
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
        for name, label, color, lw in SOURCES[1:]:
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


if __name__ == "__main__":
    spectra()
    example()
