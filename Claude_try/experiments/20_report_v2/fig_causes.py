"""Figures 11-14 (second round): what causes each weakness. Reads aggregate tables only (and the per-recording offsets)."""
import os
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "09_report"))
import style

ROOT = Path(os.environ["CLAUDE_TRY"])
T, F = ROOT / "tables", ROOT / "figures"
PRIVATE = Path(os.environ["CLAUDE_TRY_PRIVATE"])
style.setup()
note = lambda fig, text, y=-0.02: fig.text(0.01, y, text, fontsize=7.5, color=style.MUTED, va="top")
title = lambda fig, text: fig.suptitle(text, x=0.01, y=1.0, ha="left", fontsize=11, fontweight="bold")

# ---- Figure 11: the fast band. Controlled test, measurement, and the clock offset
g = pd.read_csv(T / "12_frequency/g_sampling_noise_lag.csv")
g = g[g.task.eq("walk")].pivot_table(index="variant", columns="band", values="r")
order = [("rate30", "30 frames/s,\nperfect"), ("rate10", "10 frames/s,\nperfect"), ("noise1mm", "30 frames/s,\n1 mm noise"), ("noise3mm", "30 frames/s,\n3 mm noise"),
         ("lag20ms", "clock offset\n20 ms"), ("lag40ms", "clock offset\n40 ms"), ("lag60ms", "clock offset\n60 ms")]
fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.9), gridspec_kw=dict(width_ratios=[1.45, 1, 0.9]))
ax = axes[0]
x = np.arange(len(order))
for k, (band, label) in enumerate((("3-4.5", "3–4.5 Hz"), ("4.5-6", "4.5–6 Hz"))):
    bars = ax.bar(x + (k - 0.5) * 0.38, [g.loc[v, band] for v, _ in order], 0.36, color=style.BLUES[k + 2], label=label, edgecolor="white", linewidth=1)
    style.bar_labels(ax, bars, size=6.5)
ax.axhline(0, color=style.MUTED, lw=0.6)
ax.set_xticks(x, [n for _, n in order], fontsize=6.8)
ax.set_ylim(-0.45, 1.12)
ax.grid(axis="x", visible=False)
ax.set_ylabel("Accelerometer correlation with worn sensor")
ax.set_title("A known motion filmed under one handicap at a time")
ax.legend(ncol=2, loc="lower left", fontsize=8)
d = pd.read_csv(T / "12_frequency/d_lag_highfreq.csv")
d = d[d.task.eq("walk")]
a = pd.read_csv(T / "13_translation/a_image_vertical_by_group.csv")
a = a[a.task.eq("walk") & a.group.eq("trunk")].set_index("band")
bands = ["0.5-1.5", "1.5-3", "3-4.5", "4.5-6"]
ax = axes[1]
lines = [("body", "r_raw", "Body model", style.NEUTRAL, "-"), ("body", "r_cross_half_lag", "Body model, offset removed", style.MUTED, "-"),
         ("tracks", "r_raw", "30 Hz tracks", style.SERIES[0], (0, (4, 2))), ("tracks", "r_cross_half_lag", "30 Hz tracks, offset removed", style.SERIES[0], "-")]
for source, col, label, color, ls in lines:
    v = d[d.source.eq(source)].set_index("band")[col].reindex(bands)
    ax.plot(range(4), v, color=color, ls=ls, lw=2, marker="o", ms=4, label=label)
    ax.text(3.08, v.iloc[-1], f"{v.iloc[-1]:.2f}", fontsize=7, va="center", color=color)
ax.plot(range(4), a.r_at10.reindex(bands), color=style.SERIES[1], lw=1.6, marker="s", ms=3.5, ls=(0, (1, 1.5)), label="10 Hz tracks (report)")
ax.set_xticks(range(4), ["0.5–1.5", "1.5–3", "3–4.5", "4.5–6"])
ax.set_xlim(-0.2, 3.5)
ax.set_ylim(0, 1)
ax.set_xlabel("Frequency band (Hz)")
ax.set_title("Measured: vertical trunk acceleration, walking")
ax.legend(fontsize=7, loc="lower left")
s = pd.read_csv(PRIVATE / "sync_table.csv").drop_duplicates(["subject", "task", "condition"])
s = s[s.lag_ms.notna() & s.peak_r.ge(0.3) & s.lag_ms.abs().le(200)]
ax = axes[2]
ax.hist(s.lag_ms, bins=np.arange(-200, 201, 20), color=style.SERIES[0], edgecolor="white", linewidth=0.8)
ax.axvline(0, color=style.MUTED, lw=0.8)
ax.set_xlabel("Clock offset of a recording (ms)")
ax.set_ylabel("Recordings")
ax.set_title("Offset between video and worn sensors")
ax.grid(axis="x", visible=False)
ax.text(0.98, 0.97, f"{len(s)} recordings\nmedian size {s.lag_ms.abs().median():.0f} ms\nbetween clips of one\nrecording: SD 2.6 ms", transform=ax.transAxes,
        ha="right", va="top", fontsize=7.5, color=style.MUTED)
title(fig, "Above 3 Hz: frame rate and filtering are not the limit; position noise and a clock offset are")
note(fig, "Left: worn-sensor motion re-sampled and passed through the study's own simulation path (experiment 12g). Middle: experiments 12d and 13a, mean over people; the offset is\n"
          "estimated on the other half of each clip. The 10 Hz line is from the clips where every source exists. Right: one offset per recording (experiment 12e).")
fig.tight_layout(rect=(0, 0, 1, 0.94))
style.save(fig, F / "fig11_fast_band_causes.png")

# ---- Figure 12: which axis holds the translation error, and the single-camera ceiling
o = pd.read_csv(T / "14_ceiling/a_axis_oracle_by_group.csv")
o = o[o.task.eq("walk") & o.band.eq("full")]
ladder = [("video", "Body-model translation", style.SERIES[0]), ("vertical", "+ worn vertical", style.NEUTRAL), ("lateral", "+ worn lateral (in image)", style.NEUTRAL),
          ("depth", "+ worn depth (along view)", style.NEUTRAL), ("image plane", "Perfect image plane,\nbody-model depth", style.NEUTRAL),
          ("image plane, no fast depth", "Perfect image plane,\nno depth above 1 Hz", style.SERIES[2]), ("lateral+depth", "+ worn lateral and depth", style.NEUTRAL)]
fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.0), gridspec_kw=dict(width_ratios=[1, 1, 1.05]))
for ax, (group, name) in zip(axes[:2], (("trunk", "Trunk and head"), ("leg", "Thighs and shanks"))):
    v = o[o.group.eq(group)].set_index("oracle").r
    y = np.arange(len(ladder))[::-1]
    bars = ax.barh(y, [v[k] for k, _, _ in ladder], 0.62, color=[c for _, _, c in ladder])
    for yy, (k, _, _) in zip(y, ladder):
        ax.text(v[k] + 0.012, yy, f"{v[k]:.2f}", va="center", fontsize=7.5)
    ax.set_yticks(y, [n for _, n, _ in ladder] if group == "trunk" else [""] * len(ladder), fontsize=8)
    ax.set_xlim(0, 1.02)
    ax.grid(axis="y", visible=False)
    ax.set_title(name)
    ax.set_xlabel("Accelerometer correlation with worn, 0.1–6 Hz")
amp = pd.read_csv(T / "14_ceiling/a_axis_amplitude_by_group.csv")
amp = amp[amp.task.eq("walk") & amp.group.eq("trunk")].set_index("band")
ax = axes[2]
cols = [("worn_vertical", "Worn,\nvertical", style.INK), ("virt_vertical", "Body model,\nvertical", style.SERIES[0]), ("worn_horizontal", "Worn,\nhorizontal", style.INK),
        ("virt_lateral", "Body model,\nlateral", style.SERIES[0]), ("virt_depth", "Body model,\ndepth", style.SERIES[1])]
x = np.arange(len(cols))
for k, (band, label) in enumerate((("1-3", "1–3 Hz"), ("3-6", "3–6 Hz"))):
    bars = ax.bar(x + (k - 0.5) * 0.38, [amp.loc[band, c] for c, _, _ in cols], 0.36, color=style.BLUES[k + 1], label=label, edgecolor="white", linewidth=1)
    style.bar_labels(ax, bars, dy=0.03, size=6.5)
ax.set_xticks(x, [n for _, n, _ in cols], fontsize=7.5)
ax.set_ylabel("Translational acceleration (m/s², RMS per axis)")
ax.set_title("Trunk, walking: size along each axis")
ax.grid(axis="x", visible=False)
ax.legend(fontsize=8)
title(fig, "Walking: the depth axis is noise several times the true motion; the image plane alone could give r ≈ 0.85 at the trunk")
note(fig, "Worn orientation is used throughout, so only translation differs (experiment 14a). Grey bars swap in one worn component; green is what a perfect tracker in the one camera could reach.\n"
          "Mean over people of each person's median clip, 35 evaluation people.")
fig.tight_layout(rect=(0, 0, 1, 0.94))
style.save(fig, F / "fig12_axis_ceiling.png")

# ---- Figure 13: standing sway
w = pd.read_csv(T / "15_sway/a_worn_composition_by_site.csv", index_col=0)
fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.8))
ax = axes[0]
bands = ["0.1-0.5", "0.5-1", "1-2", "2-3", "3-6"]
v = [w.loc["lumbar", f"rms_quiet_{b}"] * 1000 for b in bands]
share = [w.loc["lumbar", f"gravity_share_{b}"] if f"gravity_share_{b}" in w.columns else np.nan for b in bands]
bars = ax.bar(range(5), v, 0.6, color=style.BLUES[2])
style.bar_labels(ax, bars, fmt="{:.0f}", dy=0.5)
ax.set_xticks(range(5), ["0.1–0.5", "0.5–1", "1–2", "2–3", "3–6"])
ax.set_xlabel("Frequency band (Hz)")
ax.set_ylabel("Worn lumbar accelerometer (mm/s², quiet standing)")
ax.set_title("How small the signal is")
ax.grid(axis="x", visible=False)
ax.text(0.98, 0.95, "tilt (gravity) carries\n70% at 0.1–0.5 Hz,\n27% at 0.5–1 Hz,\n12% at 1–2 Hz", transform=ax.transAxes, ha="right", va="top", fontsize=7.5, color=style.MUTED)
src = pd.read_csv(T / "15_sway/a_sources_by_group_explore.csv")
src = src[src.signal.eq("acc") & src.part.eq("quiet") & src.group.eq("trunk")]
ax = axes[1]
bb = ["0.1-0.5", "0.5-1", "1-2", "2-3"]
for method, label, color, ls in (("rout", "Report's export (10 Hz tracks)", style.SERIES[1], "-"), ("lk30_full", "30 Hz full-resolution tracks", style.SERIES[0], "-"),
                                  ("body", "Body model", style.NEUTRAL, "-")):
    vv = src[src.method.eq(method)].set_index("band").r.reindex(bb)
    ax.plot(range(4), vv, color=color, lw=2, marker="o", ms=4, label=label, ls=ls)
    ax.text(3.08, vv.iloc[-1], f"{vv.iloc[-1]:.2f}", fontsize=7, va="center", color=color)
ax.set_xticks(range(4), ["0.1–0.5", "0.5–1", "1–2", "2–3"])
ax.set_xlim(-0.2, 3.45)
ax.set_ylim(0, 0.8)
ax.set_xlabel("Frequency band (Hz)")
ax.set_ylabel("Accelerometer correlation with worn")
ax.set_title("Trunk sites, quiet standing, by band")
ax.legend(fontsize=7.5, loc="upper right")
sp = pd.read_csv(T / "15_sway/d_slow_part.csv", index_col=0)
ax = axes[2]
names = [("routed, as exported", "Report's export"), ("dynamic part only", "Same, part\nabove 0.1 Hz"), ("assembled (first round)", "As assembled\nin round one")]
x = np.arange(len(names))
for k, (col, label) in enumerate((("full", "Waveform r, 0.1–6 Hz"), ("rank_agreement_eyes_open", "Ranking of sway size, eyes open"), ("rank_agreement_eyes_closed", "Ranking of sway size, eyes closed"))):
    bars = ax.bar(x + (k - 1) * 0.27, [sp.loc[n, col] for n, _ in names], 0.25, color=style.SERIES[k], label=label, edgecolor="white", linewidth=1)
    style.bar_labels(ax, bars, size=6.5)
ax.set_xticks(x, [n for _, n in names], fontsize=8)
ax.set_ylim(0, 0.95)
ax.grid(axis="x", visible=False)
ax.set_title("Round one added the body model's drift")
ax.legend(fontsize=7, loc="upper right")
title(fig, "Standing: a sub-millimetre signal; 30 Hz full-resolution tracks recover 0.5–3 Hz; body-model drift below 0.1 Hz must be kept out")
note(fig, "Left: worn lumbar sensor, 35 evaluation people (experiment 15a). Middle: explore and development people, first 5 s and last 2 s of each clip left out; pendulum signals, no fitted gain.\n"
          "Right: lumbar, explore people (experiment 15d); ranking = Spearman across people of the horizontal SD after the extractor's 3.5 Hz low-pass.")
fig.tight_layout(rect=(0, 0, 1, 0.94))
style.save(fig, F / "fig13_standing_sway.png")

# ---- Figure 14: ICC = Pearson x C_b
dec = pd.read_csv(T / "16_icc_pearson/a_decomposition_by_task.csv")
dec = dec[dec.task.eq("sway") & ~dec.quiet]
methods = [("body", "Body model"), ("rout", "Routed export"), ("r_mount_eq2", "Calibration only"), ("hyb5", "Hybrid (round one)")]
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
for ax, (role, name) in zip(axes, (("confirm", "12 confirmation people"), ("explore", "23 explore people"))):
    t = dec[dec.role.eq(role)].set_index("method")
    x = np.arange(len(methods))
    series = [("pearson", "Pearson r", style.SERIES[0]), ("spearman", "Spearman (ranks)", style.BLUES[1]), ("c_b", "C_b: same mean and spread", style.SERIES[3]), ("icc", "ICC(A,1)", style.SERIES[2])]
    for k, (col, label, color) in enumerate(series):
        bars = ax.bar(x + (k - 1.5) * 0.2, [t.loc[m, col] for m, _ in methods], 0.19, color=color, label=label, edgecolor="white", linewidth=0.8)
        style.bar_labels(ax, bars, size=6.2)
    lo = [t.loc[m, "pearson_loo_min"] for m, _ in methods]
    ax.scatter(x - 0.3, lo, marker="v", s=18, color=style.INK, zorder=3, label="Pearson r without its most influential person")
    ax.set_xticks(x, [n for _, n in methods])
    ax.axhline(0, color=style.MUTED, lw=0.6)
    ax.set_ylim(-0.1, 1.0)
    ax.grid(axis="x", visible=False)
    ax.set_title(name)
axes[0].set_ylabel("Median over 330 descriptors, standing")
axes[1].legend(fontsize=7, loc="upper right")
title(fig, "Standing sway: ICC ≈ Pearson × C_b. Calibration raises C_b; the body model's Pearson of 0.82 is one person")
note(fig, "Descriptors: eleven per site and signal (experiment 16a). C_b is 1 when virtual and worn values have the same mean and the same spread across people.\n"
          "Triangles: median over descriptors of the lowest Pearson r after leaving one person out.")
fig.tight_layout(rect=(0, 0, 1, 0.94))
style.save(fig, F / "fig14_icc_pearson_decomposition.png")
