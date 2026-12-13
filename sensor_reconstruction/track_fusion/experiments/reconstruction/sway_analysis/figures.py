"""Render the participant power spectra and known-motion response matrices."""

from paths import FIGURES, WORK
from conditions import FREQS, AMPS
import pickle
import numpy as np
import pandas as pd
import matplotlib as mpl

mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib import colors, font_manager

name = "Times New Roman"
for p in font_manager.findSystemFonts():
    if "times" in p.lower():
        font_manager.fontManager.addfont(p)
font = font_manager.findfont(name, fallback_to_default=False)
assert font_manager.FontProperties(fname=font).get_name() == name
mpl.rcParams.update(
    {
        "font.family": name,
        "font.size": 13,
        "axes.labelsize": 15,
        "axes.titlesize": 15,
        "text.color": "#172433",
        "axes.labelcolor": "#172433",
        "axes.edgecolor": "#54616c",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.035,
    }
)
print(font)


def spectrum():
    with (WORK / "standing/spectra.pkl").open("rb") as stream:
        clips = pickle.load(stream)
    ids = sorted(set(a for a, _, _ in clips))
    assert len(ids) == 34 and len(clips) == len(set((a, b) for a, b, _ in clips)) == 67
    spectra = np.stack(
        [np.mean([v for a, _, v in clips if a == s], axis=0) for s in ids]
    )
    freq = spectra[0, :, 0]
    np.testing.assert_allclose(spectra[:, :, 0], np.tile(freq, (34, 1)))
    draws = np.random.default_rng(20261211).integers(34, size=(2000, 34))
    values = spectra[:, :, 1:]
    for lo, hi in [(0.2, 0.5), (1.0, 2.0)]:
        mask = (freq.round(2) >= lo) & (freq.round(2) <= hi)
        power = values[:, mask].sum(1)
        ratio = power[:, :3] / power[:, 3:]
        print(
            lo,
            hi,
            "body, fixed, tilt",
            np.median(ratio, 0),
            np.percentile(np.median(ratio[draws], axis=1), [2.5, 97.5], axis=0),
        )
    fig, ax = plt.subplots(figsize=(8.45, 3.48))
    for i, label, color, marker, style in [
        (3, "Measured IMU (derived)", "#202733", "o", "-"),
        (0, "Body model (1)", "#c0562a", "s", "-"),
        (1, "Fixed-pose tracks (3)", "#1164a2", "^", "--"),
        (2, "Tilt input tracks (4)", "#13806e", "D", ":"),
    ]:
        med = np.median(values[:, :, i], axis=0)
        lo, hi = np.percentile(
            np.median(values[draws, :, i], axis=1), [2.5, 97.5], axis=0
        )
        ax.fill_between(freq, lo, hi, color=color, alpha=0.10, lw=0)
        ax.plot(
            freq,
            med,
            marker=marker,
            color=color,
            label=label,
            linestyle=style,
            lw=1.85,
            ms=5.2,
            markeredgecolor="white",
            markeredgewidth=0.6,
        )
    ax.set_yscale("log")
    ax.set_yticks(
        [0.001, 0.01, 0.1, 1, 10, 100], ["0.001", "0.01", "0.1", "1", "10", "100"]
    )
    ax.set_xticks(np.arange(0.2, 2.01, 0.2))
    ax.minorticks_off()
    ax.set_xlim(0.172, 2.03)
    ax.grid(axis="y", color="#dfe3e7", lw=0.65)
    ax.set(xlabel="Frequency (Hz)", ylabel="Displacement PSD (mm²/Hz)")
    ax.legend(
        loc="upper right",
        frameon=False,
        ncol=2,
        fontsize=12.7,
        handlelength=2,
        borderaxespad=0.25,
        handletextpad=0.45,
        columnspacing=1,
    )
    fig.savefig(FIGURES / "lumbar_spectrum.png")
    plt.close(fig)


def controlled():
    df = pd.read_json(WORK / "controlled.json")
    df = df[df.mm > 0]
    fig, axes = plt.subplots(
        4, 3, figsize=(9.4, 5.35), gridspec_kw={"wspace": 0.075, "hspace": 0.17}
    )
    metrics = [
        ("gain", "Amplitude\nratio", 1),
        ("phase", "Phase\n(°)", 0),
        ("residual", "Residual\nRMS (mm)", 0),
        ("acc", "Accel. RMSE\n(mm/s²)", 0),
    ]
    methods = [
        ("Body", "Body model (1)"),
        ("Fixed", "Fixed-pose tracks (3)"),
        ("Tilt", "Gravity from tilt (4)"),
    ]
    for i, (key, label, target) in enumerate(metrics):

        def matrix(method):
            return (
                df.query("method==@method")
                .pivot(index="mm", columns="hz", values=key)
                .loc[AMPS, FREQS]
                .to_numpy()
            )

        values = np.array([matrix(method) for method, _ in methods]) * (
            1000 if key == "acc" else 1
        )
        loss = np.abs(values - target)
        if key in ("acc", "residual", "phase"):
            loss = np.log1p(loss / np.median(loss))
        scale = colors.Normalize(0, loss.max())
        palette = colors.LinearSegmentedColormap.from_list(
            "error", ["#eff6f8", "#b6d6e4", "#679db9", "#235677"]
        )
        for j, (_, title) in enumerate(methods):
            ax = axes[i, j]
            ax.imshow(
                loss[j],
                norm=scale,
                cmap=palette,
                aspect="auto",
                interpolation="nearest",
            )
            if i == 0:
                ax.set_title(title, weight="bold", pad=6)
            ax.set_yticks(range(3), AMPS if j == 0 else [])
            ax.set_xticks(range(4), ["0.25", "0.5", "1", "1.5"] if i == 3 else [])
            if j == 0:
                ax.text(
                    -0.21,
                    0.5,
                    label,
                    ha="right",
                    va="center",
                    transform=ax.transAxes,
                    fontsize=14,
                )
            ax.tick_params(length=0)
            for sp in ax.spines.values():
                sp.set_visible(False)
            ax.set_xticks(np.arange(0.5, 3.5), minor=True)
            ax.set_yticks(np.arange(0.5, 2.5), minor=True)
            ax.grid(which="minor", color="white", linewidth=1.4)
            ax.tick_params(which="minor", length=0)
            for (y, x), v in np.ndenumerate(values[j]):
                fmt = ".1f" if key == "phase" else ".0f" if key == "acc" else ".2f"
                ax.text(
                    x,
                    y,
                    format(v, fmt).replace("-", "−"),
                    ha="center",
                    va="center",
                    fontsize=13.4,
                    color="white" if scale(loss[j, y, x]) > 0.73 else "#0c2335",
                )
    axes[-1, 1].set_xlabel("Frequency (Hz)")
    fig.savefig(FIGURES / "controlled_sway.png")
    plt.close(fig)


def example():
    from controlled import evaluate
    from conditions import CASES

    traces = {}
    (case,) = [case for case in CASES if case[1:] == (20, 0.5)]
    list(evaluate(*case, traces=traces))
    fig, axes = plt.subplots(
        2, 1, figsize=(8.55, 4.05), sharex=True, gridspec_kw={"hspace": 0.16}
    )
    for k, label, color, style in [
        ("Reference", "Reference", "#1d2130", "-"),
        ("Body", "Body (1)", "#c0562a", "-"),
        ("Fixed", "Tracks (3)", "#1164a2", "-"),
        ("Tilt", "Tilt (4)", "#13806e", "--"),
        ("Inverted", "Reversed tilt", "#743980", ":"),
    ]:
        t, x, force = traces[k]
        for j, ax in enumerate(axes):
            if j == 0 and k == "Inverted":
                continue
            ax.plot(
                t,
                (x, force)[j],
                color=color,
                ls=style,
                label=label,
                lw=2.5 if k == "Reference" else 1.7,
            )
    for ax in axes:
        ax.grid(axis="y", color="#dfe3e7", lw=0.7)
        ax.set_xlim(2, 10)
    axes[0].set_ylabel("Displacement\n(mm)")
    axes[1].set_ylabel("Specific force\n(m/s²)")
    axes[1].set_xlabel("Time (s)")
    handles, labels = axes[1].get_legend_handles_labels()
    axes[0].legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=5,
        frameon=False,
        handlelength=1.8,
        columnspacing=0.95,
        handletextpad=0.35,
        fontsize=12.7,
    )
    fig.savefig(FIGURES / "sway_direction.png")
    plt.close(fig)


if __name__ == "__main__":
    FIGURES.mkdir(parents=True, exist_ok=True)
    spectrum()
    controlled()
    example()
