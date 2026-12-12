#!/usr/bin/env python3
"""Overlay saved comparison phases and events on original native IMU signals."""

import argparse
from collections import defaultdict
from html import escape
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

if __package__:
    from .algorithms import runs
    from .data import read_trial
    from .published import sha256
else:
    from algorithms import runs
    from data import read_trial
    from published import sha256


METHOD_NAMES = {"romijnders_2021_shank_adaptation": "Romijnders 2021\nshank adaptation", "custom_foot_threshold_baseline": "Custom foot\nthreshold baseline", "romijnders_2022_tcn": "Romijnders 2022\nauthor TCN", "voisard_2024_author_ipol": "Voisard\nauthor MP-DTW", "declared_multisensor_composite": "Baseline\nmultisensor TUG", "rashid_2025_adaptive_adaptation": "Rashid 2025\npartial adaptation", "lumbar_thigh_transition_adaptation": "Baseline\nlumbar + thighs", "pham_2017_heading_adaptation": "Pham 2017\nheading adaptation", "recorded_condition_standing_window_qc": "Baseline\nstanding window QC"}
PHASE_COLORS = {"seated": "#777f99", "rising": "#e79b30", "standing": "#72aa94", "lowering": "#aa77b5", "standing_before": "#8ab5a4", "standing_after": "#a5c9b8", "gait_start": "#e4ba52", "gait_stop": "#dc9e7e", "straight_walking": "#61a5cd", "pause": "#bababa", "180_turn": "#ca6a6a", "other_turn": "#b6856a", "right_turn": "#d77a63", "left_turn": "#8b7bb3", "turn": "#ca6a6a", "no_turn": "#d9e3ef", "inter_turn_transition": "#bbb3a0", "chair_rise": "#e79b30", "outward_walk": "#61a5cd", "return_walk": "#65b6b0", "chair_turn_and_sit": "#aa77b5", "chair_turn": "#bb84a7", "walking_unassigned": "#94a6bb", "stance": "#52b4a5", "swing": "#efb457", "hs_to_to": "#7196d4", "to_to_hs": "#c79acb", "standing_eyes_open": "#72aa94", "standing_eyes_closed": "#729fca", "standing_condition_unknown": "#a7aa9b"}
EVENT_STYLES = {"IC": ("#167264", "-"), "TC": ("#b46a0a", "--"), "HS": ("#315db0", "-"), "TO": ("#9358a0", "--"), "gait_start": ("#167264", "-"), "gait_stop": ("#b46a0a", "--"), "turn_start": ("#b64040", "-"), "turn_end": ("#b64040", "--"), "rising_start": ("#b46a0a", "-"), "rising_end": ("#b46a0a", "--"), "lowering_start": ("#9358a0", "-"), "lowering_end": ("#9358a0", "--")}
PHASE_NAMES = {"hs_to_to": "HS to TO", "to_to_hs": "TO to HS"}


def raw_trace(trial, sid, name, column, unwrap=False):
    sensor = trial["sensors"].get(sid)
    if sensor is None or name not in sensor["values"]:
        return np.full(len(trial["t"]), np.nan)
    data = sensor["values"][name]
    values = np.linalg.norm(data, axis=1) if column is None else data[:, column].copy()
    if name == "Gyroscope":
        values = np.degrees(values)
    valid = trial["valid"] & sensor["valid"] & np.isfinite(values)
    valid &= ~np.r_[False, np.diff(trial["t"]) > 1.5 / trial["fs"]]
    values[~valid] = np.nan
    if unwrap:
        for a, b in runs(valid):
            values[a:b] = np.degrees(np.unwrap(np.radians(values[a:b])))
    return values


def signal_panels(trial, lane):
    pitch = ("Lumbar pitch · sensor 6360", "Angle (degrees)", [("6360", "Angles", 0, "pitch", False)])
    heading = ("Lumbar heading · sensor 6360", "Unwrapped heading (degrees)", [("6360", "Angles", 2, "heading", True)])
    yaw_rate = ("Lumbar gyroscope Z · sensor 6360", "Angular velocity (degrees/s)", [("6360", "Gyroscope", 2, "yaw axis", False)])
    acc = ("Lumbar acceleration · sensor 6360", "Magnitude (m/s²)", [("6360", "Accelerometer", None, "acceleration magnitude", False)])
    thighs = ("Thigh inclination relative to quiet posture", "Angle (degrees)", [("6306", "Angles", 3, "left thigh 6306", False), ("6307", "Angles", 3, "right thigh 6307", False)])
    if lane in ("left", "right"):
        shank, foot = ("7450", "7469") if lane == "left" else ("7464", "7452")
        panels = [(f"Original {lane} shank gyroscope Y · {shank}", "Angular velocity (degrees/s)", [(shank, "Gyroscope", 1, "shank Y", False)]), (f"Original {lane} foot gyroscope Y · {foot}", "Angular velocity (degrees/s)", [(foot, "Gyroscope", 1, "foot Y", False)])]
    elif trial["task"] == "sway":
        panels = [("Lumbar gyroscope · sensor 6360", "Angular velocity (degrees/s)", [("6360", "Gyroscope", axis, name, False) for axis, name in enumerate(("X", "Y", "Z"))]), acc]
    elif lane == "posture" or trial["task"] == "sit_to_stand":
        panels = [pitch, thighs]
    elif lane == "task" and trial["task"] == "tug":
        panels = [pitch, yaw_rate, acc]
    elif lane == "task" and trial["task"] == "walk":
        shanks = ("Original shank gyroscope Y", "Angular velocity (degrees/s)", [("7450", "Gyroscope", 1, "left shank 7450", False), ("7464", "Gyroscope", 1, "right shank 7464", False)])
        panels = [shanks, yaw_rate]
    else:
        panels = [heading, yaw_rate]
    return [(title, unit, [(label, raw_trace(trial, sid, name, column, unwrap)) for sid, name, column, label, unwrap in specs]) for title, unit, specs in panels]


def draw_comparison(trial, trial_id, methods, lane, panels, start, end):
    fig, axes = plt.subplots(len(methods), len(panels), figsize=(8 * len(panels), 2.7 * len(methods) + 2.1), sharex=True, sharey="col", squeeze=False)
    selected = (trial["t"] >= start) & (trial["t"] <= end)
    phases = {item["phase"] for method, bundle in methods for item in bundle["lanes"][lane]["phases"] if item["start_s"] < end and item["end_s"] > start}
    event_types = {item["event"] for method, bundle in methods for item in bundle["lanes"][lane]["events"] if start <= item["time_s"] < end}
    for row, (method, bundle) in enumerate(methods):
        output = bundle["lanes"][lane]
        label = METHOD_NAMES.get(method, method.replace("_", " "))
        if output.get("scoring_blocker") == "input_frame_unverified":
            label += "\naxes unverified"
        axes[row, 0].text(-0.17, 0.5, label, transform=axes[row, 0].transAxes, va="center", ha="right", fontsize=10)
        for column, (title, unit, curves) in enumerate(panels):
            ax = axes[row, column]
            ax.set_facecolor("#f0f0f0")
            for item in output["phases"]:
                a, b = max(start, item["start_s"]), min(end, item["end_s"])
                if b > a:
                    ax.axvspan(a, b, facecolor=PHASE_COLORS[item["phase"]], alpha=0.36, linewidth=0, zorder=1)
            for index, (name, values) in enumerate(curves):
                ax.plot(trial["t"][selected], values[selected], color=("#202d3b", "#405fd0", "#a13c29")[index], linewidth=0.7, label=name, zorder=3)
            for name in sorted(event_types):
                times = [item["time_s"] for item in output["events"] if item["event"] == name and start <= item["time_s"] < end]
                color, style = EVENT_STYLES[name]
                ax.vlines(times, 0, 1, transform=ax.get_xaxis_transform(), color=color, linestyles=style, linewidth=0.8, alpha=0.75, zorder=2)
            ax.set_ylabel(unit, fontsize=9)
            ax.grid(alpha=0.18)
            ax.legend(loc="upper right", fontsize=8)
            ax.set_xlim(start, end)
            if row == 0:
                ax.set_title(title, fontsize=11, pad=10)
            if row == len(methods) - 1:
                ax.set_xlabel("Seconds from cleaned task start")
    phase_handles = [Patch(facecolor=PHASE_COLORS[name], alpha=0.55, label=PHASE_NAMES.get(name, name.replace("_", " "))) for name in PHASE_COLORS if name in phases]
    handles = phase_handles + [Patch(facecolor="#f0f0f0", edgecolor="#bbbbbb", label="no phase label")]
    handles.extend(Line2D([0], [0], color=EVENT_STYLES[name][0], linestyle=EVENT_STYLES[name][1], label=name.replace("_", " ")) for name in sorted(event_types))
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.53, 0.035), ncol=min(6, len(handles)), fontsize=9, frameon=False)
    fig.suptitle(f"{trial_id}\n{trial['task'].replace('_', ' ')} · {lane} phases · {start:.2f}–{end:.2f} seconds", fontsize=14, y=0.985)
    fig.text(0.53, 0.012, "Original corrected native signals, without additional filtering · saved automatic predictions · HS/TO remain distinct from IC/TC", ha="center", fontsize=8, color="#555555")
    legend_rows = int(np.ceil(len(handles) / 6))
    bottom = (0.85 + 0.25 * legend_rows) / fig.get_figheight()
    fig.subplots_adjust(left=0.18, right=0.98, top=1 - 0.95 / fig.get_figheight(), bottom=bottom, hspace=0.28, wspace=0.20)
    return fig


def write_index(output, entries):
    body = []
    for entry in entries:
        trial_id = escape(entry["trial_id"])
        body.append(f"<section><h2>{trial_id}</h2><p>{escape(entry['condition'])} · {entry['method_count']} saved methods</p>")
        for plot in entry["plots"]:
            png, pdf = escape(plot["png"]), escape(plot["pdf"])
            body.append(f"<article><h3>{escape(plot['lane'])} phases</h3><p><a href='{png}'>Open overview PNG</a> · <a href='{pdf}'>Open PDF ({plot['pages']} pages)</a></p><a href='{png}'><img loading='lazy' src='{png}' alt='{trial_id}: {escape(plot['lane'])}'></a>")
            if plot.get("zoom_png"):
                zoom = escape(plot["zoom_png"])
                window = plot.get("window_s", 12)
                body.append(f"<p><a href='{zoom}'>Open first {window:g}-second detail</a>. The PDF includes consecutive detail windows across the entire recording.</p><a href='{zoom}'><img loading='lazy' src='{zoom}' alt='Walking detail'></a>")
            body.append("</article>")
        body.append("</section>")
    intro = "Each row shows one saved method. Each column uses the same original native signal across methods. Colors show phases; vertical lines show events; gray areas have no phase label. Walking PDFs include every consecutive detail window. These are prediction comparisons; independent video reference labels are still required to determine accuracy. TCN and Voisard retain their saved unverified-axis status."
    style = "body{font:16px system-ui,sans-serif;max-width:1500px;margin:32px auto;padding:0 24px;color:#203040;background:#fafafa}p{line-height:1.6}section{margin:36px 0}article{background:white;padding:18px;margin:20px 0;border:1px solid #ddd;border-radius:8px}img{width:100%;height:auto}a{color:#245bb2}h1,h2,h3{line-height:1.3}"
    html = f"<!doctype html><html lang='en'><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'><title>Movement phase comparison</title><style>{style}</style><h1>Saved movement phases on original IMU signals</h1><p>{intro}</p>{''.join(body)}</html>"
    (output / "index.html").write_text(html)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="Existing compare.py run; detector predictions are reused")
    parser.add_argument("--output", type=Path, help="New output folder; default <run>/plots")
    parser.add_argument("--subjects", nargs="+")
    parser.add_argument("--window-s", type=float, default=12, help="Consecutive walking detail windows in each gait PDF")
    args = parser.parse_args(argv)
    if not np.isfinite(args.window_s) or args.window_s <= 0:
        parser.error("--window-s must be finite and positive")
    plan = json.loads((args.run / "plan.json").read_text())
    manifest = json.loads((args.run / "run.json").read_text())
    if sha256(args.run / "plan.json") != manifest["plan_sha256"]:
        raise ValueError("Saved plan differs from the plan used for method execution")
    selected = {f"Sub{int(name.removeprefix('Sub')):03d}" for name in args.subjects} if args.subjects else set(plan["participants"])
    rows = defaultdict(list)
    for row in manifest["trials"]:
        if row["subject"] in selected and "output" in row:
            bundle = json.loads((args.run / row["output"] / "comparison.json").read_text())
            rows[row["trial_id"]].append((row["method"], bundle))
    if not rows:
        raise ValueError("No saved predictions match the requested subjects")
    output = args.output or args.run / "plots"
    output.mkdir(parents=True, exist_ok=False)
    entries = []
    for entry in plan["trials"]:
        trial_id = entry["trial_id"]
        if trial_id not in rows:
            continue
        if sha256(entry["path"]) != entry["source_sha256"]:
            raise ValueError(f"Original IMU input changed since the saved comparison: {trial_id}")
        trial = read_trial(entry["path"])
        target = output / trial_id
        target.mkdir()
        start, end = float(trial["t"][0]), float(trial["t"][-1] + 1 / trial["fs"])
        item = dict(trial_id=trial_id, task=trial["task"], condition=trial["condition"], source=str(trial["path"]), source_sha256=entry["source_sha256"], method_count=len(rows[trial_id]), plots=[])
        lanes = set().union(*(bundle["lanes"] for method, bundle in rows[trial_id]))
        for lane in ("task", "posture", "turns", "left", "right"):
            if lane not in lanes:
                continue
            methods = [(method, bundle) for method, bundle in rows[trial_id] if lane in bundle["lanes"]]
            panels = signal_panels(trial, lane)
            png, pdf = target / f"{lane}_overview.png", target / f"{lane}_comparison.pdf"
            fig = draw_comparison(trial, trial_id, methods, lane, panels, start, end)
            fig.savefig(png, dpi=150)
            plot = dict(lane=lane, methods=[method for method, bundle in methods], png=str(png.relative_to(output)), pdf=str(pdf.relative_to(output)), pages=1)
            with PdfPages(pdf) as document:
                document.savefig(fig, dpi=100)
                plt.close(fig)
                if trial["task"] == "walk" and lane in ("left", "right"):
                    for index, a in enumerate(np.arange(start, end, args.window_s)):
                        b = min(end, a + args.window_s)
                        fig = draw_comparison(trial, trial_id, methods, lane, panels, float(a), float(b))
                        document.savefig(fig, dpi=100)
                        plot["pages"] += 1
                        if index == 0:
                            zoom = target / f"{lane}_detail.png"
                            fig.savefig(zoom, dpi=150)
                            plot["zoom_png"] = str(zoom.relative_to(output))
                            plot["window_s"] = args.window_s
                        plt.close(fig)
            item["plots"].append(plot)
            print(f"{trial_id} {lane}: {len(methods)} methods, {plot['pages']} PDF pages", flush=True)
        entries.append(item)
    result = dict(run=str(args.run.resolve()), run_sha256=sha256(args.run / "run.json"), window_s=args.window_s, signal_processing="Original corrected native signals; gyro units converted to degrees/s; heading unwrapped within valid blocks; no additional filtering", prediction_source="comparison.json exact clean-clock phase boundaries and event times", trials=entries)
    (output / "manifest.json").write_text(json.dumps(result, indent=2) + "\n")
    write_index(output, entries)
    print(f"Plot index: {output / 'index.html'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
