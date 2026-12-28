"""Body refinement, tracker bench measurements and standing correction."""
import numpy as np

from features_panel import FEATURES, STANDING, VARIANTS
from labels import CONDITION, FEATURE, METHOD, METRIC, MODEL, TASK
from layout import (PAPER, SUPP, Scale, ci, fmt, indexed, interval, read, table)
from waveforms import dumbbells

BODY = SUPP / "03_body_refinement"
TRACK = SUPP / "04_tracking"
TRACKER = {"lk": "Lucas–Kanade", "cow": "CoWTracker2", "cow_lk": "CoWTracker2 + Lucas–Kanade",
           "co": "CoTracker3", "all": "AllTracker"}
BANDS = {"0.1-1 Hz": "0.1–1 Hz", "1-3 Hz": "1–3 Hz", "3-6 Hz": "3–6 Hz"}


def refinement():
    for code, metric in METRIC.items():
        rows = []
        for panel in ("all", "all_round2"):
            data = indexed(panel + "_groups", "group", "method").loc["all"]
            diffs = indexed(panel + "_contrasts", "group", "measure", "candidate", "comparator")
            for comp in ("gv", "htdref", "rout", "round2"):
                if comp not in data.index:
                    continue
                d = ci(diffs.loc["all", code, MODEL, comp])
                rows.append([int(data.loc[comp].entries) if comp == "gv" else "", METHOD[comp],
                             fmt(data.loc[comp, code]), fmt(data.loc[MODEL, code]), d, interval(d, signed=True)])
        table(FEATURES / f"matched_models_{code}",
              ["Features", "Reference method", "Reference", "HTD-Refine +\nsway correction", "", ""],
              rows, spans=[(2, 4, "Mean " + metric), (4, 6, "Change from reference [95% CI]")],
              left=(0, 1), group_col=0, breaks=[3], plots={4: Scale((-.1, 0, .1, .2, .3), 185)})

    # Compare the unmodified refined body before applying any sway correction.
    settings = {
        "acc": ("Trunk and head acceleration r, 1–3 Hz", (-.1, 0, .1, .2, .3, .4)),
        "gyr": ("Trunk and head angular velocity r, 1–3 Hz", (-.025, 0, .025, .05, .075, .1)),
        "rho": ("Moving tasks, mean Spearman ρ", (-.1, -.05, 0, .05, .1)),
    }
    for key, (title, ticks) in settings.items():
        feature = key == "rho"
        rows = []
        for panel, clips in [("htd", 222), ("all", 969)]:
            if feature:
                vals = indexed(panel + "_groups", "group", "method").loc["moving"]
                delta = indexed(panel + "_contrasts", "group", "measure", "candidate", "comparator")
                delta = delta.loc["moving", "rho", "htdref"]
            else:
                vals = indexed(panel + "_waves", "signal", "region", "band", "method").loc[key, "trunk", "mid"]
                delta = indexed(panel + "_waves_contrasts", "signal", "region", "band",
                                "candidate", "comparator").loc[key, "trunk", "mid", "htdref"]
            for m in ("gv", "matched"):
                d = ci(delta.loc[m])
                col = "rho" if feature else "r"
                rows.append([clips if m == "gv" else "", int(vals.loc[m, "entries" if feature else "people"]),
                             METHOD[m], fmt(vals.loc[m, col]), fmt(vals.loc["htdref", col]), d,
                             interval(d, signed=True)])
        table(BODY / f"htd_refine_{key}", ["Clips", "Features" if feature else "n", "Reference method",
              "Reference", "HTD-Refine", "", ""], rows, breaks=[2], left=(0, 2), group_col=0,
              spans=[(3, 5, title), (5, 7, "Change from reference [95% CI]")], plots={5: Scale(ticks, 205)})

    data = read("htd_jerk_depth")
    for name, title, cols in [
        ("joint_jerk", "RMS joint jerk (m/s³)", ["body", "smooth", "htd"]),
        ("depth", "Depth acceleration ratio, virtual / worn (1–6 Hz)",
         ["depth_gv", "depth_matched", "depth_htdref"]),
    ]:
        rows = [[r.cohort.capitalize(), r.clips, *[fmt(getattr(r, c), 2) for c in cols]]
                for r in data.itertuples()]
        table(BODY / f"table_{name}", ["Sample", "Clips", "GVHMR", "Smoothed GVHMR", "HTD-Refine"],
              rows, spans=[(2, 5, title)], row=25)
    table(BODY / "table_smoothing_control", ["Sample", "Clips", "Cutoff (Hz)", "Jerk within 1% of HTD-Refine"],
          [[r.cohort.capitalize(), r.clips, fmt(r.cutoff, 2), fmt(100*r.matched_ok, 1) + "%"]
           for r in data.itertuples()])
    # Only the exclusion breakdown is reported in prose rather than an aggregate CSV.
    # See 12_followup/README.md, section 2. The 968 scored clips are a subset of the 969.
    kept = int(data.set_index("cohort").loc["evaluation", "clips"])
    reasons = [("Motion mismatch", 26), ("Missing reconstruction settings", 3),
               ("Missing motion data", 2)]
    assert kept + sum(n for _, n in reasons) == 1000
    table(BODY / "table_clip_coverage", ["Evaluation clips", "Count"],
          [["Eligible", "1,000"], *[[f"Excluded · {name.lower()}", n] for name, n in reasons],
           ["Body refinement", kept], ["Waveform comparison", 968]], breaks=[1, 4])


def tracking():
    data = indexed("t2_floor", "method", "stimulus_px", "task", "band")
    np.testing.assert_allclose(data.signal_to_noise, data.worn_rms / data.noise_acc)
    pairs = {band: [[data.loc["lk", px, task, band].signal_to_noise for task in TASK]
                    for px in (.1, 1.)] for band in BANDS}
    dumbbells(TRACK / "lucas_kanade_signal_to_noise", list(TASK.values()), pairs, BANDS,
              "Trunk and head acceleration / Lucas–Kanade noise floor",
              ["0.1 pixel", "1 pixel"], [1, 10, 100, 1000], log=True)
    table(TRACK / "table_worn_acceleration", ["Task", *BANDS.values()],
          [[name, *[fmt(data.loc["lk", .1, t, b].worn_rms) for b in BANDS]] for t, name in TASK.items()],
          spans=[(1, 4, "Trunk and head RMS acceleration, worn IMUs (m/s²)")], equal=[range(1, 4)])
    noise, displacement = [], []
    for p, px in enumerate((.1, 1.)):
        rows = []
        for j, (k, name) in enumerate(TRACKER.items()):
            block = data.loc[k, px]
            assert block.noise_px_per_frame.nunique() == 1
            noise.append([f"{px:g}" if j == 0 else "", name,
                          *[fmt(block.xs(b, level="band").noise_acc.mean(), 4) for b in BANDS]])
            for t, task in TASK.items():
                vals = [block.loc[t, b].signal_to_noise for b in BANDS]
                rows.append([name if t == "walk" else "", task, *[fmt(v, 2) for v in vals]])
        table(TRACK / f"table_signal_to_noise_{'0_1' if p == 0 else '1'}_px",
              ["Tracker", "Task", *BANDS.values()], rows, group_col=0, left=(0, 1),
              spans=[(2, 5, f"Signal-to-noise ratio, {px:g} pixel motion")], breaks=range(5, 25, 5),
              equal=[range(2, 5)], row=22)
    for k, name in TRACKER.items():
        displacement.append([name, *[fmt(data.loc[k, px].noise_px_per_frame.iloc[0], 4) for px in (.1, 1.)]])
    table(TRACK / "table_acceleration_noise", ["Motion (px)", "Tracker", *BANDS.values()], noise,
          left=(0, 1), breaks=[5], group_col=0, spans=[(2, 5, "Mean acceleration noise floor (m/s²)")],
          equal=[range(2, 5)])
    table(TRACK / "table_displacement_noise", ["Tracker", "0.1 pixel motion", "1 pixel motion"],
          displacement, spans=[(1, 3, "Tracking noise (pixels/frame)")])


def standing():
    data = indexed("all_entries", "group", "feature", "method")
    conditions = {g: label for g, label in CONDITION.items() if g.startswith("sway")}
    feat = [f for f in FEATURE if f.startswith("sway")]
    pairs = {g: [[data.loc[g, f, m].rho for f in feat] for m in ("htdref", MODEL)]
             for g in conditions}
    dumbbells(PAPER / "05_standing_sway", [FEATURE[f] for f in feat], pairs, conditions,
              "Spearman ρ with worn IMUs", [METHOD["htdref"], METHOD[MODEL]],
              [-.2, 0, .2, .4, .6, .8, 1], width=228)
    gate = indexed("gate_by_task", "task")
    rows = []
    for task, name in TASK.items():
        r = gate.loc[task]
        rows.append([name, int(r.clips), int(r.open_clips), fmt(100*r.median_share, 1),
                     fmt(100*r.mean_share, 1), fmt(r.longest_s, 1)])
    table(STANDING / "table_quiet_stance_detection", ["Task", "Clips", "Quiet stance\ndetected", "Median",
          "Mean", "Longest interval (s)"], rows, spans=[(3, 5, "Active time (%)")])
    group = indexed("standing_groups", "group", "method").loc["standing"]
    con = indexed("standing_contrasts", "group", "measure", "candidate", "comparator")
    labels = [["GVHMR", "None"], ["GVHMR + weighted Lucas–Kanade", "None"],
              *[["", VARIANTS[m]] for m in list(VARIANTS)[2:7]],
              [METHOD["rout"], "—"], [METHOD["round2"], "—"]]
    for col, metric in METRIC.items():
        rows = []
        for pair, m in zip(labels, VARIANTS, strict=True):
            x = ci(group.loc[m], col)
            d = ("Reference" if m == "recorder_stage"
                 else interval(ci(con.loc["standing", col, m, "recorder_stage"]), signed=True))
            rows.append([*pair, x, interval(x), d])
        table(STANDING / f"standing_{col}", ["Method", "Sway correction", "", "",
              "Change from weighted\nLucas–Kanade [95% CI]"], rows, left=(0, 1), breaks=[1, 7],
              spans=[(2, 4, f"Mean {metric} [95% CI]")], plots={2: Scale((0, .2, .4, .6, .8, 1), 160)})
    table(STANDING / "table_threshold", ["Method", "Sway correction", "Features with ρ ≥ 0.75"],
          [[*pair, f"{int(group.loc[m].at_least_075)} / 20"] for pair, m in zip(labels, VARIANTS, strict=True)],
          left=(0, 1), breaks=[1, 7])
    waves = indexed("final_waves_task", "signal", "task", "region", "band", "method")
    for col, title in [("r", "Acceleration correlation (r)"), ("ratio", "Acceleration RMS, virtual / worn")]:
        rows = [[METHOD[m], *[fmt(waves.loc["acc", "sway", "trunk", b, m][col]) for b in ("slow", "mid", "high")]]
                for m in ("body", "recorder_stage", "stage_quiet_dn", "rout", "round2")]
        table(STANDING / f"table_standing_acceleration_{col}", ["Method", *BANDS.values()], rows,
              spans=[(1, 4, "Trunk and head\n" + title)], equal=[range(1, 4)])


def make_diagnostics():
    refinement()
    tracking()
    standing()

