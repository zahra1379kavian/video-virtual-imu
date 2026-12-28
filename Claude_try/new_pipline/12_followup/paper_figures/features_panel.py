"""Feature-level agreement and matched changes from the CSV bootstrap results."""
import numpy as np

from labels import (CONDITION, FEATURE, GROUP, METHOD, METRIC, MODEL, PANEL,
                    method_headers, ordered_methods)
from layout import PAPER, SUPP, Scale, ci, fmt, indexed, interval, read, shade, table

FEATURES = SUPP / "01_feature_agreement"
STANDING = SUPP / "05_standing"
FRAILTY = SUPP / "07_frailty"
SETS = {"walking": ["walking"], "mobility": ["tug", "turn_360", "sit_to_stand"],
        "standing": ["sway_eyes_open", "sway_eyes_closed"]}


def counts(row):
    return str(int(row.n)) if row.n == row.n_max else f"{int(row.n)}–{int(row.n_max)}"


def keys(data, groups):
    available = set(data.index.droplevel("method"))
    for g in groups:
        for name in FEATURE:
            if (g, name) in available:
                yield g, name


def summary():
    data = indexed("all_groups", "group", "method")
    paired = indexed("all_contrasts", "group", "measure", "candidate", "comparator")
    for m, metric in METRIC.items():
        rows = []
        for g, group in GROUP.items():
            ref, cand = data.loc[g, "gv"], data.loc[g, MODEL]
            diff = ci(paired.loc[g, m, MODEL, "gv"])
            np.testing.assert_allclose(cand[m] - ref[m], diff[0])
            rows.append([group, int(ref.entries), fmt(ref[m]), fmt(cand[m]), diff,
                         interval(diff, signed=True)])
        path = PAPER / "01_feature_rank_agreement" if m == "rho" else FEATURES / "absolute_agreement"
        table(path, ["Task group", "Features", "GVHMR", "HTD-Refine +\nsway correction",
                     "", ""], rows, row=30, size=14.5,
              spans=[(2, 4, f"Mean {metric}"), (4, 6, "Change from GVHMR [95% CI]")],
              plots={4: Scale((-.1, 0, .1, .2, .3, .4, .5), 210)})


def panel_tables(panel):
    data = read(panel + "_entries").query("n > 0").set_index(
        ["group", "feature", "method"], verify_integrity=True)
    methods = list(VARIANTS) if panel == "standing" else ordered_methods(data.index.get_level_values("method"))
    aggregate = indexed(panel + "_groups", "group", "method")
    folder = STANDING / "variants" if panel == "standing" else FEATURES / "tables" / PANEL[panel]
    groups = ["standing"] if panel == "standing" else list(GROUP)
    for metric, title in METRIC.items():
        # The different panels have different complete-case samples even for a shared feature.
        for m in methods:
            sub = data.xs(m, level="method")
            for g in groups:
                group = sub.index.get_level_values("group").str.startswith("sway")
                vals = sub[metric] if g == "all" else sub.loc[group == (g == "standing"), metric]
                ref = aggregate.loc[g, m]
                assert len(vals) == ref.entries
                np.testing.assert_allclose(vals.mean(), ref[metric])
                if metric == "rho":
                    assert (vals >= .75).sum() == ref.at_least_075
        if panel != "standing":
            rows = [[METHOD[m]] + [interval(ci(aggregate.loc[g, m], metric)) for g in groups]
                    for m in methods]
            headers = [f"{GROUP[g]} ({int(aggregate.loc[g, methods[0]].entries)})" for g in groups]
            stem = f"table_mean_{metric}"
            path = (PAPER / f"table_{metric}_{PANEL[panel]}" if panel in ("all", "all_round2")
                    else folder / stem)
            table(path, ["Method", *headers], rows, spans=[(1, 4, f"Mean {title} [95% CI]")],
                  equal=[range(1, 4)], row=24)

        parts = {"standing": SETS["standing"]}
        if panel != "standing":
            parts = {"moving": SETS["walking"] + SETS["mobility"], **parts}
        for part, included in parts.items():
            records, breaks = [], []
            if panel == "standing":
                headers = ["GVHMR", "No sway\ncorrection", "Lucas–Kanade\n0.1–6 Hz",
                           "Lucas–Kanade\n0.1–2 Hz", "AllTracker +\nLucas–Kanade",
                           "AllTracker +\nLucas–Kanade\ndenoised", "Lucas–Kanade\n0.1–6 Hz\ndenoised",
                           "Per-sensor\nmodel\nselection", "Temporal\nCNN +\ncalibration"]
                spans = [(4, 10, "GVHMR + weighted Lucas–Kanade")]
            else:
                headers, spans = method_headers(methods, 3)
            last = None
            for g, f in keys(data, included):
                if g != last:
                    breaks.append(len(records))
                values = [data.loc[g, f, m] for m in methods]
                assert len({counts(v) for v in values}) == 1
                records.append([CONDITION[g] if last != g else "", FEATURE[f], counts(values[0]),
                                *(shade(v[metric]) for v in values)])
                last = g
            assert len(records) == aggregate.loc[part, methods[0]].entries
            first = "Condition" if part == "standing" else "Task"
            table(folder / f"{part}_{metric}", [first, "Feature", "n", *headers], records,
                  left=(0, 1), group_col=0, breaks=breaks, spans=[(0, 3, title), *spans], row=21.5, pad=5.5)

    if panel != "standing":
        rows = [[METHOD[m]] + [f"{int(aggregate.loc[g, m].at_least_075)} / {int(aggregate.loc[g, m].entries)}"
                                for g in groups] for m in methods]
        table(folder / "table_features_above_threshold", ["Method", *GROUP.values()], rows,
              spans=[(1, 4, "Features with Spearman ρ ≥ 0.75")], equal=[range(1, 4)])


def by_feature():
    data = read("all_entries").query("n > 0").set_index(["group", "feature", "method"])
    contrasts = indexed("all_entry_contrasts", "group", "feature", "measure", "candidate", "comparator")
    units = read("all_entries_keys").groupby("feature").unit.first().replace({
        "degree/s": "°/s", "m/s^2": "m/s²", "m^2/s^4": "(m/s²)²", "m^2/s^6": "(m/s³)²",
        "ratio": "Unitless", "%": "% points"})
    for part, groups in SETS.items():
        first = "Condition" if part == "standing" else "Task"
        base_headers = [first, "Feature", "n"]
        opts = dict(left=(0, 1), group_col=0)
        subset = list(keys(data, groups))
        breaks = [i for i, (g, _) in enumerate(subset) if i == 0 or subset[i-1][0] != g]
        for metric, title in METRIC.items():
            rows = []
            for i, (g, f) in enumerate(subset):
                cand = data.loc[g, f, MODEL]
                comp = data.loc[g, f, "gv"]
                diff = ci(contrasts.loc[g, f, metric, MODEL, "gv"])
                np.testing.assert_allclose(cand[metric] - comp[metric], diff[0], atol=1e-12)
                rows.append([CONDITION[g] if i in breaks else "", FEATURE[f], counts(cand),
                             fmt(comp[metric]), fmt(cand[metric]), diff, interval(diff, signed=True)])
            ticks = (-.8, -.4, 0, .4, .8, 1.2) if part == "standing" else (-.5, -.25, 0, .25, .5, .75, 1)
            table(FEATURES / "paired_changes" / f"{part}_{metric}",
                  [*base_headers, "GVHMR", "HTD-Refine +\nsway correction", "", ""],
                  rows, **opts, breaks=breaks, plots={5: Scale(ticks)}, spans=[(3, 5, title),
                  (5, 7, "Change from GVHMR [95% CI]")], pad=6)
        bias, ratios, cfs = [], [], []
        for i, (g, f) in enumerate(subset):
            cand, comp = data.loc[g, f, MODEL], data.loc[g, f, "gv"]
            ids = [CONDITION[g] if i in breaks else "", FEATURE[f], counts(cand)]
            bias.append([*ids, units[f], *[interval(ci(m, "bias")) for m in (comp, cand)]])
            ratios.append([*ids, *[interval(ci(m, "ratio")) for m in (comp, cand)]])
            cfs.append([*ids, *[shade(v) for v in (cand.worn_cfs, comp.cfs, cand.cfs)]])
        meth = ["GVHMR", "HTD-Refine + sway correction"]
        table(FEATURES / "magnitude" / f"table_{part}_bias", [*base_headers, "Unit", *meth], bias,
              spans=[(4, 6, "Mean bias, virtual − worn [95% CI]")], **opts, breaks=breaks)
        table(FEATURES / "magnitude" / f"table_{part}_ratio", [*base_headers, *meth], ratios,
              spans=[(3, 5, "Mean absolute magnitude, virtual / worn [95% CI]")], **opts, breaks=breaks)
        table(FRAILTY / "by_feature" / f"{part}_cfs", [*base_headers, "Worn IMU", *meth], cfs,
              spans=[(3, 6, "Spearman ρ with the Clinical Frailty Scale")], **opts, breaks=breaks)


VARIANTS = {
    "body": "GVHMR",
    "recorder_stage": "GVHMR + weighted Lucas–Kanade",
    "stage_quiet": "Lucas–Kanade, 0.1–6 Hz",
    "stage_quiet_2hz": "Lucas–Kanade, 0.1–2 Hz",
    "stage_quiet_fuse": "AllTracker + Lucas–Kanade",
    "stage_quiet_fuse_dn": "AllTracker + Lucas–Kanade, denoised",
    "stage_quiet_dn": "Lucas–Kanade, 0.1–6 Hz, denoised",
    "rout": METHOD["rout"],
    "round2": METHOD["round2"],
}


def make_features():
    summary()
    by_feature()
    for panel in [*PANEL, "standing"]:
        panel_tables(panel)

