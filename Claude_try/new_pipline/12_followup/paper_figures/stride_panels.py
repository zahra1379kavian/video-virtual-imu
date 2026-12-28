"""Stride detection, timing, variability and Clinical Frailty Scale results."""
import numpy as np

from labels import METHOD, METRIC
from layout import BLUE, TEAL, PAPER, SUPP, Scale, ci, fmt, indexed, interval, read, shade, table

STRIDES = SUPP / "06_strides"
SAMPLES = {"strides": 807, "all_strides": 789, "htd_strides": 95}
CONTACT, PEAK = "Initial contact", "Mid-swing peak"
CLIP = "median of clip SDs"
TRIM = "pooled, 3-MAD trimmed"
POOLING = {CLIP: "Median of clip SDs", "pooled over clips": "Pooled SD",
           TRIM: "Trimmed pooled SD", "pooled, MAD-based SD": "Scaled MAD",
           "pooled, matched strides only (diagnostic)": "Matched strides only"}
SAME = "worn sensors, same clips and method"
INSIDE = "reference strides inside the clips"
INSIDE_TRIM = "reference inside clips, 3-MAD trimmed"
REFS = {SAME: "Same clips,\nsame method", "full": "Full\nrecording", "union": "Clip\nunion",
        INSIDE: "Within\nclips", INSIDE_TRIM: "Within clips,\ntrimmed"}


def source(code):
    key = code.removesuffix("_peaks")
    return METHOD["worn" if key.startswith("worn") else key]


def detector(code):
    return PEAK if code.endswith("_peaks") else CONTACT


def detection():
    found, timing = [], []
    for panel, clips in SAMPLES.items():
        data = read(panel + "_detection")
        assert data.clips.eq(clips).all() and data.reference_strides.nunique() == 1
        np.testing.assert_allclose(data.recall, data.matched / data.reference_strides)
        np.testing.assert_allclose(data.precision, data.matched / data.found)
        counts, rates, errors = [], [], []
        for i, r in enumerate(data.itertuples()):
            ids = [detector(r.source) if i % 3 == 0 else "", source(r.source)]
            counts.append([*ids, f"{r.reference_strides:,}", f"{r.found:,}", f"{r.matched:,}"])
            rates.append([*ids, fmt(100*r.recall, 1), fmt(100*r.recall_person_median, 1),
                          fmt(100*r.precision, 1)])
            errors.append([*ids, fmt(r.duration_bias_ms, 2), fmt(r.duration_error_sd_ms, 1),
                           fmt(r.duration_error_mad_ms, 1)])
            first = [f"{clips}" if i == 0 else "", *ids]
            timing.append([*first, fmt(1000*r.lead_s, 1), fmt(r.onset_error_sd_ms, 1)])
            found.append([*first, fmt(100*r.recall, 1), fmt(100*r.precision, 1)])
        folder = STRIDES / f"{clips}_clips"
        opts = dict(left=(0, 1), group_col=0, breaks=[3])
        table(folder / "table_stride_counts", ["Detector", "Signal", "Reference", "Detected", "Matched"],
              counts, spans=[(2, 5, "Strides")], **opts)
        table(folder / "table_detection", ["Detector", "Signal", "Overall", "Participant median", "Precision (%)"],
              rates, spans=[(2, 4, "Recall (%)")], **opts)
        table(folder / "table_duration_error", ["Detector", "Signal", "Bias", "SD", "Scaled MAD"],
              errors, spans=[(2, 5, "Stride duration error (ms)")], **opts)
    opts = dict(left=(0, 1, 2), group_col=0, breaks=[6, 12])
    table(STRIDES / "table_onset_timing", ["Clips", "Detector", "Signal", "Lead (ms)", "Onset error SD (ms)"],
          timing, **opts)
    table(STRIDES / "table_detection", ["Clips", "Detector", "Signal", "Recall (%)", "Precision (%)"], found, **opts)


def agreement(panel, clips):
    folder = STRIDES / f"{clips}_clips"
    data = indexed(panel + "_agreement", "estimate", "against")
    sources = read(panel + "_detection").source.tolist()
    refs = [ref for ref in REFS if data.xs(ref, level="against").rho.notna().any()]
    # Some sample sizes are below the study's minimum of ten. Leave those
    # estimates unavailable and omit rows with no estimable reference at all.
    for metric, name in METRIC.items():
        rows, breaks = [], []
        for code in sources:
            breaks.append(len(rows))
            for key, label in POOLING.items():
                estimate = f"{code}: {key}"
                cells = []
                for ref in refs:
                    if (estimate, ref) in data.index:
                        row = data.loc[estimate, ref]
                        cells.extend([int(row.people), shade(row[metric])])
                    else:
                        cells.extend(["—", "—"])
                if all(v == "—" or v.text == "—" for v in cells[1::2]):
                    continue
                first = len(rows) == breaks[-1]
                rows.append([detector(code) if first else "", source(code) if first else "", label, *cells])
        titles = [(3+2*i, 5+2*i, REFS[ref]) for i, ref in enumerate(refs)]
        table(folder / f"table_stride_variability_{metric}",
              ["Detector", "Signal", "Estimator", *["n", "ρ" if metric == "rho" else "ICC"]*len(refs)],
              rows, left=(0, 1, 2), group_col=0, breaks=breaks, pad=6, row=22,
              spans=[(0, 3, f"Stride time variability, {name} with worn IMUs"), *titles])
    medians, links, breaks = [], [], []
    for code in sources:
        breaks.append(len(links))
        for key, label in POOLING.items():
            idx = (f"{code}: {key}", "CFS")
            if idx not in data.index:
                continue
            row = data.loc[idx]
            first = len(links) == breaks[-1]
            ids = [detector(code) if first else "", source(code) if first else "", label, int(row.people)]
            medians.append([*ids, fmt(row.median_sd_ms, 1)])
            links.append([*ids, interval(ci(row, "rho"))])
    opts = dict(left=(0, 1, 2), group_col=0, breaks=breaks, row=22)
    table(folder / "table_stride_time_variability", ["Detector", "Signal", "Estimator", "n",
          "Median variability (ms)"], medians, **opts)
    table(folder / "table_stride_variability_frailty", ["Detector", "Signal", "Estimator", "n",
          "Spearman ρ [95% CI]"], links, spans=[(3, 5, "Clinical Frailty Scale")], **opts)


def main_plots():
    # Keep the two walking samples separate. Different detectors or
    # different pooling rules can change who has enough strides for analysis.
    for panel, clips in (("strides", 807), ("all_strides", 789)):
        data = indexed(panel + "_agreement", "estimate", "against")
        sources = read(panel + "_detection").source.tolist()[:3]
        for col, target, name in [("rho", SAME, "Spearman ρ with worn IMUs"),
                                  ("icc", SAME, "ICC(A,1) with worn IMUs"),
                                  ("rho", "CFS", "Spearman ρ with the Clinical Frailty Scale")]:
            rows, breaks = [], []
            for code in sources:
                if target == SAME and code.startswith("worn"):
                    continue
                breaks.append(len(rows))
                for suffix in ("", "_peaks"):
                    for variant in (CLIP, TRIM):
                        k = f"{code}{suffix}: {variant}"
                        obs = data.loc[k, target]
                        vals = ci(obs, col)
                        rows.append([source(code) if len(rows) == breaks[-1] else "",
                                     detector(code + suffix) if variant == CLIP else "",
                                     POOLING[variant], int(obs.people), vals, interval(vals)])
            is_cfs = target == "CFS"
            ticks = (-1, -.5, 0, .5, 1) if is_cfs else (-.25, 0, .25, .5, .75, 1)
            path = (PAPER / "06_stride_time_variability" if col == "rho" and target == SAME and clips == 789
                    else STRIDES / f"stride_time_{'frailty' if is_cfs else col}_{clips}_clips")
            table(path, ["Signal", "Stride event", "Stride time SD", "n", "", ""], rows,
                  spans=[(4, 6, name + " [95% CI]")], left=(0, 1, 2), group_col=0,
                  plots={4: Scale(ticks, 215, BLUE if is_cfs else TEAL)}, breaks=breaks, row=25)
        refs = {"full": "Full recording", "union": "Union of clip windows", INSIDE: "Strides within clips",
                INSIDE_TRIM: "Strides within clips, trimmed"}
        full, cfs = [], []
        for ref, title in refs.items():
            key = f"worn reference: {ref}"
            assoc = data.loc[key, "CFS"]
            cfs.append([title, int(assoc.people), interval(ci(assoc, "rho"))])
            full.append([title, int(assoc.people), fmt(assoc.median_sd_ms, 1),
                         "—" if ref == "full" else interval(ci(data.loc[key, "full"], "rho"))])
        folder = STRIDES / f"{clips}_clips"
        table(folder / "table_recording_coverage", ["Worn stride reference", "n", "Median stride\ntime SD (ms)",
              "Spearman ρ with full\nrecording [95% CI]"], full)
        table(folder / "table_recording_frailty", ["Worn stride reference", "n",
              "Spearman ρ with the Clinical\nFrailty Scale [95% CI]"], cfs)
        ratios = []
        for code in sources[1:]:
            for suffix in ("", "_peaks"):
                for variant in (CLIP, TRIM):
                    k = f"{code}{suffix}: {variant}"
                    obs = data.loc[k, SAME]
                    ratios.append([source(code) if suffix == "" and variant == CLIP else "",
                                   detector(code + suffix) if variant == CLIP else "",
                                   POOLING[variant], int(obs.people), fmt(obs.ratio)])
        table(folder / "table_variability_ratio", ["Signal", "Stride event", "Stride time SD", "n",
              "Virtual / worn"], ratios, left=(0, 1, 2), group_col=0, breaks=[4])


def make_strides():
    detection()
    for panel, clips in SAMPLES.items():
        agreement(panel, clips)
    main_plots()

