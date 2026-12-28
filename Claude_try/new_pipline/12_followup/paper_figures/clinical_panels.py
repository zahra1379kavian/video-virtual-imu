"""Optional clinical panels for the study environment.

From the repository root:
    source Claude_try/new_pipline/env.sh
    "$py" 12_followup/paper_figures/clinical_panels.py

These use clinical_heatmap.py's original, method-specific inclusion criteria.
They do not use the complete-case virtual/worn comparisons in the other panels.
Only aggregate correlations and sample sizes are plotted.
"""
import sys

from features_panel import SETS
from labels import CONDITION, FEATURE, METHOD, MODEL
from layout import HERE, SUPP, shade, table

sys.path.insert(0, str(HERE))
import clinical_heatmap as clinical  # noqa: E402

HEADERS = {
    "cfs": "CFS", "fried": "Fried", "gait_speed": "Clinical\ngait speed",
    "grip": "Grip\nstrength", "muscle_cm": "Muscle\nthickness",
    "medications_count": "Medication\ncount", "falls": "Total", "injurious_falls": "Injurious",
}
FOLDER = SUPP / "08_clinical_associations"


def draw(method, name, rho, counts, folder):
    assert set(HEADERS) == set(rho.columns)
    labels = {**FEATURE, clinical.POOLED: "Stride time SD, pooled", "stride_time_sd": "Stride time SD, per clip"}
    rendered = set()
    for part, tasks in SETS.items():
        rows, breaks = [], []
        for task in tasks:
            breaks.append(len(rows))
            for feature in clinical.TASKS[task][1]:
                k = (task, feature)
                low, high = counts.loc[k]
                n = str(low) if low == high else f"{low}–{high}"
                values = [shade(rho.loc[k, column], digits=2, scale=.83) for column in HEADERS]
                rows.append([CONDITION[task] if len(rows) == breaks[-1] else "",
                             labels[feature], n, *values])
                rendered.add(k)
        first = "Condition" if part == "standing" else "Task"
        table(folder / f"{name}_{part}", [first, "Feature", "n", *HEADERS.values()], rows,
              left=(0, 1), group_col=0, breaks=breaks, size=14, pad=7, row=24,
              spans=[(0, 3, METHOD[method] + " · Spearman ρ"), (3, 5, "Frailty"),
                     (5, 9, "Clinical measures"), (9, 11, "Prior-year falls")])
    assert rendered == set(rho.index)


def main():
    for m, name in [(MODEL, "htd_refine_sway_correction"), ("gv", "gvhmr")]:
        medians, sides, scores, cohort = clinical.inputs(clinical.CLINICAL, m)
        for group, sample in [("evaluation", scores.loc[cohort.eq("evaluation")]), ("all", scores)]:
            rho, counts = clinical.correlations(medians, sides, sample)
            draw(m, name, rho, counts, FOLDER / f"{group}_{len(sample)}_participants")


if __name__ == "__main__":
    main()

