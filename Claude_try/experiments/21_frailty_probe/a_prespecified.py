"""21a. Feasibility probe: do worn and virtual movement measures relate to the recorded frailty measures?

The study folder holds, for all 40 participants, the Clinical Frailty Scale (Rockwood et al. 2005), clinical gait
speed, grip strength and muscle thickness, and the Fried phenotype score (Fried et al. 2001) for 21. This probe asks
only whether a small set of measures, named here BEFORE any correlation was computed, relate to them, and whether
the virtual signals keep the relation the worn sensors show. It is exploratory: no model is fitted, nothing is
selected, every test listed is reported.

Measures (the report's own extractor; one per test, chosen by name for their established clinical meaning):
  walking         gait_speed
  TUG             tug_total_duration
  360-degree turn turn_duration
  sit-to-stand    relative_sit_to_stand_mean_concentric_power, sit_to_stand_peak_vertical_velocity
  standing        sway_acceleration_rms_horizontal (eyes open; eyes closed)
Expected directions: frailer people walk slower, take longer to turn and to complete the TUG, rise with less power
and sway more; grip strength goes with rising power; video gait speed should match the clinic's stopwatch gait speed.

Sets: worn sensors; body model alone (GVHMR + WIMUSim); report's pipeline (routed export); round two (a40v2_oe).
Statistic: Spearman correlation across people with a participant-bootstrap interval. Where the catalogue has several
entries for a measure (sides), their mean rank is used.

Run with a clean PYTHONPATH:  ~/fall_project/.venv/bin/python a_prespecified.py
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

HERE = Path(__file__).resolve()
CLAUDE_TRY = HERE.parents[2]
PRIVATE = Path(os.environ.get("CLAUDE_TRY_PRIVATE", CLAUDE_TRY / "private"))
TASK_ROOT = Path(os.environ.get("FALL_PROJECT", Path.home() / "fall_project")) / "classification_predictio_task"
CLINICAL = Path("/mnt/TeamShare/Data_Masterfile/H20-00572_All-Dressed/Zahra-Thesis-Data/fall_datasets/Extracted_features/all_subjects/clinical_reference.csv")
LOCAL = TASK_ROOT / "algorithms/Claude_suggestion_FPF/virtual_IMU/local"
SETS = {"Worn sensors": (TASK_ROOT / "algorithms/tabpfn_3_5/data", "imu"), "Body model alone": (LOCAL / "gvhmr_wimusim", "virtual_imu"),
        "Report's pipeline": (LOCAL, "virtual_imu"), "Round two": (PRIVATE / "fall/a40v2_oe/local", "virtual_imu")}
MEASURES = [("gait_speed", "walking"), ("tug_total_duration", "tug"), ("turn_duration", "turn_360"),
            ("relative_sit_to_stand_mean_concentric_power", "sit_to_stand"), ("sit_to_stand_peak_vertical_velocity", "sit_to_stand"),
            ("sway_acceleration_rms_horizontal", "sway_eyes_open"), ("sway_acceleration_rms_horizontal", "sway_eyes_closed")]
TARGETS = ["Clinical Frailty Scale score", "Recorded clinical gait speed", "Recorded grip strength", "Fried frailty phenotype score"]
OUT = CLAUDE_TRY / "tables/21_frailty_probe"


def measure(folder, modality, feature, group):
    catalog = pd.read_csv(folder / "feature_catalog.csv")
    ids = catalog[catalog.modality.eq(modality) & catalog.feature.eq(feature) & catalog.movement_group.eq(group)].feature_id.tolist()
    if not ids:
        return None
    values = pd.read_csv(folder / "subject_features.csv", usecols=["subject", *ids]).set_index("subject").replace([np.inf, -np.inf], np.nan)
    if len(ids) == 1:
        return values[ids[0]]
    ranks = values.rank()                                   # several entries (sides): mean rank
    return ranks.mean(axis=1).where(values.notna().any(axis=1))


def rho(x, y, rng, draws=4000):
    pair = pd.concat([x, y], axis=1).dropna()
    if len(pair) < 12:
        return np.nan, np.nan, np.nan, len(pair)
    a, b = rankdata(pair.iloc[:, 0]), rankdata(pair.iloc[:, 1])
    pick = rng.integers(len(a), size=(draws, len(a)))
    boot = [np.corrcoef(rankdata(a[i]), rankdata(b[i]))[0, 1] for i in pick]
    return float(np.corrcoef(a, b)[0, 1]), float(np.nanquantile(boot, .025)), float(np.nanquantile(boot, .975)), len(pair)


if __name__ == "__main__":
    clinical = pd.read_csv(CLINICAL, low_memory=False)
    clinical["value"] = pd.to_numeric(clinical.value, errors="coerce")
    clinical = clinical.pivot_table(index="subject", columns="feature", values="value")
    rng = np.random.default_rng(20261224)
    rows = []
    for name, (folder, modality) in SETS.items():
        for feature, group in MEASURES:
            x = measure(folder, modality, feature, group)
            if x is None:
                continue
            x.index = x.index.astype(str)
            for target in TARGETS:
                r, lo, hi, n = rho(x, clinical[target].rename(target), rng)
                rows.append(dict(signals=name, test=group, measure=feature, clinical=target, spearman=r, low=lo, high=hi, people=n))
    table = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    table.round(3).to_csv(OUT / "a_prespecified.csv", index=False)
    pd.set_option("display.width", 230)
    for target in TARGETS:
        t = table[table.clinical.eq(target)]
        print(f"\n=== Spearman with: {target} (people {int(t.people.min())}-{int(t.people.max())})")
        print(t.pivot_table(index=["test", "measure"], columns="signals", values="spearman", sort=False)[list(SETS)].round(2).to_string())
    worn = table[table.signals.eq("Worn sensors") & table.clinical.eq("Clinical Frailty Scale score")]
    print("\nworn sensors against the Clinical Frailty Scale, with intervals")
    print(worn[["test", "measure", "spearman", "low", "high", "people"]].round(2).to_string(index=False))
