"""Main (literature-suggested) features: where each stands in the study's data.

The list below was taken from the reviews in SOURCES.md, by name, for the five tasks of the protocol. It was fixed
before the numbers were computed and no entry is dropped because of its result. For each entry the script reports
  - the relation of the worn-sensor feature to the Clinical Frailty Scale (Spearman over people),
  - the same for three virtual signal sets,
  - the agreement of each virtual set with the worn sensors (Spearman over people).
Where the catalogue has several entries for a feature (sides, axes), their mean rank is used, as in experiment 21.
Exploratory: every participant has been used before. Only aggregate values are written.

Run:  ~/fall_project/.venv/bin/python Claude_try/literature_features/feature_status.py
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
PRIVATE = Path(os.environ.get("CLAUDE_TRY_PRIVATE", HERE.parent / "private"))
TASK_ROOT = Path(os.environ.get("FALL_PROJECT", Path.home() / "fall_project")) / "classification_predictio_task"
LOCAL = TASK_ROOT / "algorithms/Claude_suggestion_FPF/virtual_IMU/local"
CLINICAL = Path("/mnt/TeamShare/Data_Masterfile/H20-00572_All-Dressed/Zahra-Thesis-Data/fall_datasets/Extracted_features/all_subjects/clinical_reference.csv")
SETS = {"worn": (TASK_ROOT / "algorithms/tabpfn_3_5/data", "imu"), "body_model": (LOCAL / "gvhmr_wimusim", "virtual_imu"),
        "report_pipeline": (LOCAL, "virtual_imu"), "round_two": (PRIVATE / "fall/a40v2_oe/local", "virtual_imu")}

H, M, S, V, G, O, C, N = "Howcroft 2013", "Montesinos 2018", "Shukla 2020", "Vavasour 2021", "Ghislieri 2019", "Ortega-Bastidas 2023", "Chiu 2021", "Netukova 2024"
SWAY = [("sway_acceleration_rms_ML", f"{M} meta-analysis (mediolateral RMS acceleration, eyes closed); {H} Table 3; {G}"),
        ("sway_acceleration_rms_AP", f"{H} Table 3 (AP RMS during stance); {G} (RMS acceleration, 21 articles)"),
        ("sway_acceleration_rms_horizontal", f"{H} Table 3 (2D RMS during stance); {G}"),
        ("sway_acceleration_path_length", f"{H} Table 3 (postural sway length, significant every time tested); {G}"),
        ("sway_acceleration_range_ML", f"{H} Table 3 (peak-to-peak amplitude); {G} (range of acceleration, 8 articles)"),
        ("sway_acceleration_range_AP", f"{H} Table 3 (peak-to-peak amplitude); {G} (range of acceleration, 8 articles)"),
        ("sway_centroidal_frequency_ML", f"{G} (centroidal frequency, 7 articles); {H} Table 3 (sway frequency during stance)"),
        ("sway_centroidal_frequency_AP", f"{G} (centroidal frequency, 7 articles); {H} Table 3 (sway frequency during stance)"),
        ("sway_extended_lumbar_acceleration_duration_normalized_jerk_cost", f"{G} (jerk index, 8 articles)"),
        ("sway_acceleration_ellipse_95_area", f"{G} (sway area, 5 articles)")]
TUG_PHASE = f"{H} Table 3 (TUG subcomponent time); {O} (sub-phase durations, 23 studies)"
MAIN = {
    "walking": [("gait_speed", f"{H} Table 3 (gait speed, significant every time tested); {V} (frailty)"),
                ("cadence", f"{H} Table 3 (cadence)"),
                ("step_time", f"{M} meta-analysis (step time); {H} Table 3 (step duration)"),
                ("stride_time", f"{H} Table 3 (stride time)"),
                ("step_time_sd", f"{H} Table 3 (step duration variability)"), ("step_time_cv", f"{H} Table 3 (step duration variability)"),
                ("stride_time_sd", f"{H} Table 3 (SD of stride time)"), ("stride_time_cv", f"{H} Table 3 (SD of stride time)"),
                ("double_support_percent", f"{H} Table 3 (% of gait cycle in double support); {V}"),
                ("stride_length", f"{H} Table 3 (step length); {V} (stride length)"),
                ("harmonic_ratio", f"{H} Table 3 (ratio of even to odd harmonics, significant every time tested)"),
                ("gait_acceleration_rms", f"{H} Table 3 (AP, ML and vertical RMS acceleration; vertical significant every time tested)"),
                ("step_regularity", f"{H} Table 3 (autocorrelation coefficients of acceleration); {V} (regularity)"),
                ("stride_regularity", f"{H} Table 3 (autocorrelation coefficients of acceleration); {V} (regularity)")],
    "tug": [("tug_total_duration", f"{M} meta-analysis (TUG total time); {H} Table 3 (TUG time); {O} (total time, 19 studies)"),
            ("tug_chair_rise_duration", TUG_PHASE), ("tug_outward_walk_duration", TUG_PHASE), ("tug_180_turn_duration", TUG_PHASE),
            ("tug_return_walk_duration", TUG_PHASE), ("tug_chair_turn_and_sit_duration", TUG_PHASE),
            ("turn_peak_angular_speed", f"{O} (angular-velocity statistics, 17 studies); {H} Table 3 (angular velocity)"),
            ("turn_mean_angular_speed", f"{O} (angular-velocity statistics, 17 studies); {H} Table 3 (angular velocity)"),
            ("turn_step_count", f"{M} meta-analysis (number of steps in the TUG); nearest available measure, it counts turn steps only")],
    "sit_to_stand": [("five_rise_duration", f"{H} Table 3 (STS time); {S} (five-times sit-to-stand)"),
                     ("rising_duration", f"{H} Table 3 (sit/stand transition duration, significant every time tested); {S} (phase time)"),
                     ("lowering_duration", f"{H} Table 3 (STS subcomponent times); {S} (phase time)"),
                     ("sit_to_stand_peak_vertical_velocity", f"{S} (velocity parameters)"),
                     ("sit_to_stand_mean_concentric_power", f"{S} (power parameters)"),
                     ("relative_sit_to_stand_mean_concentric_power", f"{S} (power parameters)"),
                     ("rising_peak_trunk_angular_speed", f"{V} (trunk kinematics during sit-to-stand)")],
    "sway_eyes_closed": SWAY, "sway_eyes_open": SWAY,
    "turn_360": [("turn_duration", f"{C} (frailty: longer turn duration); {N}"),
                 ("turn_peak_angular_speed", f"{C} (frailty: slower angular velocity); {N}"),
                 ("turn_mean_angular_speed", f"{C} (frailty: slower angular velocity); {N}"),
                 ("turn_step_count", f"{N} (step counting is the conventional 360-degree turn measure)")],
}


def measure(catalog, values, modality, feature, group):
    ids = catalog[catalog.modality.eq(modality) & catalog.feature.eq(feature) & catalog.movement_group.eq(group)].feature_id.tolist()
    ids = [i for i in ids if i in values.columns]
    if not ids:
        return None
    v = values[ids].apply(pd.to_numeric, errors="coerce")
    return v[ids[0]] if len(ids) == 1 else v.rank().mean(axis=1).where(v.notna().any(axis=1))


def spearman(a, b):
    pair = pd.concat([a, b], axis=1).dropna()
    return (np.nan, len(pair)) if len(pair) < 12 else (float(spearmanr(pair.iloc[:, 0], pair.iloc[:, 1])[0]), len(pair))


if __name__ == "__main__":
    data = {}
    for name, (folder, modality) in SETS.items():
        values = pd.read_csv(folder / "subject_features.csv", low_memory=False)
        values["subject"] = values.subject.astype(str)
        data[name] = (pd.read_csv(folder / "feature_catalog.csv"), values.set_index("subject").replace([np.inf, -np.inf], np.nan), modality)
    clinical = pd.read_csv(CLINICAL, low_memory=False)
    clinical["value"] = pd.to_numeric(clinical.value, errors="coerce")
    clinical = clinical.pivot_table(index="subject", columns="feature", values="value")
    clinical.index = clinical.index.astype(str)
    cfs = clinical["Clinical Frailty Scale score"]
    rows = []
    for task, entries in MAIN.items():
        for feature, source in entries:
            row = dict(task=task, feature=feature, category="main", literature_source=source)
            worn = measure(*data["worn"], feature, task)
            if worn is not None:
                row["frailty_worn"], row["people_worn"] = spearman(worn, cfs)
            for name in ("body_model", "report_pipeline", "round_two"):
                x = measure(*data[name], feature, task)
                if x is None or worn is None:
                    row["people_" + name] = 0
                    continue
                row["agreement_" + name], row["people_" + name] = spearman(worn, x)
                row["frailty_" + name] = spearman(x, cfs)[0]
            rows.append(row)
    table = pd.DataFrame(rows)
    order = ["task", "feature", "category", "people_worn", "frailty_worn", "frailty_body_model", "frailty_report_pipeline", "frailty_round_two",
             "agreement_body_model", "people_body_model", "agreement_report_pipeline", "people_report_pipeline", "agreement_round_two", "people_round_two",
             "literature_source"]
    table[order].round(3).to_csv(HERE / "feature_status.csv", index=False)
    pd.set_option("display.width", 250, "display.max_rows", 200)
    print(table[order[:-1]].round(2).to_string(index=False))
    ok = table[(table.people_report_pipeline >= 19) & table.agreement_report_pipeline.notna()]
    a = ok.agreement_report_pipeline
    print(f"\n{len(table)} entries; computable in the report's pipeline: {len(ok)}; agreement >= 0.75: {(a >= .75).sum()}, 0.5-0.75: {((a >= .5) & (a < .75)).sum()}, < 0.5: {(a < .5).sum()}")
