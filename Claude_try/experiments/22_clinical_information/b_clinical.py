"""Experiment 22, step b. The clinical variables, one row per person, and the list of variables analysed.

Sources (read only):
  csv_files/clinical_combined.csv      the reconciled table (summary sheet + forms + eight adjudications)
  csv_files/SubjectNN.csv              free text: medical history and medication list (AI-transcribed handwriting, see the
                                       folder's README; several entries carry a [NEEDS REVIEW] mark)
No signal is read here. Person-level output goes to Claude_try/private (not tracked); only the list of variables with
group sizes goes to Claude_try/tables.

    ~/fall_project/.venv/bin/python b_clinical.py
"""
from pathlib import Path
import re

import numpy as np
import pandas as pd
from scipy.stats import rankdata

CLAUDE_TRY = Path(__file__).resolve().parents[2]
SOURCE = Path("/mnt/TeamShare/Data_Masterfile/H20-00572_All-Dressed/Zahra-Thesis-Data/fall_datasets/preprocessed/Demographic_files/csv_files")
PRIVATE = CLAUDE_TRY / "private/clinical_information"
TABLES = CLAUDE_TRY / "tables/22_clinical_information"
MINIMUM = 6                  # smallest group of a yes/no variable (the fall figure has six cases)

# Diagnosis groups and medication class, coded by keyword from the transcribed free text. Exploratory.
HISTORY = {
    "diabetes": r"NIDDM|\bDM\b|diabet",
    "hypertension_dx": r"\bHTN\b|Hypertension",
    "cardiovascular": r"Coronary|Myocardial|Angioplasty|Stent|\bTIA\b|TAVI|Carotid|A fib|Atrial|Valve|heart rhythm|Ventr|clot",
    "musculoskeletal": r"Osteo|rthritis|replacement|Polymialgie|Stenosis|Scoliosis|fracture|Tendinitis|bone density|Fibromy|Neck pain|Pain after injury",
}
CNS_DRUGS = r"Gabapentin|Pregabal|Nortr|Bupropion|Quet|Alp\S*zolam|Cipralex|Ativan|Cymbalta|Cyclobenz|Zopiclone|Mirtazapine|Carbamazepine|Hydromorphone|THC|Baclofen"

# name, label, family, kind (binary | ordered), definition
VARIABLES = [
    ("cfs", "Clinical Frailty Scale (1–5)", "Frailty", "ordered", "Rockwood Clinical Frailty Scale score"),
    ("cfs_ge4", "Clinical Frailty Scale ≥ 4", "Frailty", "binary", "vulnerable or frail (score 4 or 5) against 1–3"),
    ("fried", "Fried phenotype score (0–4)", "Frailty", "ordered", "number of Fried criteria met (summary sheet)"),
    ("fried_ge1", "Fried: pre-frail or frail (≥ 1)", "Frailty", "binary", "one or more Fried criteria against none"),
    ("fried_ge3", "Fried: frail (≥ 3)", "Frailty", "binary", "three or more Fried criteria"),
    ("exhaustion", "Exhaustion (either Fried item)", "Frailty", "binary", "'everything was an effort' or 'could not get going'"),
    ("frailty_composite", "Frailty composite (4 measures)", "Frailty", "ordered", "mean z-score of CFS, Fried score, slower clinic gait speed and weaker grip for sex"),

    ("gait_speed", "Clinic gait speed (m/s)", "Strength, gait and muscle", "ordered", "stopwatch gait speed recorded at the visit"),
    ("slow_gait_08", "Clinic gait speed < 0.8 m/s", "Strength, gait and muscle", "binary", "slowness cut-off used for sarcopenia severity and fall-risk triage"),
    ("slow_gait_10", "Clinic gait speed < 1.0 m/s", "Strength, gait and muscle", "binary", "the study's own high-risk gait criterion"),
    ("grip", "Grip strength (kg)", "Strength, gait and muscle", "ordered", "mean of three trials"),
    ("grip_for_sex", "Grip strength relative to own sex", "Strength, gait and muscle", "ordered", "z-score within women and within men"),
    ("low_grip", "Low grip strength (SDOC cut-off)", "Strength, gait and muscle", "binary", "< 35.5 kg in men, < 20 kg in women (Bhasin et al. 2020)"),
    ("muscle_cm", "Muscle thickness, ultrasound (cm)", "Strength, gait and muscle", "ordered", "ultrasound muscle thickness"),
    ("muscle_for_sex", "Muscle thickness relative to own sex", "Strength, gait and muscle", "ordered", "z-score within women and within men"),
    ("sarcopenia", "Weak and slow (SDOC sarcopenia)", "Strength, gait and muscle", "binary", "low grip (SDOC) and clinic gait speed < 0.8 m/s"),

    ("falls", "Falls in the previous year (count)", "Falls", "ordered", "number of falls in the 12 months before the visit"),
    ("faller", "≥ 1 fall in the previous year", "Falls", "binary", "one or more falls"),
    ("prior2", "≥ 2 falls in the previous year", "Falls", "binary", "the outcome of the fall figure"),
    ("followup_fall", "≥ 1 fall during follow-up", "Falls", "binary", "'1-year f/u' column of the summary sheet above zero; meaning of the code not documented"),
    ("recurrent", "≥ 2 falls, previous year + follow-up", "Falls", "binary", "the second outcome of the fall analysis"),
    ("high_risk", "Study high-risk group", "Falls", "binary", "a fall in the previous year or clinic gait speed < 1.0 m/s (definition printed on the form)"),
    ("wfg_high", "High fall risk, World Guidelines (approx.)", "Falls", "binary", "a fall plus injury, ≥ 2 falls or CFS ≥ 4 (Montero-Odasso et al. 2022, from the fields available)"),

    ("medications_count", "Number of medications", "General health", "ordered", "count on the summary sheet"),
    ("polypharmacy", "Polypharmacy (≥ 5 medications)", "General health", "binary", "five or more medications"),
    ("diagnoses_count", "Number of listed diagnoses", "General health", "ordered", "entries in the medical-history free text (transcribed)"),
    ("diabetes", "Diabetes", "General health", "binary", "keyword in the medical-history free text"),
    ("hypertension_dx", "Hypertension (diagnosis)", "General health", "binary", "keyword in the medical-history free text"),
    ("cardiovascular", "Heart or vascular disease", "General health", "binary", "keyword in the medical-history free text"),
    ("musculoskeletal", "Bone, joint or muscle condition", "General health", "binary", "keyword in the medical-history free text"),
    ("cns_drug", "Takes a CNS-active drug", "General health", "binary", "antidepressant, sedative, antiepileptic or gabapentinoid, opioid, cannabis, muscle relaxant in the medication list"),
    ("leisure_week", "Leisure walking (minutes per week)", "General health", "ordered", "days per week × minutes per day"),
    ("systolic", "Systolic blood pressure (mmHg)", "General health", "ordered", "single reading at the visit"),
    ("diastolic", "Diastolic blood pressure (mmHg)", "General health", "ordered", "single reading at the visit"),
    ("pulse", "Resting pulse (per min)", "General health", "ordered", "single reading at the visit"),

    ("age", "Age (years)", "Person and body size", "ordered", ""),
    ("age_ge75", "Age ≥ 75", "Person and body size", "binary", ""),
    ("female", "Sex (female)", "Person and body size", "binary", ""),
    ("height_cm", "Height (cm)", "Person and body size", "ordered", ""),
    ("weight_kg", "Weight (kg)", "Person and body size", "ordered", ""),
    ("bmi", "Body-mass index", "Person and body size", "ordered", ""),
    ("obese", "Obesity (BMI ≥ 30)", "Person and body size", "binary", ""),
    ("fat_cm", "Subcutaneous fat, ultrasound (cm)", "Person and body size", "ordered", ""),
]
CLINICAL_FAMILIES = ["Frailty", "Strength, gait and muscle", "Falls", "General health"]      # the family of tests; the last family is context


def zscore(x):
    return (x - x.mean()) / x.std(ddof=0)


def within_sex(values, female):
    return values.groupby(female).transform(zscore)


def build():
    c = pd.read_csv(SOURCE / "clinical_combined.csv").set_index("subject")
    text = {}
    for path in sorted(SOURCE.glob("Subject[0-9][0-9].csv")):
        t = pd.read_csv(path, dtype=str, keep_default_na=False)
        fields = dict(zip(t.field_label, t.value))
        text[f"Sub{int(path.stem[-2:]):03d}"] = dict(history=fields.get("Medical history", ""), medications=fields.get("Medications", ""))
    text = pd.DataFrame(text).T.loc[c.index]
    t = pd.DataFrame(index=c.index)
    for name in ["cfs", "fried", "gait_speed", "grip", "muscle_cm", "falls", "medications_count", "systolic", "diastolic", "pulse", "age", "female", "height_cm", "weight_kg", "bmi", "fat_cm"]:
        t[name] = c[name].astype(float)
    t["cfs_ge4"] = (c.cfs >= 4).astype(float)
    t["fried_ge1"] = (c.fried >= 1).astype(float).where(c.fried.notna())
    t["fried_ge3"] = (c.fried >= 3).astype(float).where(c.fried.notna())
    t["exhaustion"] = ((c.effort == 1) | (c.cannot_get_going == 1)).astype(float)
    t["slow_gait_08"] = (c.gait_speed < .8).astype(float).where(c.gait_speed.notna())
    t["slow_gait_10"] = (c.gait_speed < 1.).astype(float).where(c.gait_speed.notna())
    t["grip_for_sex"] = within_sex(t.grip, t.female)
    t["muscle_for_sex"] = within_sex(t.muscle_cm, t.female)
    t["low_grip"] = (c.grip < np.where(c.female == 1, 20., 35.5)).astype(float)
    t["sarcopenia"] = ((t.low_grip == 1) & (t.slow_gait_08 == 1)).astype(float).where(c.gait_speed.notna())
    t["faller"] = (c.falls >= 1).astype(float)
    t["prior2"] = (c.falls >= 2).astype(float)
    t["followup_fall"] = (c.followup_code >= 1).astype(float).where(c.followup_code.notna())
    t["recurrent"] = ((c.falls + c.followup_code) >= 2).astype(float).where(c.followup_code.notna())
    t["high_risk"] = ((c.falls >= 1) | (c.gait_speed < 1.)).astype(float).where(c.gait_speed.notna())
    t["wfg_high"] = ((c.falls >= 1) & ((c.injurious_falls >= 1) | (c.falls >= 2) | (c.cfs >= 4))).astype(float)
    t["polypharmacy"] = (c.medications_count >= 5).astype(float).where(c.medications_count.notna())
    t["leisure_week"] = c.leisure_days * c.leisure_minutes
    t["age_ge75"] = (c.age >= 75).astype(float)
    t["obese"] = (c.bmi >= 30).astype(float).where(c.bmi.notna())
    # one diagnosis per line; transcriber's bracketed remarks are not diagnoses
    t["diagnoses_count"] = text.history.str.split("\n").map(lambda parts: sum(bool(re.sub(r"\[[^\]]*\]", "", p).strip()) for p in parts)).astype(float)
    for name, pattern in HISTORY.items():
        t[name] = text.history.str.contains(pattern, flags=re.I, regex=True).astype(float)
    t["cns_drug"] = text.medications.str.contains(CNS_DRUGS, flags=re.I, regex=True).astype(float)
    frailty = pd.concat([zscore(t.cfs), zscore(t.fried), -zscore(t.gait_speed), -t.grip_for_sex], axis=1)
    t["frailty_composite"] = frailty.mean(axis=1).where(frailty.notna().all(axis=1))
    return t[[v[0] for v in VARIABLES]], text, c


def main():
    table, text, combined = build()
    signals = sorted(p.name for p in (CLAUDE_TRY / "private/fall/a40v2_oe/virtual_imu").iterdir())
    table = table.loc[signals]                                     # the 40 people with signals (Sub027 has none)
    labels = pd.read_csv(Path.home() / "fall_project/classification_predictio_task/algorithms/tabpfn_3_5/data/labels.csv").set_index("subject").loc[signals]
    assert (labels.previous_count == table.falls).all(), "fall counts differ from the fall analysis"
    assert ((labels.previous_count + labels.future_count >= 2).astype(float).where(labels.future_count.notna()).equals(table.recurrent))
    PRIVATE.mkdir(parents=True, exist_ok=True)
    table.to_csv(PRIVATE / "clinical_variables.csv")
    coded = text.loc[signals].join(table[[*HISTORY, "cns_drug", "diagnoses_count"]])
    coded.to_csv(PRIVATE / "free_text_coding.csv")                 # for checking the keyword coding against the forms
    rows = []
    for name, label, family, kind, definition in VARIABLES:
        x = table[name].dropna()
        row = dict(variable=name, label=label, family=family, kind=kind, definition=definition, people=len(x))
        if kind == "binary":
            row.update(yes=int(x.sum()), no=int(len(x) - x.sum()), analysed=bool(min(x.sum(), len(x) - x.sum()) >= MINIMUM))
        else:
            row.update(distinct=int(x.nunique()), median=float(x.median()), low=float(x.min()), high=float(x.max()), analysed=bool(len(x) >= 30 and x.nunique() >= 4))
        rows.append(row)
    listing = pd.DataFrame(rows)
    TABLES.mkdir(parents=True, exist_ok=True)
    listing.to_csv(TABLES / "variables.csv", index=False)
    pd.set_option("display.width", 250, "display.max_rows", 100, "display.max_colwidth", 60)
    print(listing.drop(columns=["definition"]).to_string(index=False))
    print("\nrank correlation between the variables (absolute, median off-diagonal):", round(float(np.nanmedian(np.abs(table.corr(method="spearman").to_numpy())[np.triu_indices(table.shape[1], 1)])), 2))


if __name__ == "__main__":
    main()
