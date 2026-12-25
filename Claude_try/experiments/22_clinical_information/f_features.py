"""Experiment 22, step f. The interpretable layer: single movement features against the clinical variables.

Descriptive (PLAN.md). No model is fitted.
  1  which features each signal set provides (present in 75% of the people who did the test), and which are lost
  2  for every feature both sets provide and every clinical variable: Spearman correlation across people in each set
     and for the worn sensors; how similarly the two sets rank people on the feature itself
  3  per clinical variable: mean absolute correlation over the shared features, round two minus baseline, with an
     interval from resampling people
  4  named, clinically established measures against the main outcomes, with an interval for the difference

    ~/fall_project/.venv/bin/python f_features.py
"""
from pathlib import Path

import warnings

import numpy as np
import pandas as pd
from scipy.stats import rankdata, t as student

from a_trace_signals import SETS
from b_clinical import CLINICAL_FAMILIES, VARIABLES
from e_statistics import adjust, TEST_NAMES

CLAUDE_TRY = Path(__file__).resolve().parents[2]
PRIVATE = CLAUDE_TRY / "private/clinical_information"
TABLES = CLAUDE_TRY / "tables/22_clinical_information"
TASK_ROOT = Path.home() / "fall_project/classification_predictio_task"
KEYS = ["feature", "measure", "side", "axis", "signal_source", "movement_group"]      # names a measure in the virtual and the worn catalogue alike
TASKS = ["walking", "turn_360", "sit_to_stand", "tug", "sway_eyes_open", "sway_eyes_closed"]
INFO = pd.DataFrame(VARIABLES, columns=["variable", "label", "family", "kind", "definition"]).set_index("variable")
DRAWS = 4000
SEED = 20261224

# Established measures, named before any correlation of this experiment was computed. (test, feature, plain name, sign
# expected with worse function: +1 = larger in frailer people.)
NAMED = [
    ("walking", "gait_speed", "Gait speed", -1), ("walking", "stride_length", "Stride length", -1), ("walking", "cadence", "Cadence", -1),
    ("walking", "stride_time", "Stride time", +1), ("walking", "stride_time_cv", "Stride-time variability", +1), ("walking", "step_time_cv", "Step-time variability", +1),
    ("walking", "swing_time_gait_asymmetry", "Swing-time asymmetry", +1),
    ("tug", "tug_outward_walk_duration", "TUG: outward walk time", +1), ("tug", "tug_180_turn_duration", "TUG: 180° turn time", +1),
    ("turn_360", "turn_duration", "360° turn: duration", +1), ("turn_360", "turn_peak_angular_speed", "360° turn: peak turning speed", -1), ("turn_360", "turn_step_count", "360° turn: steps", +1),
    ("sit_to_stand", "rising_duration", "Chair rise: time to stand", +1), ("sit_to_stand", "rising_peak_trunk_angular_speed", "Chair rise: peak trunk speed", -1),
    ("sit_to_stand", "sit_to_stand_peak_vertical_velocity", "Chair rise: peak upward velocity", -1),
    ("sway_eyes_open", "sway_acceleration_rms_horizontal", "Sway size, eyes open", +1), ("sway_eyes_open", "sway_acceleration_path_length", "Sway path, eyes open", +1),
    ("sway_eyes_open", "sway_centroidal_frequency_horizontal", "Sway frequency, eyes open", +1),
    ("sway_eyes_closed", "sway_acceleration_rms_horizontal", "Sway size, eyes closed", +1), ("sway_eyes_closed", "sway_acceleration_path_length", "Sway path, eyes closed", +1),
    ("sway_eyes_closed", "sway_centroidal_frequency_horizontal", "Sway frequency, eyes closed", +1),
]
OUTCOMES = ["frailty_composite", "cfs", "fried", "gait_speed", "grip_for_sex", "falls", "age"]


def load(folder, modality):
    catalog = pd.read_csv(folder / "feature_catalog.csv")
    catalog = catalog[catalog.modality.eq(modality)].copy()
    catalog["key"] = catalog[KEYS].fillna("").astype(str).agg("|".join, axis=1)
    assert catalog.key.is_unique
    frame = pd.read_csv(folder / "subject_features.csv").set_index("subject")[catalog.feature_id].replace([np.inf, -np.inf], np.nan)
    frame.columns = catalog.key.to_numpy()
    return frame, catalog.set_index("key")


def people_by_test(folder, file):
    table = pd.read_csv(folder / file, usecols=["subject", "task"])
    return {task: sorted(group.subject) for task, group in table.groupby("task")}


def spearman(x, y):
    """Spearman correlation of every column of x with every column of y, pairwise complete. Returns rho, n."""
    rho, count = np.full((x.shape[1], y.shape[1]), np.nan), np.zeros((x.shape[1], y.shape[1]), dtype=int)
    for i in range(x.shape[1]):
        for j in range(y.shape[1]):
            keep = np.isfinite(x[:, i]) & np.isfinite(y[:, j])
            count[i, j] = keep.sum()
            if keep.sum() >= 20:
                a, b = rankdata(x[keep, i]), rankdata(y[keep, j])
                if a.std() > 0 and b.std() > 0:
                    rho[i, j] = np.corrcoef(a, b)[0, 1]
    return rho, count


def p_value(rho, n):
    with np.errstate(divide="ignore", invalid="ignore"):
        return 2 * student.sf(np.abs(rho) * np.sqrt((n - 2) / (1 - rho ** 2)), n - 2)


def ranks(frame):
    """Column ranks scaled to mean 0, missing values at the centre (as the models' median fill)."""
    r = frame.rank()
    return (r - r.mean()).fillna(0.).to_numpy()


def resampled_correlation(a, b, pick):
    """Pearson correlation of rank columns within resamples. a (n, F), b (n, V), pick (draws, n) -> (draws, F, V)."""
    out = np.empty((len(pick), a.shape[1], b.shape[1]), dtype=np.float32)
    for k, index in enumerate(pick):
        x, y = a[index], b[index]
        x = x - x.mean(0)
        y = y - y.mean(0)
        with np.errstate(invalid="ignore", divide="ignore"):
            out[k] = (x.T @ y) / np.outer(np.sqrt((x ** 2).sum(0)), np.sqrt((y ** 2).sum(0)))
    return out


def named_value(frame, catalog, test, feature):
    """One value per person for a named measure: where the catalogue has two sides, the mean of the ranks."""
    keys = catalog.index[(catalog.movement_group == test) & (catalog.feature == feature) & catalog.measure.fillna("mean").eq("mean")]
    if not len(keys):
        return None
    values = frame[keys]
    return values.iloc[:, 0] if len(keys) == 1 else values.rank().mean(axis=1).where(values.notna().any(axis=1))


def main():
    warnings.filterwarnings("ignore", message="Mean of empty slice")
    rng = np.random.default_rng(SEED)
    clinical = pd.read_csv(PRIVATE / "clinical_variables.csv", index_col=0)
    sets = {"round_two": load(SETS["a40v2_oe"]["local"], "virtual_imu"), "baseline": load(SETS["gvhmr_wimusim"]["local"], "virtual_imu"),
            "worn": load(TASK_ROOT / "algorithms/tabpfn_3_5/data", "imu")}
    tested = people_by_test(SETS["a40v2_oe"]["local"], "embeddings_imu_all15.csv")
    assert tested == people_by_test(SETS["gvhmr_wimusim"]["local"], "embeddings_imu_all15.csv")

    # 1 availability
    availability, shared = [], {}
    for test in TASKS:
        people = tested[test]
        need = .75 * len(people)
        have = {}
        for name in ("round_two", "baseline"):
            frame, catalog = sets[name]
            keys = catalog.index[catalog.movement_group == test]
            have[name] = set(keys[(frame.loc[people, keys].notna().sum() >= need).to_numpy()])
        shared[test] = sorted(have["round_two"] & have["baseline"])
        lost, gained = sorted(have["baseline"] - have["round_two"]), sorted(have["round_two"] - have["baseline"])
        catalog = sets["baseline"][1]
        availability.append(dict(test=TEST_NAMES[test], people=len(people), baseline=len(have["baseline"]), round_two=len(have["round_two"]), shared=len(shared[test]),
                                 only_baseline="; ".join(sorted({catalog.feature[k] for k in lost})), only_round_two="; ".join(sorted({sets["round_two"][1].feature[k] for k in gained})),
                                 people_with_value_baseline="; ".join(f"{catalog.feature[k]} {catalog.side[k] if isinstance(catalog.side[k], str) else ''}: {int(sets['baseline'][0].loc[people, k].notna().sum())}".replace(" :", ":") for k in lost),
                                 people_with_value_round_two="; ".join(f"{catalog.feature[k]} {catalog.side[k] if isinstance(catalog.side[k], str) else ''}: {int(sets['round_two'][0].loc[people, k].notna().sum())}".replace(" :", ":") for k in lost)))
    availability = pd.DataFrame(availability)
    availability.to_csv(TABLES / "feature_availability.csv", index=False)

    # 2 every shared feature against every clinical variable
    rows, summary = [], []
    for test in TASKS:
        people, keys = tested[test], shared[test]
        y = clinical.loc[people]
        rho, count = {}, {}
        for name in ("round_two", "baseline", "worn"):
            x = sets[name][0].reindex(index=people, columns=keys)
            rho[name], count[name] = spearman(x.to_numpy(float), y.to_numpy(float))
        a, b, w = (sets[name][0].reindex(index=people, columns=keys) for name in ("round_two", "baseline", "worn"))
        same = np.array([spearman(a[[k]].to_numpy(float), b[[k]].to_numpy(float))[0][0, 0] for k in keys])
        to_worn = {name: np.array([spearman(f[[k]].to_numpy(float), w[[k]].to_numpy(float))[0][0, 0] for k in keys]) for name, f in (("round_two", a), ("baseline", b))}
        catalog = sets["baseline"][1]
        for i, key in enumerate(keys):
            for j, variable in enumerate(clinical.columns):
                rows.append(dict(testset=test, test=TEST_NAMES[test], feature=catalog.feature[key], axis=catalog.axis[key], side=catalog.side[key], source=catalog.signal_source[key], key=key,
                                 variable=variable, label=INFO.label[variable], family=INFO.family[variable], people=int(count["round_two"][i, j]),
                                 rho_round_two=rho["round_two"][i, j], rho_baseline=rho["baseline"][i, j], rho_worn=rho["worn"][i, j],
                                 p_round_two=p_value(rho["round_two"][i, j], count["round_two"][i, j]), p_baseline=p_value(rho["baseline"][i, j], count["baseline"][i, j]),
                                 feature_agreement_between_sets=same[i], agreement_with_worn_round_two=to_worn["round_two"][i], agreement_with_worn_baseline=to_worn["baseline"][i]))
        # 3 mean absolute correlation over the shared features, with people resampled
        pick = rng.integers(len(people), size=(DRAWS, len(people)))
        boot = {name: np.abs(resampled_correlation(ranks(f), ranks(y), pick)) for name, f in (("round_two", a), ("baseline", b))}
        for j, variable in enumerate(clinical.columns):
            d = np.nanmean(boot["round_two"][:, :, j], axis=1) - np.nanmean(boot["baseline"][:, :, j], axis=1)
            summary.append(dict(testset=test, test=TEST_NAMES[test], variable=variable, label=INFO.label[variable], family=INFO.family[variable], features=len(keys),
                                round_two=np.nanmean(np.abs(rho["round_two"][:, j])), baseline=np.nanmean(np.abs(rho["baseline"][:, j])), worn=np.nanmean(np.abs(rho["worn"][:, j])),
                                difference=np.nanmean(np.abs(rho["round_two"][:, j])) - np.nanmean(np.abs(rho["baseline"][:, j])),
                                difference_low=np.quantile(d, .025), difference_high=np.quantile(d, .975)))
        summary.append(dict(testset=test, test=TEST_NAMES[test], variable="(all clinical)", label="Mean over the 35 clinical variables", family="all", features=len(keys),
                            round_two=np.nanmean(np.abs(rho["round_two"][:, :35])), baseline=np.nanmean(np.abs(rho["baseline"][:, :35])), worn=np.nanmean(np.abs(rho["worn"][:, :35])),
                            difference=np.nanmean(np.abs(rho["round_two"][:, :35])) - np.nanmean(np.abs(rho["baseline"][:, :35])),
                            difference_low=np.quantile(np.nanmean(boot["round_two"][:, :, :35], axis=(1, 2)) - np.nanmean(boot["baseline"][:, :, :35], axis=(1, 2)), .025),
                            difference_high=np.quantile(np.nanmean(boot["round_two"][:, :, :35], axis=(1, 2)) - np.nanmean(boot["baseline"][:, :, :35], axis=(1, 2)), .975)))
    assert list(clinical.columns[:35]) == [v[0] for v in VARIABLES if v[2] in CLINICAL_FAMILIES]
    table = pd.DataFrame(rows)
    family = table.family.isin(CLINICAL_FAMILIES)
    for name in ("round_two", "baseline"):
        table[f"q_{name}"] = np.nan
        table.loc[family, f"q_{name}"] = adjust(table.loc[family, f"p_{name}"], "bh")
    table.to_csv(TABLES / "feature_correlations.csv", index=False)
    summary = pd.DataFrame(summary)
    summary.to_csv(TABLES / "feature_correlation_summary.csv", index=False)

    # 4 named measures
    named = []
    for test, feature, plain, sign in NAMED:
        people = tested[test]
        values = {name: named_value(frame.loc[people], catalog, test, feature) for name, (frame, catalog) in sets.items()}
        for outcome in OUTCOMES:
            y = clinical.loc[people, outcome]
            row = dict(test=TEST_NAMES[test], measure=plain, feature=feature, expected_sign_with_worse_function=sign, outcome=INFO.label[outcome], variable=outcome)
            for name, x in values.items():
                if x is None:
                    row.update({f"rho_{name}": np.nan, f"people_{name}": 0})
                    continue
                keep = x.notna() & y.notna()
                row[f"people_{name}"] = int(keep.sum())
                row[f"rho_{name}"] = float(np.corrcoef(rankdata(x[keep]), rankdata(y[keep]))[0, 1]) if keep.sum() >= 20 else np.nan
            a, b = values["round_two"], values["baseline"]
            if a is not None and b is not None:
                keep = (a.notna() & b.notna() & y.notna()).to_numpy()
                row["people_both"] = int(keep.sum())
                if keep.sum() >= 20:
                    xa, xb, yy = a.to_numpy()[keep], b.to_numpy()[keep], y.to_numpy()[keep]
                    pick = rng.integers(keep.sum(), size=(DRAWS, keep.sum()))
                    draws = np.array([np.corrcoef(rankdata(xa[i]), rankdata(yy[i]))[0, 1] - np.corrcoef(rankdata(xb[i]), rankdata(yy[i]))[0, 1] for i in pick])
                    row.update(rho_round_two_same_people=float(np.corrcoef(rankdata(xa), rankdata(yy))[0, 1]), rho_baseline_same_people=float(np.corrcoef(rankdata(xb), rankdata(yy))[0, 1]),
                               difference_low=float(np.nanquantile(draws, .025)), difference_high=float(np.nanquantile(draws, .975)),
                               measure_agreement_between_sets=float(np.corrcoef(rankdata(xa), rankdata(xb))[0, 1]))
            named.append(row)
    named = pd.DataFrame(named)
    named.to_csv(TABLES / "named_measures.csv", index=False)

    pd.set_option("display.width", 250, "display.max_rows", 300, "display.max_colwidth", 70)
    print(availability.to_string(index=False))
    print("\nshared features: how similarly the two sets rank people on the same feature (Spearman), by test")
    one = table.drop_duplicates(["testset", "key"])
    print(one.groupby("test", sort=False).agg(features=("key", "size"), median_agreement=("feature_agreement_between_sets", "median"), share_above_0_9=("feature_agreement_between_sets", lambda s: (s > .9).mean()),
                                              with_worn_round_two=("agreement_with_worn_round_two", "median"), with_worn_baseline=("agreement_with_worn_baseline", "median")).round(2).to_string())
    part = table[family]
    print("\nfeature-by-variable correlations (35 clinical variables):", len(part), " correlation between the two sets' correlations:",
          round(float(part[["rho_round_two", "rho_baseline"]].corr().iloc[0, 1]), 3))
    print("pairs with q < 0.05: round two", int((part.q_round_two < .05).sum()), " baseline", int((part.q_baseline < .05).sum()), " both", int(((part.q_round_two < .05) & (part.q_baseline < .05)).sum()))
    print("\nmean absolute correlation over shared features, all clinical variables")
    print(summary[summary.variable.eq("(all clinical)")][["test", "features", "round_two", "baseline", "worn", "difference", "difference_low", "difference_high"]].round(3).to_string(index=False))
    show = named[named.variable.isin(["frailty_composite", "gait_speed", "falls"])]
    print("\nnamed measures"); print(show[["test", "measure", "outcome", "rho_worn", "rho_baseline", "people_baseline", "rho_round_two", "people_round_two", "difference_low", "difference_high", "measure_agreement_between_sets"]].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
