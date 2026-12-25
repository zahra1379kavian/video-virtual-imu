"""Experiment 22, step e. Statistics on the leave-pair-out outcomes of step d (see PLAN.md).

Per clinical variable, test set and arm:
  concordance of each signal set, one-sided p against the shuffled clinical table, the shuffles' 95th percentile
  round two minus baseline: 95% interval from resampling people (models not refitted), jackknife-over-people t test
  (for a yes/no variable DeLong's test up to small-sample terms), share of shuffles with a difference at least as large
Corrections: Benjamini-Hochberg and Holm within the family of 35 clinical variables (8 context variables separately);
the grid of single tests as one family.
Overall: mean concordance over the clinical variables, with the same three devices applied to the mean.

    ~/fall_project/.venv/bin/python e_statistics.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t as student

from b_clinical import CLINICAL_FAMILIES, VARIABLES

CLAUDE_TRY = Path(__file__).resolve().parents[2]
PRIVATE = CLAUDE_TRY / "private/clinical_information"
TABLES = CLAUDE_TRY / "tables/22_clinical_information"
MINE, BASE = "a40v2_oe", "gvhmr_wimusim"
DRAWS = 10000
SEED = 20261224
INFO = pd.DataFrame(VARIABLES, columns=["variable", "label", "family", "kind", "definition"]).set_index("variable")
TEST_NAMES = {"all_tests": "All six tests", "walking": "6-min walk", "turn_360": "360° turn", "sit_to_stand": "5× sit-to-stand", "tug": "TUG",
              "sway_eyes_open": "Sway, eyes open", "sway_eyes_closed": "Sway, eyes closed"}


def adjust(p, method):
    """Benjamini-Hochberg ('bh') or Holm adjusted p-values; NaN entries are left out of the family."""
    p = np.asarray(p, float)
    out = np.full(p.shape, np.nan)
    keep = np.flatnonzero(np.isfinite(p))
    if not len(keep):
        return out
    order = keep[np.argsort(p[keep])]
    m = len(order)
    if method == "bh":
        values = np.minimum.accumulate((p[order] * m / np.arange(1, m + 1))[::-1])[::-1]
    else:
        values = np.maximum.accumulate(p[order] * (m - np.arange(m)))
    out[order] = np.minimum(values, 1)
    return out


def symmetric(pairs):
    """Upper-triangle pair outcomes -> (outcome with 0 where there is no pair, indicator of a pair), both symmetric."""
    valid = np.isfinite(pairs)
    value = np.where(valid, pairs, 0.).astype(float)
    return value + np.swapaxes(value, -1, -2), (valid | np.swapaxes(valid, -1, -2)).astype(float)


def weighted(value, valid, weights):
    """Concordance when person i counts weights[..., i] times. weights: draws x people."""
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.einsum("bi,ij,bj->b", weights, value, weights) / np.einsum("bi,ij,bj->b", weights, valid, weights)


def jackknife(difference, valid, cohort):
    """t test of a concordance difference with people as the unit. difference = outcome(A) - outcome(B), symmetric."""
    m = int(cohort.sum())
    weights = np.ones((m, len(cohort))) * cohort
    weights[np.arange(m), np.flatnonzero(cohort)] = 0
    left_out = weighted(difference, valid, weights)
    estimate = float(weighted(difference, valid, cohort[None].astype(float))[0])
    se = float(np.sqrt((m - 1) / m * ((left_out - left_out.mean()) ** 2).sum()))
    if not np.isfinite(se) or se < 1e-12:
        return estimate, se, (1. if abs(estimate) < 1e-12 else np.nan)
    return estimate, se, float(2 * student.sf(abs(estimate) / se, m - 1))


def load(prefix):
    out = {}
    for key in (MINE, BASE, "worn"):
        path = PRIVATE / f"{prefix}_{key}.npz"
        if path.exists():
            with np.load(path, allow_pickle=False) as f:
                out[key] = {k: f[k] for k in f.files}
    return out


def compare(a, b, rng, shuffled=True, worn=None):
    """One row per test set, arm and variable. a, b: outputs of step d for round two and baseline."""
    variables, testsets, arms = list(a["variables"]), list(a["testsets"]), list(a["arms"])
    rows, resampled = [], {}
    for i, testset in enumerate(testsets):
        base = np.isfinite(a["pairs"][i, 0]).any(axis=(0, 1)) | np.isfinite(a["pairs"][i, 0]).any(axis=(0, 2))       # people of this test set
        counts = rng.multinomial(int(base.sum()), base / base.sum(), size=DRAWS).astype(float)                       # the same draws for every variable
        for j, arm in enumerate(arms):
            for v, name in enumerate(variables):
                va, valid = symmetric(a["pairs"][i, j, v])
                vb, valid_b = symmetric(b["pairs"][i, j, v])
                assert (valid == valid_b).all(), "the two sets were not scored on the same pairs"
                if not valid.any():
                    continue
                cohort = valid.any(0)
                one = cohort[None].astype(float)
                ca, cb = float(weighted(va, valid, one)[0]), float(weighted(vb, valid, one)[0])
                boot_a, boot_b = weighted(va, valid, counts), weighted(vb, valid, counts)
                estimate, se, p = jackknife(va - vb, valid, cohort)
                assert abs(estimate - (ca - cb)) < 1e-9
                row = dict(testset=testset, test=TEST_NAMES[testset], arm=arm, variable=name, label=INFO.label[name], family=INFO.family[name], kind=INFO.kind[name],
                           people=int(cohort.sum()), pairs=int(valid.sum() / 2), round_two=ca, baseline=cb, difference=ca - cb,
                           round_two_low=np.nanquantile(boot_a, .025), round_two_high=np.nanquantile(boot_a, .975),
                           baseline_low=np.nanquantile(boot_b, .025), baseline_high=np.nanquantile(boot_b, .975),
                           difference_low=np.nanquantile(boot_a - boot_b, .025), difference_high=np.nanquantile(boot_a - boot_b, .975),
                           difference_se=se, p_difference=p)
                if shuffled:
                    sa, sb = a["concordance"][i, j, v, 1:], b["concordance"][i, j, v, 1:]
                    assert abs(a["concordance"][i, j, v, 0] - ca) < 1e-9 and abs(b["concordance"][i, j, v, 0] - cb) < 1e-9
                    row.update(p_round_two=(1 + (sa >= ca - 1e-12).sum()) / (1 + len(sa)), p_baseline=(1 + (sb >= cb - 1e-12).sum()) / (1 + len(sb)),
                               shuffled_mean=float(np.mean(np.r_[sa, sb])), shuffled_05=float(np.quantile(np.r_[sa, sb], .05)), shuffled_95=float(np.quantile(np.r_[sa, sb], .95)),
                               shuffled_difference_share=(1 + (np.abs(sa - sb) >= abs(ca - cb) - 1e-12).sum()) / (1 + len(sa)),
                               shuffled_difference_95=float(np.quantile(np.abs(sa - sb), .95)))
                if worn is not None and j < 3:
                    vw, valid_w = symmetric(worn["pairs"][i, j, v])
                    if valid_w.any():
                        row.update(worn=float(weighted(vw, valid_w, valid_w.any(0)[None].astype(float))[0]), worn_people=int(valid_w.any(0).sum()))
                        if shuffled:
                            sw = worn["concordance"][i, j, v, 1:]
                            row["p_worn"] = (1 + (sw >= row["worn"] - 1e-12).sum()) / (1 + len(sw))
                rows.append(row)
                resampled[testset, arm, name] = (boot_a, boot_b)
    return pd.DataFrame(rows), resampled


def correct(table, columns):
    """Adjusted p-values within each test set and arm: clinical variables as one family, context variables as another."""
    table = table.copy()
    clinical = table.family.isin(CLINICAL_FAMILIES)
    for column in columns:
        for method in ("bh", "holm"):
            table[f"{column}_{method}"] = np.nan
        for _, index in table.groupby(["testset", "arm", clinical]).groups.items():
            for method in ("bh", "holm"):
                table.loc[index, f"{column}_{method}"] = adjust(table.loc[index, column], method)
    return table


def overall(table, resampled, a, b):
    """Mean concordance over groups of variables, per test set and arm."""
    variables, testsets, arms = list(a["variables"]), list(a["testsets"]), list(a["arms"])
    groups = {"All clinical variables": CLINICAL_FAMILIES, **{f: [f] for f in CLINICAL_FAMILIES}, "Person and body size (context)": ["Person and body size"]}
    rows = []
    for (testset, arm), part in table.groupby(["testset", "arm"], sort=False):
        i, j = testsets.index(testset), arms.index(arm)
        for group, families in groups.items():
            names = part[part.family.isin(families)].variable.tolist()
            if not names:
                continue
            where = [variables.index(n) for n in names]
            boot = np.stack([np.stack(resampled[testset, arm, n]) for n in names])                 # variables x 2 x draws
            mean_boot = np.nanmean(boot, axis=0)
            sa, sb = a["concordance"][i, j, where].mean(0), b["concordance"][i, j, where].mean(0)   # draw 0 = observed
            rows.append(dict(testset=testset, test=TEST_NAMES[testset], arm=arm, group=group, variables=len(names), round_two=sa[0], baseline=sb[0], difference=sa[0] - sb[0],
                             difference_low=np.nanquantile(mean_boot[0] - mean_boot[1], .025), difference_high=np.nanquantile(mean_boot[0] - mean_boot[1], .975),
                             round_two_low=np.nanquantile(mean_boot[0], .025), round_two_high=np.nanquantile(mean_boot[0], .975),
                             baseline_low=np.nanquantile(mean_boot[1], .025), baseline_high=np.nanquantile(mean_boot[1], .975),
                             p_round_two=(1 + (sa[1:] >= sa[0] - 1e-12).sum()) / len(sa), p_baseline=(1 + (sb[1:] >= sb[0] - 1e-12).sum()) / len(sb),
                             shuffled_mean=float(np.r_[sa[1:], sb[1:]].mean()), shuffled_95=float(np.quantile(np.r_[sa[1:], sb[1:]], .95)),
                             shuffled_difference_share=(1 + (np.abs(sa[1:] - sb[1:]) >= abs(sa[0] - sb[0]) - 1e-12).sum()) / len(sa),
                             shuffled_difference_95=float(np.quantile(np.abs(sa[1:] - sb[1:]), .95)),
                             difference_bootstrap_p=float(min(1, 2 * min(((mean_boot[0] - mean_boot[1]) <= 0).mean(), ((mean_boot[0] - mean_boot[1]) >= 0).mean())))))
    return pd.DataFrame(rows)


def main():
    TABLES.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    main_run = load("main")
    table, resampled = compare(main_run[MINE], main_run[BASE], rng, worn=main_run.get("worn"))
    table = correct(table, ["p_round_two", "p_baseline", "p_difference", "shuffled_difference_share"])
    # the grid of single tests as one family of clinical variables (primary arm)
    grid = table.testset.ne("all_tests") & table.arm.eq("encoder+features") & table.family.isin(CLINICAL_FAMILIES)
    for column in ["p_round_two", "p_baseline", "p_difference"]:
        table[f"{column}_bh_grid"] = np.nan
        table.loc[grid, f"{column}_bh_grid"] = adjust(table.loc[grid, column], "bh")
    table.to_csv(TABLES / "concordance_all.csv", index=False)
    primary = table[table.testset.eq("all_tests") & table.arm.eq("encoder+features")]
    primary.to_csv(TABLES / "primary.csv", index=False)
    summary = overall(table, resampled, main_run[MINE], main_run[BASE])
    summary.to_csv(TABLES / "overall.csv", index=False)

    # post hoc: ordered clinical variables with sex, age, height and weight removed
    adjusted_run = load("adjusted")
    if MINE in adjusted_run and BASE in adjusted_run:
        adjusted, again = compare(adjusted_run[MINE], adjusted_run[BASE], rng, worn=adjusted_run.get("worn"))
        adjusted = correct(adjusted, ["p_round_two", "p_baseline", "p_difference", "shuffled_difference_share"])
        adjusted.to_csv(TABLES / "adjusted.csv", index=False)
        overall(adjusted, again, adjusted_run[MINE], adjusted_run[BASE]).to_csv(TABLES / "adjusted_overall.csv", index=False)

    # sensitivity: penalty and the figure's logistic model, observed values only
    parts = []
    for prefix, name in [("penalty_0.04", "ridge regression, penalty 0.04"), ("penalty_400", "ridge regression, penalty 400"), ("logistic", "figure's logistic model (yes/no variables)")]:
        run = load(prefix)
        if MINE in run and BASE in run:
            part, _ = compare(run[MINE], run[BASE], rng, shuffled=False)
            parts.append(part.assign(model=name))
    if parts:
        sensitivity = pd.concat(parts, ignore_index=True)
        reference = table.set_index(["testset", "arm", "variable"])
        keys = pd.MultiIndex.from_frame(sensitivity[["testset", "arm", "variable"]])
        sensitivity["primary_round_two"] = reference.round_two.reindex(keys).to_numpy()
        sensitivity["primary_baseline"] = reference.baseline.reindex(keys).to_numpy()
        sensitivity["primary_difference"] = reference.difference.reindex(keys).to_numpy()
        sensitivity.to_csv(TABLES / "sensitivity.csv", index=False)

    pd.set_option("display.width", 260, "display.max_rows", 200, "display.max_colwidth", 44)
    show = primary[["label", "people", "round_two", "baseline", "worn", "p_round_two_bh", "p_baseline_bh", "difference", "difference_low", "difference_high", "p_difference", "p_difference_bh", "shuffled_difference_share"]]
    print("PRIMARY: all six tests, encoder + features"); print(show.round(3).to_string(index=False))
    print("\nOVERALL (all six tests)"); print(summary[summary.testset.eq("all_tests")].drop(columns=["testset", "test"]).round(3).to_string(index=False))
    if MINE in adjusted_run and BASE in adjusted_run:
        part = adjusted[adjusted.testset.eq("all_tests") & adjusted.arm.eq("encoder+features")]
        print("\nPOST HOC: sex, age, height and weight removed (all six tests, encoder + features)")
        columns = ["label", "people", "round_two", "baseline", "worn", "p_round_two_bh", "p_baseline_bh", "difference", "difference_low", "difference_high", "p_difference", "p_difference_bh"]
        print(part[[c for c in columns if c in part]].round(3).to_string(index=False))
    clinical = primary[primary.family.isin(CLINICAL_FAMILIES)]
    print("\nclinical variables above chance after correction (BH 5%): round two", int((clinical.p_round_two_bh < .05).sum()), " baseline", int((clinical.p_baseline_bh < .05).sum()),
          " both", int(((clinical.p_round_two_bh < .05) & (clinical.p_baseline_bh < .05)).sum()), "of", len(clinical))
    print("differences: unadjusted p < 0.05:", int((clinical.p_difference < .05).sum()), " after BH:", int((clinical.p_difference_bh < .05).sum()),
          " smallest p", round(float(clinical.p_difference.min()), 4), " median half-width of the interval", round(float(((clinical.difference_high - clinical.difference_low) / 2).median()), 3))


if __name__ == "__main__":
    main()
