"""Feature-level paired calibration value and targeted use of a limited IMU budget."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fusion_workflow import *
import simulate_track_imu as run  # the extension's run.py, loaded here first: this folder also has a run.py (Stage 1), and Stage 7 would otherwise pick that one up

assert Path(run.__file__).parent == EXT
from scipy.stats import spearmanr

DIR = STAGES[9]


def disagreement(row):
    """How far two cameras disagree on the same body site (metres RMS, 0.1-2 Hz), from the corrected Stage 7 tracks."""
    import importlib.util, warnings

    spec = importlib.util.spec_from_file_location(
        "fusion", STAGE_CODE[7] / "fuse_body_and_tracks.py"
    )
    fusion = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fusion)
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    errors = list(fusion.camera_pairs(row))
    return {k: row[k] for k in CLIP_KEYS} | dict(
        video_disagreement=np.median(errors) if errors else np.nan,
        paired_site_measurements=len(errors),
    )


def main(reuse=False):
    p = pd.read_csv(
        STAGES[8] / "participant_intervals.csv.gz", dtype={k: str for k in FEATURE_KEYS}
    ).fillna({k: "" for k in FEATURE_KEYS})
    atlas = csv(OLD / "feature_agreement.csv").query(
        "cohort=='all' and support=='common' and method=='lk' and atlas_eligible"
    )
    atlas = atlas[pd.to_numeric(atlas.icc, errors="coerce").notna()]
    p = p.merge(atlas[KEYS], on=KEYS, validate="many_to_one")
    dis = (
        pd.read_csv(DIR / "camera_disagreement.csv")
        if reuse
        else pd.DataFrame(pool_map(disagreement, catalog().to_dict("records")))
    )
    dis.to_csv(DIR / "camera_disagreement.csv", index=False)
    dis["within_task_percentile"] = dis.groupby(
        ["task", "condition"]
    ).video_disagreement.rank(pct=True)
    priority = (
        dis.groupby(["subject", "task", "condition"])
        .within_task_percentile.mean()
        .groupby("subject")
        .mean()
    )
    priority.rename("disagreement_percentile").to_csv(DIR / "participant_priority.csv")
    ranking = priority.sort_values(ascending=False, na_position="last").index.tolist()
    rng = np.random.default_rng(912)
    budgets = (5, 10, 15)
    random_orders = [rng.permutation(ranking) for _ in range(1000)]
    vals = []
    allocation = []
    aggregate = {b: np.zeros(len(random_orders)) for b in budgets}
    for cohort in ["evaluation", "all"]:
        for key, g in (p if cohort == "all" else p[p.cohort == cohort]).groupby(KEYS):
            g = g.dropna(subset=["point", "real"])
            n = len(g)
            rho = (
                spearmanr(g.point, g.real).statistic
                if n >= 3 and min(g.point.nunique(), g.real.nunique()) > 1
                else np.nan
            )
            equiv = (
                1 / max(0, 1 - rho**2)
                if np.isfinite(rho) and abs(rho) < 1 - 1e-12
                else np.inf
                if np.isfinite(rho)
                else np.nan
            )
            vals.append(
                dict(zip(KEYS, key))
                | dict(cohort=cohort, n=n, rho=rho, relative_value=equiv)
            )
            if cohort != "all" or n < 3 or g.real.std() <= 1e-12:
                continue
            err = ((g.point - g.real) / g.real.std()).set_axis(g.subject)
            vector = err.reindex(ranking).fillna(0.0).to_numpy()
            ids = {s: i for i, s in enumerate(ranking)}
            rnd = np.array([[ids[s] for s in order] for order in random_orders])
            for b in budgets:
                # Compare population mean with the camera replaced by the worn measurement only in selected people.
                top = abs(vector[b:].sum() / n)
                draws = abs((vector.sum() - vector[rnd[:, :b]].sum(1)) / n)
                aggregate[b] += draws
                allocation.append(
                    dict(zip(KEYS, key))
                    | dict(
                        n=n,
                        budget=b,
                        targeted_error=top,
                        random_error=draws.mean(),
                        fraction_random_better=np.mean(draws < top),
                    )
                )
    pd.DataFrame(vals).to_csv(DIR / "feature_value.csv", index=False)
    a = pd.DataFrame(allocation)
    a.to_csv(DIR / "imu_allocation.csv", index=False)
    stats = []
    for b, g in a.groupby("budget"):
        draws = aggregate[b] / len(g)
        observed = g.targeted_error.mean()
        stats.append(
            dict(
                budget=b,
                features=len(g),
                targeted_error=observed,
                random_error=draws.mean(),
                random_p025=np.quantile(draws, 0.025),
                random_p975=np.quantile(draws, 0.975),
                fraction_random_as_good=np.mean(draws <= observed),
            )
        )
    scores = pd.DataFrame(stats)
    scores.to_csv(DIR / "allocation_summary.csv", index=False)
    print(scores.to_string(index=False))


if __name__ == "__main__":
    main("--use-saved-disagreement" in sys.argv)
