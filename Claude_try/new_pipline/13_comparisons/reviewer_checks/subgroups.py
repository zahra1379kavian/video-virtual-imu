"""4. Absolute errors in original units by participant characteristics and camera."""

from itertools import combinations

import clinical_heatmap as heat
import numpy as np
import pandas as pd
import study

from review_data import LOCAL, METHODS, PEOPLE, SEED, SOURCES, K, clips, paired, save

AID = LOCAL / "walking_aid.csv"
MIN_GROUP = 3


def labels(members):
    demo = pd.read_csv(heat.CLINICAL, usecols=["subject", "cfs", "slow_gait_0_8", "gait_speed"])
    demo = demo.set_index("subject", verify_integrity=True).loc[members]
    assert demo.notna().all().all()
    np.testing.assert_equal(demo.slow_gait_0_8.values, (demo.gait_speed < 0.8).values)
    flags = pd.DataFrame(
        {
            "cfs": np.where(demo.cfs.ge(4), "4+", "1-3"),
            "slow_gait_0_8": np.where(demo.slow_gait_0_8.eq(1), "yes", "no"),
        },
        index=demo.index,
    )
    if not AID.exists():
        pd.DataFrame({"walking_aid": ""}, index=demo.index).to_csv(AID)
    aid = pd.read_csv(AID, dtype=str).set_index("subject", verify_integrity=True)
    value = aid.walking_aid.str.strip().str.lower().replace({"0": "no", "1": "yes"})
    if value.notna().any():
        if not value.reindex(members).isin(["yes", "no"]).all():
            raise ValueError("Verified walking_aid status must be yes/no for every evaluation participant")
        flags["walking_aid"] = value
    return flags, demo.cfs


def compare(a, b, rng):
    """B minus A. A participant seen in two camera views gets the same bootstrap weight."""
    shared = len(a.index.intersection(b.index))
    delta = lo = hi = np.nan
    if min(len(a), len(b)) >= MIN_GROUP:
        delta = b.mean() - a.mean()
    if min(len(a), len(b)) >= 5:
        if shared:
            arr = pd.concat([a, b], axis=1).to_numpy()
            sample = arr[rng.integers(len(arr), size=(5000, len(arr)))]
            count = np.isfinite(sample).sum(1)
            ok = (count > 0).all(1)
            means = np.nansum(sample[ok], axis=1) / count[ok]
            diff = means[:, 1] - means[:, 0]
        else:
            diff = rng.choice(b.to_numpy(), (5000, len(b))).mean(1) - rng.choice(
                a.to_numpy(), (5000, len(a))
            ).mean(1)
        if len(diff) > 4750:
            lo, hi = np.quantile(diff, [0.025, 0.975])
    return {
        "n_a": len(a),
        "n_b": len(b),
        "n_shared": shared,
        "mean_a": a.mean() if len(a) >= MIN_GROUP else np.nan,
        "mean_b": b.mean() if len(b) >= MIN_GROUP else np.nan,
        "change": delta,
        "lo": lo,
        "hi": hi,
    }


def summarize(t, keys, splits, rows, contrasts, rng):
    for name, part in t.groupby(keys):
        for split in splits:
            groups = dict(list(part.groupby(split)))
            for method in METHODS:
                meta = dict(zip(keys, name), method=method, split=split)
                values = {}
                for level, frame in groups.items():
                    assert frame.subject.is_unique
                    error = frame.set_index("subject")[method]
                    values[level] = error
                    valid = len(frame) >= MIN_GROUP
                    rows.append(
                        dict(
                            meta,
                            level=level,
                            n=len(error),
                            clips=frame.clips.sum(),
                            mean_error=error.mean() if valid else np.nan,
                            median_error=error.median() if valid else np.nan,
                        )
                    )
                for a, b in combinations(values, 2):
                    contrasts.append(dict(meta, a=a, b=b, **compare(values[a], values[b], rng)))


def errors(t):
    t = t.copy()
    t[METHODS] = t[METHODS].sub(t.worn, axis=0).abs()
    return t


def main():
    people = paired(extended=True)
    raw = clips(people)
    flags, cfs = labels(sorted(people.subject.unique()))
    np.testing.assert_array_equal(people.cfs, people.subject.map(cfs))
    print({k: flags[k].value_counts().to_dict() for k in flags})
    by_person = errors(people.drop(columns="cfs").join(flags, on="subject", validate="many_to_one"))
    grouped = raw.groupby(["group", "paper_key", "camera", *PEOPLE])
    by_camera = errors(grouped[SOURCES].median().assign(clips=grouped.size()).reset_index())
    rng = np.random.default_rng(SEED)
    rows, contrasts = [], []
    keys = ["group", "paper_key", *K]
    summarize(by_person, keys, flags.columns, rows, contrasts, rng)
    summarize(by_camera, keys, ["camera"], rows, contrasts, rng)
    save(pd.DataFrame(rows), "04_feature_errors")
    save(pd.DataFrame(contrasts), "04_mae_differences")

    # A second error measure covers clips where the feature detector has little support.
    cat = study.cohort()[["clip_id", "subject", "task", "camera"]]
    waves = {}
    for m in METHODS:
        w = pd.read_pickle(study.PRIVATE / (m + "_waves.pkl"))
        select = w.site.eq(0) & w.signal.eq("acc") & w.band.eq("full")
        waves[m] = w[select].set_index(["clip_id", "subject", "task"], verify_integrity=True).rmse
    wave = pd.DataFrame(waves).dropna().reset_index().merge(cat, validate="one_to_one")
    rows, contrasts = [], []
    for key, splits in [([], flags.columns), (["camera"], ["camera"])]:
        grouped = wave.groupby(["task", "subject", *key])
        frame = grouped[METHODS].median().assign(clips=grouped.size()).reset_index().join(flags, on="subject")
        frame["unit"] = "m/s^2"
        summarize(frame, ["task", "unit"], splits, rows, contrasts, rng)
    save(pd.DataFrame(rows), "04_lumbar_rmse")
    save(pd.DataFrame(contrasts), "04_rmse_differences")


if __name__ == "__main__":
    main()
