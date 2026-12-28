"""Cross-check reviewer results against source tables and record a run manifest."""

import hashlib
import json
import platform
import subprocess
import sys
from unittest.mock import patch

import clinical_heatmap as heat
import numpy as np
import pandas as pd
import scipy
import study
import vimu
from PIL import Image
from scipy.stats import spearmanr

import clinical_fdr
from review_data import HERE, LOCAL, METHODS, OUT, PLOTS, REF, K, paired
from wavesensitivity import METRICS, reference


def read(stem):
    return pd.read_csv(OUT / (stem + ".csv"), dtype={k: str for k in K})


def verify_errors():
    a = read("03_limits")
    assert len(a) == 162 and a.paper_key.sum() == 142
    lookup = a.fillna("").set_index([*K, "method"], verify_integrity=True)
    for k, group in paired(extended=True).groupby(K):
        for m in METHODS:
            r = lookup.loc[(*k, m)]
            diff = (group[m] - group.worn).to_numpy()
            assert len(diff) == r.n
            np.testing.assert_allclose([r.bias, r.mae], [diff.mean(), abs(diff).mean()], atol=1e-12)
            np.testing.assert_allclose(
                [r.loa_low, r.loa_high], diff.mean() + np.array([-1.96, 1.96]) * diff.std(ddof=1), atol=1e-12
            )
    d = read("03_walking_mdc")
    assert d.task.eq("walk").all() and len(d) == 108 and d.n.min() >= 10
    np.testing.assert_allclose(d.split_mdc95, 1.96 * np.sqrt(2) * d.split_sem, atol=1e-12)
    assert d.splits.eq(200).all()
    for table in ["04_mae_differences", "04_rmse_differences"]:
        g = read(table)
        np.testing.assert_allclose(g.change, g.mean_b - g.mean_a, atol=1e-12)
        assert g.change.isna().eq(g[["n_a", "n_b"]].min(axis=1).lt(3)).all()
        assert g.lo.isna().eq(g.hi.isna()).all()
        assert g[g.n_shared.gt(0)].split.eq("camera").all()
    print("3–4  All limits, repeatability formulas and group contrasts checked.")


def verify_sensitivity():
    cat = study.cohort()
    for folder, suffix in [
        ("mounts/-3", ".npz"),
        ("mounts/3", ".npz"),
        ("offsets", ".pkl"),
        ("mount_scores", ".pkl"),
    ]:
        assert all((LOCAL / folder / (cid + suffix)).is_file() for cid in cat.clip_id)
    # The matched source grid has no standing foot scores.
    source = reference().index.to_frame(index=False)
    source["site"] = source.site.map(dict(enumerate(vimu.NAMES)))
    expected = set()
    for level in ["site", "region"]:
        fields = ["task", "signal", level, "band"]
        for task, signal, location, band in (
            source[fields].drop_duplicates().itertuples(index=False, name=None)
        ):
            expected.add((task, signal, level, location, band))
            expected.add(("all", signal, level, location, band))
    for name, field, settings in [
        ("offset", "offset_samples", {-8, -4, -2, 0, 2, 4, 8}),
        ("mount", "cm", {-3, 0, 3}),
    ]:
        w = read("05_" + name + "_waves")
        k = ["task", "signal", "level", "location", "band"]
        assert set(w[field]) == settings and not w.duplicated([field, *k]).any()
        for _, rows in w.groupby(field):
            assert set(rows.set_index(k).index) == expected
        ref = w[w[field].eq(0)].set_index(k)
        assert ref.index.is_unique
        aligned = w.join(ref, on=k, rsuffix="_base", validate="many_to_one")
        assert aligned.windows.eq(aligned.windows_base).all() and aligned.clips.eq(aligned.clips_base).all()
        for m in ["r", "rmse"]:
            np.testing.assert_allclose(aligned["delta_" + m], aligned[m] - aligned[m + "_base"], atol=1e-12)
    assert w[w.signal.eq("gyr")].delta_r.eq(0).all()
    nominal = w[w.cm.eq(0) & w.task.eq("all") & w.level.eq("region")].rename(columns={"location": "region"})
    index = ["signal", "region", "band"]
    base = pd.read_csv(study.OUT / "anchor/waves.csv")
    pd.testing.assert_frame_equal(
        nominal.set_index(index)[METRICS].sort_index(),
        base[base.method.eq(REF)].set_index(index)[METRICS].sort_index(),
        atol=1e-12,
        rtol=0,
    )
    baseline = pd.read_csv(study.OUT / "anchor/entries_keys.csv")
    keys = ["group", "feature", "side", "axis"]

    def ordered(t):
        return (
            t[t.method.eq(REF)]
            .fillna("")
            .set_index(keys, verify_integrity=True)
            .sort_index()[["n", "rho", "icc"]]
        )

    pd.testing.assert_frame_equal(
        ordered(read("05_mount_entries_keys")), ordered(baseline), atol=1e-12, rtol=0
    )
    assert read("05_mount_support").iloc[0].retained == 7955
    print(
        "5    All 969 jobs, matched windows, zero changes, original waveform scores and 71 feature keys checked."
    )


def bh(p):
    order = np.argsort(p)
    ranked = p[order] * len(p) / np.arange(1, len(p) + 1)
    return np.minimum.accumulate(ranked[::-1])[::-1].clip(0, 1)[np.argsort(order)]


def verify_clinical():
    table = read("06_clinical")
    assert len(table) == 784 and table.permutations.eq(clinical_fdr.DRAWS).all()
    np.testing.assert_allclose((table.extreme + 1) / (table.defined + 1), table.p)
    np.testing.assert_allclose(bh(table.p.to_numpy()), table.q_joint)
    assert table.survives_joint.eq(table.q_joint.le(0.05)).all()
    for method, t in table.groupby("method"):
        np.testing.assert_allclose(bh(t.p.to_numpy()), t.q_map)
        assert t.survives_map.eq(t.q_map.le(0.05)).all()
        jobs, rho, _ = clinical_fdr.inputs(method)
        got = t.pivot(index=["group", "feature"], columns="clinical", values="rho")
        np.testing.assert_allclose(got.loc[rho.index, rho.columns], rho, atol=1e-12, rtol=0)
        # A separate unvectorized calculation for a two-side statistic with unequal coverage.
        job = next(j for j in jobs if j[1] == ("walking", "gait_speed"))
        with patch.object(clinical_fdr, "DRAWS", 37):
            result = clinical_fdr.test_entry(job)
        _, _, x, y, obs, seed = job
        use = np.isfinite(x).any(0)
        n = int(use.sum())
        ix = np.random.default_rng(seed).permuted(np.broadcast_to(np.arange(n), (37, n)), axis=1)
        simulated = [
            np.mean([spearmanr(a[use], y[0, use][j], nan_policy="omit").statistic for a in x]) for j in ix
        ]
        assert result[0]["extreme"] == (np.abs(simulated) >= abs(obs[0]) - 1e-12).sum()
    print(
        "6    All clinical correlations, p-value counts, both BH families and two shuffle spot checks passed."
    )


def verify_failures():
    worst = pd.read_csv(LOCAL / "07_worst_clips.csv")
    assert worst.plotted.sum() == 4 and worst[worst.plotted]["rank"].eq(1).all()
    wave = pd.read_pickle(study.PRIVATE / (REF + "_waves.pkl"))
    scores = wave[wave.site.eq(0) & wave.band.eq("full") & wave.signal.eq("acc")]
    for name, part in scores.groupby("task"):
        np.testing.assert_allclose(worst[worst.task.eq(name)][REF], part.r.nsmallest(3))
    assert read("07_failure_summary").clips.sum() == 968
    pd.testing.assert_frame_equal(
        read("07_pauses").drop(columns="people"), pd.read_csv(study.FOLLOW / "physics_pauses.csv")
    )
    c = read("08_retest_coverage")
    assert c.clips.sum() == 969 and c.people_multiple_worn_recordings.sum() == 0
    assert c.loc[c.task.ne("walk"), "max_people_repeat_key"].max() < 10
    print("7–8  Worst ranks, the pause table and repeat coverage checked.")


def record(gp):
    def checksum(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    scripts = sorted([*HERE.glob("*.py"), HERE / "run.sh"])
    products = sorted([*OUT.glob("*.csv"), *PLOTS.glob("*.png")])
    for table in OUT.glob("*.csv"):
        assert not {"subject", "clip_id"}.intersection(pd.read_csv(table, nrows=0).columns)
    assert len(list(PLOTS.glob("*.png"))) == 5
    for path in PLOTS.glob("*.png"):
        with Image.open(path) as image:
            assert image.width > 1000 and image.height > 450
            image.verify()
    sources = [
        heat.CLINICAL,
        vimu.PRIVATE / "catalog.csv",
        study.FOLLOW / "all_entries_keys.csv",
        study.FOLLOW / "physics_pauses.csv",
        study.FOLLOW / "private/all_waves.pkl",
        *(study.PRIVATE / (m + "_waves.pkl") for m in METHODS),
    ]
    manifest = {
        "git_revision": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "device": "CPU",
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "simulator_torch": subprocess.check_output(
            [gp, "-c", "import torch; print(torch.__version__)"], text=True
        ).strip(),
        "input_sha256": {p.name: checksum(p) for p in sources},
        "files_sha256": {str(p.relative_to(HERE)): checksum(p) for p in scripts + products},
    }
    (LOCAL / "verified.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(
        len(products),
        "aggregate tables and PNGs verified. Checksums written to private/reviewer_checks/verified.json.",
    )


if __name__ == "__main__":
    verify_errors()
    verify_sensitivity()
    verify_clinical()
    verify_failures()
    record(sys.argv[1])
