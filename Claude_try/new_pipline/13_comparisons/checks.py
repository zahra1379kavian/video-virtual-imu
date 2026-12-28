"""Numerical controls for frames, scale, gravity, panel integrity and cohort restrictions."""

import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import resim
import vimu

from study import OUT, PANELS, PRINCIPAL, PRIVATE, REF, cohort


def ideal(which):
    from sensor_reconstruction.evaluation.route_comparison import sensor_layout

    from simulate import imusim

    # Use a fixed rest skeleton. All motion and expected readings are analytical.
    cid = vimu.catalog("development").clip_id.iloc[0]
    with np.load(vimu.CACHE / (cid + ".npz")) as d:
        rest, parents = d["mot_rest"], d["mot_parents"]
    for sid in vimu.SITES:
        joint, r, rotation = resim.placement(sid, rest)
        assert sensor_layout.SENSORS[sid][1] == joint
        np.testing.assert_allclose(r, sensor_layout.offset(sid, rest))
        np.testing.assert_allclose(rotation.as_matrix(), sensor_layout.mounting(sid), atol=1e-12)
    t = np.arange(181) / 30
    vt = 1 + np.arange(512) / 128
    c = {"fs": 128.0, "video_t": vt, "t": vt}
    for omega in (0.0, 0.4):
        rot = np.zeros((len(t), 22, 3))
        rot[:, 0, 1] = t * omega
        m = {
            "rest": rest,
            "parents": parents,
            "rotations": rot,
            "translation": np.zeros_like(rot[:, 0]),
            "times": t,
        }
        if which == "imusim":
            result = imusim(c, m)
        else:
            from sensor_reconstruction import virtual_imu

            _, s, _, _ = virtual_imu.simulate(m, 128.0, 6.0, np.arange(769) / 128)
            result = {
                k: np.stack([s[sid][name][128:640] for sid in vimu.SITES])
                for k, name in [("acc", "acceleration"), ("gyr", "gyroscope")]
            }
        expected_a, expected_w = [], []
        for sid in vimu.SITES:
            joint, r, mount = resim.placement(sid, rest)
            radial = rest[joint] - rest[0] + r
            radial[1] = 0
            expected_a.append(mount.inv().apply([0, 9.80665, 0] - omega**2 * radial))
            expected_w.append(mount.inv().apply([0, omega, 0]))
        ea = abs(result["acc"] - np.array(expected_a)[:, None]).max()
        ew = abs(result["gyr"] - np.array(expected_w)[:, None]).max()
        print(which, "angular speed", omega, "max acceleration and gyro error", ea, ew)
        assert ea < 0.02 and ew < 0.01


def replay(which):
    """Read back a native and a recovered example without changing study predictions."""
    import torch

    import simulate

    data = cohort()
    examples = [
        data[data.motion_source.notna() & data.task.eq("walk")].iloc[0],
        data[data.motion_source.isna() & data.task.eq("sway")].iloc[0],
    ]
    torch.set_num_threads(1)
    torch.manual_seed(2026)

    def compare_cached(path, **new):
        with np.load(path) as stored:
            assert set(new) == set(stored)
            for name, value in new.items():
                np.testing.assert_allclose(value, stored[name], atol=1e-6, rtol=1e-6)

    if which == "wimusim":
        import world

        world.load_models()
        with patch.object(world, "write_npz", compare_cached):
            for row in examples:
                world.run(SimpleNamespace(**row.to_dict()))
    names = ["hi", "wsi"] if which == "imusim" else ["gs", "wham", "ws"]
    with patch.object(simulate, "write_npz", compare_cached):
        for row in examples:
            for name in names:
                simulate.one((name, row.to_dict()))
    print(which, "reproduced both cached examples")


def results():
    valid = set(cohort().clip_id)
    assert len(list((PRIVATE / "inputs").glob("*.npz"))) == 747
    for d in (PRIVATE / "world", *(PRIVATE / "signals" / m for m in ["wham", "gs", "ws", "hi", "wsi"])):
        assert {p.stem for p in d.glob("*.npz")} == valid, d
    for panel in PANELS:
        root = OUT / panel
        g = pd.read_csv(root / "groups.csv").set_index(["method", "group"])
        t = pd.read_csv(root / "entries.csv")
        w = pd.read_csv(root / "waves.csv").set_index(["method", "signal", "region", "band"]).sort_index()
        support = pd.read_csv(root / "availability.csv").query('task=="all"')
        changes = pd.read_csv(root / "feature_contrasts.csv")
        assert set(t.method) == set(PANELS[panel]) and len(t) == 54 * len(PANELS[panel])
        assert support.common_clip_keys.nunique() == 1
        assert (support.common_clip_keys <= support.paired_clip_keys).all()
        assert support.paper_clip_keys.eq(7955).all()
        assert support.worn_clip_keys.eq(10730).all()
        coverage = pd.read_csv(root / "waveform_coverage.csv")
        assert coverage.common_clips.eq(968).all()
        assert (coverage.common_windows == coverage.paper_windows).all()
        per_task = pd.read_csv(root / "waves_task.csv").query('region=="trunk"')
        per_task = per_task.set_index(["signal", "task", "band", "method"]).r
        keys = pd.read_csv(root / "entries_keys.csv")
        assert keys.n.between(10, 35).all()
        assert keys.groupby("method").size().nunique() == 1
        assert len(pd.read_csv(root / "entries_missing_keys.csv")) + len(keys) // len(PANELS[panel]) == 71
        for m in PANELS[panel]:
            for f in ["rho", "icc"]:
                a = t[t.method.eq(m)][f].dropna()
                assert len(a) == g.loc[(m, "all"), "entries"]
                np.testing.assert_allclose(a.mean(), g.loc[(m, "all"), f], atol=1e-12)
        for r in changes.itertuples():
            if r.first != "interaction":
                diff = g.loc[(r.first, r.group), r.metric] - g.loc[(r.second, r.group), r.metric]
                np.testing.assert_allclose(diff, r.delta, atol=1e-12)
        if panel == "anchor":
            continue
        pairs = pd.read_csv(root / "trunk_task_contrasts.csv")
        for row in pairs.itertuples():
            if row.first == "interaction":
                continue
            k = (row.signal, row.task, row.band)
            np.testing.assert_allclose(
                per_task.loc[(*k, row.first)] - per_task.loc[(*k, row.second)], row.delta, atol=1e-12
            )
        marginal = pd.read_csv(root / "pairwise_support.csv")
        np.testing.assert_allclose(marginal.reference - marginal.alternative, marginal.delta, atol=1e-12)
        for subset in ("all", "moving", "standing"):
            a = t[t.rho.notna()]
            if subset != "all":
                a = a[a.group.str.startswith("sway") == (subset == "standing")]
            for m in PANELS[panel]:
                assert len(a[a.method.eq(m)]) == g.loc[(m, subset), "entries"]
        ref = (
            pd.read_csv(OUT / "anchor" / "waves.csv")
            .query("method==@REF")
            .set_index(["method", "signal", "region", "band"])
        )
        pd.testing.assert_frame_equal(ref.sort_index(), w.loc[[REF]].sort_index(), atol=1e-12, rtol=0)
        p = pd.read_csv(root / "principal.csv")
        assert set(p.method) == set(PRINCIPAL[panel]) and len(p) == 2 * len(PRINCIPAL[panel])
        assert (p.valid_draws > 1900).all()
        for r in p.itertuples():
            if r.metric == "rho":
                target = g.loc[(r.method, "all"), "rho"]
            else:
                target = w.loc[(r.method, "acc", "trunk", "mid"), "r"]
            np.testing.assert_allclose(target, r.alternative, atol=1e-12)
            np.testing.assert_allclose(r.reference - r.alternative, r.delta, atol=1e-12)
        if panel == "external":
            counts = pd.read_csv(root / "support_summary.csv").set_index("mask")
            joint = counts.loc["joint"]
            assert joint.people == 35 and joint.finite_clip_keys == support.common_clip_keys.iloc[0]
            assert joint.entries == g.loc[(REF, "all"), "entries"] and joint["keys"] == len(
                keys[keys.method.eq(REF)]
            )
            for metric in ["rho", "icc"]:
                np.testing.assert_allclose(joint["reference_" + metric], g.loc[(REF, "all"), metric])
        if panel == "ablation":
            assert support.common_clip_keys.eq(7955).all()
            base = pd.read_csv(OUT / "anchor" / "groups.csv").set_index(["method", "group"])
            for m in [REF, "gv", "htdref"]:
                pd.testing.assert_frame_equal(base.loc[m], g.loc[m], atol=1e-12, rtol=0)
            for m in ["htdref", "raw_views", "one_view", "gravity", "translation", "at2", "lk2"]:
                np.testing.assert_allclose(w.loc[(m, "gyr"), "r"], w.loc[(REF, "gyr"), "r"], atol=1e-8)
                np.testing.assert_allclose(
                    g.loc[(m, "moving"), "rho"], g.loc[(REF, "moving"), "rho"], atol=1e-12
                )
            assert (
                pd.read_csv(root / "activation.csv").query('method==@REF and task!="sway"').opened.sum()
                == 0
            )
    print("Cohort, matched support, scores, paired changes and invariant channels checked.")


if __name__ == "__main__":
    if sys.argv[1] == "results":
        results()
    else:
        ideal(sys.argv[1])
        replay(sys.argv[1])
