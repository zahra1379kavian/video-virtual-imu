"""Does a fraction of the repaired acceleration add information to the body model?

A diagnostic on accelerations, not an alternative six-channel simulator.
The ten development clips set the mixing fractions. No participant output saved.
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / "GPT" / folder) for folder in ("RAY-FLOWHMR", "ReLift")]
import moving
import smoke as replay

f, m, ACC = replay.f, replay.m, replay.ACC
GRID = np.linspace(0, 1, 11)


def corrections(row, base):
    raw, kin = m.fusion.body(row)
    root, frames = m.cameras(row)
    t = base["video_t"]
    grid = np.arange(t[0], t[-1] + 1e-7, 1 / 30)
    views = m.fusion.observations(
        row, raw, kin, grid, frames, root, m.TRACKING, ("alltracker",)
    )
    pos, bone, _, _ = m.fusion.solve(
        views, kin, grid, "alltracker", row["clip_id"], "fine", m.fusion.settings()
    )
    masks = moving.support(views, grid, m.SITES, m.fusion.NEIGHBOR)
    repaired = [moving.repair(x, ok, 3) for x, ok in zip([pos, bone], masks)]

    def simulate(u, v):
        result = m.fusion.reconstruct(base, kin, grid, u, v)
        return np.stack([result[s][ACC] for s in m.SITES], axis=1)

    return simulate(*repaired), simulate(pos, bone)


def clip(row):
    trials = f.unpack(row)
    worn, base, routed = trials
    estimates, checks = replay.predict(row, base, 3.0)
    assert checks["camera"]
    np.testing.assert_array_equal(estimates["current"], replay.values(routed, ACC))
    margin, original = corrections(row, base)
    fs = base["fs"]
    records = []
    for j, s in enumerate(m.SITES):
        support = np.logical_and.reduce(
            [
                obj["valid"]
                & obj["sensors"][s]["valid"]
                & np.isfinite(obj["sensors"][s]["values"][ACC]).all(axis=1)
                for obj in trials
            ]
        )
        sl = m.p.longest(support)
        if sl.stop - sl.start < 2.5 * fs:
            continue
        signals = [
            worn["sensors"][s]["values"][ACC],
            estimates["current"][:, j],
            estimates["xyz"][:, j],
            margin[:, j],
            original[:, j],
        ]
        y, body, smooth, track, raw = m.p.band(
            np.stack(signals, axis=1)[sl], fs, 0.1, 6.0
        ).transpose(1, 0, 2)
        for name, x in (("body", body), ("smooth", smooth)):
            for step, alpha in enumerate(GRID):
                mixture = (1 - alpha) * x + alpha * track
                no_repair = (1 - alpha) * x + alpha * raw
                no_tracks = (1 - alpha) * x + alpha * body
                # Same video amplitude as mixture, original shape. No IMU in this operation.
                equal = x * (replay.rms(mixture) / replay.rms(x))
                records.append(
                    {
                        "task": row["task"],
                        "cohort": row["cohort"],
                        "subject": row["subject"],
                        "clip_id": row["clip_id"],
                        "site": s,
                        "base": name,
                        "step": step,
                        "err": f.rmse(mixture, y),
                        "same_size": f.rmse(equal, y),
                        "no_repair": f.rmse(no_repair, y),
                        "no_tracks": f.rmse(no_tracks, y),
                        "fixed": np.sqrt(np.mean((mixture - y) ** 2)),
                        "amplitude": abs(replay.rms(mixture) - replay.rms(y)),
                    }
                )
    return records


def summarize(data):
    metrics = ["err", "same_size", "amplitude", "no_repair", "no_tracks", "fixed"]
    out = []
    for (task, name), df in data.groupby(["task", "base"]):
        clips = df.groupby(["cohort", "subject", "clip_id", "step"])[metrics].mean()
        people = clips.groupby(["cohort", "subject", "step"]).mean()
        dev, ev = people.loc["development"], people.loc["evaluation"]
        assert not set(dev.index.get_level_values(0)) & set(
            ev.index.get_level_values(0)
        )
        assert dev.index.get_level_values(0).nunique() == 5
        step = dev.err.groupby("step").mean().idxmin()
        raw_step = dev.no_repair.groupby("step").mean().idxmin()
        tab = ev.unstack("step")
        vals = pd.DataFrame(
            {
                "base": tab.err[0],
                "track": tab.err[10],
                "blend": tab.err[step],
                "base_rescaled": tab.same_size[step],
                "blend_minus_base": tab.err[step] - tab.err[0],
                "blend_minus_rescaled": tab.err[step] - tab.same_size[step],
                "blend_minus_unrepaired": tab.err[step] - tab.no_repair[step],
                "blend_minus_unrepaired_tuned": tab.err[step] - tab.no_repair[raw_step],
                "blend_minus_unfiltered_mix": tab.err[step] - tab.no_tracks[step],
                "fixed_change": tab.fixed[step] - tab.fixed[0],
                "amplitude_base": tab.amplitude[0],
                "amplitude_blend": tab.amplitude[step],
                "amplitude_change": tab.amplitude[step] - tab.amplitude[0],
            }
        )
        assert np.isfinite(vals.to_numpy()).all()
        draws = np.random.default_rng(42136).integers(len(vals), size=(5000, len(vals)))
        for metric, v in vals.items():
            lo, hi = np.quantile(v.to_numpy()[draws].mean(1), [0.025, 0.975])
            out.append(
                {
                    "task": task,
                    "baseline": name,
                    "alpha": GRID[step],
                    "raw_alpha": GRID[raw_step],
                    "clips": df.query("cohort=='evaluation'").clip_id.nunique(),
                    "people": len(vals),
                    "metric": metric,
                    "mean": v.mean(),
                    "low": lo,
                    "high": hi,
                }
            )
    return pd.DataFrame(out)


def main():
    trials = f.catalog().query("task in ['tug', 'turn_360']")
    assert len(trials) == 116 and trials.clip_id.is_unique
    with ProcessPoolExecutor(4) as pool:
        data = pd.DataFrame(
            [r for batch in pool.map(clip, trials.to_dict("records")) for r in batch]
        )
    result = summarize(data)
    scores = pd.read_csv(ROOT / "GPT/RAY-FLOWHMR/scores.csv").query("site=='all'")
    refs = (
        pd.read_csv(ROOT / "GPT/ReLift/moving.csv")
        .query(
            "scope=='all' and signal=='Accelerometer' and method=='margin' and control=='routed'"
        )
        .set_index("task")
    )
    for row in result.itertuples():
        assert (
            row.clips == refs.at[row.task, "clips"]
            and row.people == refs.at[row.task, "participants"]
        )
        if row.metric == "track":
            expected = refs.at[row.task, "estimate"]
        elif row.metric == "base":
            method = "current" if row.baseline == "body" else "xyz"
            expected = scores[
                (scores.task == row.task) & (scores.method == method)
            ].rmse.item()
        else:
            continue
        np.testing.assert_allclose(row.mean, expected, atol=1e-7, rtol=0)
    print(result.to_string(index=False))
    result.to_csv(HERE / "blend_results.csv", index=False, float_format="%.10g")


if __name__ == "__main__":
    main()
