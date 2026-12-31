"""Reproduce the exploratory all-site column of the manuscript ablation table.

Run with the local waveform scores from measure.py. Use the regional scoring
order in evaluate.waveform, pooling all 15 sites before taking the median.
Only aggregate statistics go to stdout.
"""

import numpy as np
import pandas as pd

from study import OUT, PRINCIPAL, PRIVATE, REF, folder


def acceleration(method):
    data = pd.read_pickle(PRIVATE / f"{method}_waves.pkl")
    mid = data.loc[(data.signal == "acc") & (data.band == "mid")]
    return mid.set_index(["subject", "task", "clip_id", "region", "site"], verify_integrity=True).r


def participant_scores():
    methods = [REF, *PRINCIPAL["ablation"]]
    waves = {m: acceleration(m) for m in methods}
    # The correction-only arm stores just the clips on which it was active.
    # Inherit baseline values only on clips outside that set.
    changed = {f.stem for f in folder("gv_q").glob("*.npz")}
    clips = waves["gv"].index.get_level_values("clip_id")
    assert len(changed) == 65 and clips.nunique() == 968
    waves["gv_q"] = pd.concat([waves["gv_q"], waves["gv"][~clips.isin(changed)]])
    paired = pd.DataFrame(waves)
    assert np.isfinite(paired).all().all() and paired.shape == (968 * 15, 4)
    assert paired.groupby(level="clip_id").size().eq(15).all()

    def summarize(frame):
        per_task = frame.groupby(level=["subject", "task"]).median()
        return per_task.groupby(level="subject").mean()

    # Check the masks, contrasts and aggregation against the original endpoints.
    trunk = summarize(paired.xs("trunk", level="region")).mean()
    original = pd.read_csv(OUT / "ablation/principal.csv").query("metric == 'r'").set_index("method")
    np.testing.assert_allclose(trunk[REF] - trunk[original.index], original.delta, atol=1e-10, rtol=0)
    return summarize(paired)


if __name__ == "__main__":
    scores = participant_scores()
    assert len(scores) == 35
    samples = np.random.default_rng(5).integers(len(scores), size=(5000, len(scores)))
    print(f"MobiVIMU all-site r = {scores[REF].mean():.6f}")
    for method in PRINCIPAL["ablation"]:
        delta = (scores[REF] - scores[method]).to_numpy()
        lo, hi = np.quantile(delta[samples].mean(axis=1), [0.025, 0.975])
        print(f"{method}: r = {scores[method].mean():.6f}, Δr = {delta.mean():.6f} [{lo:.6f}, {hi:.6f}]")
