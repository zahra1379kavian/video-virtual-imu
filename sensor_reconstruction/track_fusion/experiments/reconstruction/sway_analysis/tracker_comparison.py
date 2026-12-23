"""Compare the three trackers on the original common standing recordings."""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from paths import WORK
import followup as f
import reconstruct_virtual_imus as m
from summarize_feature_agreement import icc, bootstrap


def process(job):
    row, gains = job
    tracks, _, _ = m.p.read(m.p.STAGES[2] / "inputs" / (row["clip_id"] + ".pkl"))
    trials = m.p.trials(row)
    base, real = trials["baseline"], trials["real"]
    result = []
    if gains is not None:
        assert row["cohort"] == "evaluation" and row["condition"] == "eyes_closed"
        measured = f.features(real, row).item()
    for tracker in m.p.TRACKERS:
        parts = {site: data for (site, tr), data in tracks.items() if tr == tracker}
        trial = m.tilt_values(base, parts, {} if gains is None else gains[tracker])
        meta = dict(subject=row["subject"], tracker=tracker)
        if gains is not None:
            result.append(meta | dict(worn=measured, estimate=f.features(trial, row).item()))
            continue
        assert row["cohort"] == "development"
        for site, (_, mask, _) in parts.items():
            x, y = trial["sensors"][site], real["sensors"][site]
            sl = m.p.longest(mask & base["valid"] & real["valid"] & x["valid"] & y["valid"])
            if sl.stop - sl.start >= 4 * base["fs"]:
                a, b = (v["values"]["Accelerometer"][sl] for v in (x, y))
                result.append(meta | dict(sensor=site) | m.band_ratios(a, b, base["fs"]))
    return result


def main():
    cat = m.p.catalog().query("task=='sway'")
    dev = cat.query("cohort=='development'")
    test = cat.query("cohort=='evaluation' and condition=='eyes_closed'")
    assert dev.subject.nunique() == 5 and test.subject.nunique() == 32
    assert not set(dev.subject) & set(test.subject)

    with ProcessPoolExecutor(4) as pool:
        def collect(group, gains):
            jobs = [(row, gains) for row in group.to_dict("records")]
            return pd.DataFrame([item for batch in pool.map(process, jobs) for item in batch])

        train = collect(dev, None)
        gains = {tr: m.fit_gains(group) for tr, group in train.groupby("tracker")}
        scored = collect(test, gains)
    pairs = scored.groupby(["subject", "tracker"]).estimate.mean().unstack()
    pairs["worn"] = scored.groupby("subject").worn.mean()
    assert len(pairs) == 32 and pairs.notna().all().all()
    draws = np.random.default_rng(481).integers(len(pairs), size=(f.DRAWS, len(pairs)))
    y = pairs.worn.to_numpy()
    reference = bootstrap(y, pairs.lk.to_numpy(), draws)
    rows = []
    for tr in m.p.TRACKERS:
        x = pairs[tr].to_numpy()
        lo, hi = f.interval(bootstrap(y, x, draws) - reference)
        rows.append(dict(tracker=tr, people=len(x), icc=icc(y, x), minus_lk_lower=lo, minus_lk_upper=hi))
    table = pd.DataFrame(rows)
    print(table)
    table.to_csv(WORK / "tracker_comparison.csv", index=False)


if __name__ == "__main__":
    main()
