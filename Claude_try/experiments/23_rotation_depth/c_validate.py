"""Step C (check). How often does the blind clock search (round 2) find the offset that the study's on-screen-clock
reading, refined within +-0.35 s, gives (round 1)? Only cameras that have both are used. This fixes the rule under
which a camera without a study offset may be used: video only, nothing from the worn sensors."""
import sys

import numpy as np
import pandas as pd

import vimu  # noqa: E402

pd.set_option("display.width", 250)
OUT = vimu.PRIVATE / "checks"


def main():
    t = pd.read_csv(OUT / "sync_cameras.csv")
    print("recording-cameras:", len(t), "| by source:", t.source.value_counts().to_dict())
    print("by task and source:\n", t.groupby(["task", "source"]).size().unstack(fill_value=0).to_string())
    r = t[t.source.eq("refined")]
    print("\nround 1 (study offset refined): narrow lag median |x|", round(r.narrow_lag_s.abs().median(), 3), "max",
          round(r.narrow_lag_s.abs().max(), 3), "| peak quartiles", r.narrow_peak.quantile([.1, .25, .5, .75]).round(2).tolist())
    both = r[r.wide_lag_s.notna()].copy()
    both["error"] = both.wide_lag_s - both.narrow_lag_s                  # both are lags around the same guess
    both["ok"] = both.error.abs() <= 0.05
    both["margin"] = both.wide_peak - both.wide_second
    print("\nround 2 run blind on the round-1 cameras:", len(both), "| within 0.05 s:", round(both.ok.mean(), 3))
    print(both.groupby("task").agg(n=("ok", "size"), within=("ok", "mean"), peak=("wide_peak", "median"),
                                   margin=("margin", "median")).round(3).to_string())
    print("\nerrors of the misses (s):", np.sort(both[~both.ok].error.round(2).to_numpy()).tolist())
    print("\nshare within 0.05 s under acceptance rules (rows kept, share correct, misses kept):")
    for peak in (0.3, 0.4, 0.5, 0.6):
        for margin in (0.0, 0.03, 0.05, 0.1, 0.15, 0.2):
            for agree in (0, 2, 3):
                keep = both[(both.wide_peak >= peak) & (both.margin >= margin) & (both.clips_agree >= agree)]
                if len(keep):
                    print(f"peak>={peak:.1f} margin>={margin:.2f} clips_agree>={agree}: kept {len(keep):3d} of {len(both)}"
                          f" correct {keep.ok.mean():.3f} misses {int((~keep.ok).sum())}"
                          f" | walk kept {int(keep.task.eq('walk').sum())} misses {int((~keep.ok & keep.task.eq('walk')).sum())}")
    b = t[t.source.eq("blind")].copy()
    b["margin"] = b.peak - b.second
    print("\ncameras without a study offset:", len(b))
    print(b.groupby("task").agg(n=("peak", "size"), peak=("peak", "median"), margin=("margin", "median"),
                                offset_abs=("offset_s", lambda x: x.abs().median())).round(3).to_string())
    both.to_csv(OUT / "sync_validation.csv", index=False)


if __name__ == "__main__":
    main()
