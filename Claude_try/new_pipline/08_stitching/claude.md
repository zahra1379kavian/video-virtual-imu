**Verdict:** T1 can run as a proxy audit. Fix both blockers before using T8's pass/fail. This is from reading the code only; imported helpers were not visible.

## Blocking (T8 interpretation)

1. **The gate's feature may not be the protocol's feature.** `full` pools cycles from straight stretches, so its SD includes between-pass variation and drift. It is then averaged as two side-specific correlations. Require it to reproduce the worn extractor's per-person values and the 0.63 CFS correlation, or use the extractor's aggregation on every window set.

2. **`union` is not a best case.** It drops `ocr`-clock cameras and breaks at every missing frame. A result below 0.5 therefore cannot show that stitching is insufficient. Save and score `with OCR` and a bridged all-camera union as optimistic bounds, or drop the "best case" claim and treat failure as specific to this proxy.

## Caveats

**T8**
- `*_windows` minus `full` mixes coverage loss with a change of estimator (median per-window SD versus pooled SD). Add `full_windows`.
- Two-cycle SDs are very noisy. Report sensitivity to a minimum of 3 or 5 cycles.
- Complete-case filtering on both sides can favour well-covered people. Report who is excluded, and give `full` on all 40.
- The 0.5 gate uses the point estimate. Report its interval beside the decision.

**T1**
- Verify that `video_t`, reference pose timestamps and `offset_s` share a time base and sign convention. An error would silently shift cycles relative to visibility.
- One accepted clip has zero range, so it passes the 0.05 s consistency check and sets the whole-recording offset. Report supporting clip counts and drift.
- The 0.05 s track bound is unvalidated, so call `eroded` a sensitivity analysis, not conservative.
- Cleaned landmarks may include filled or off-image points. Confirm `clean_xy` semantics or audit sampled frames.
- Per-camera medians exclude people with no pose or clock. Also report all-40 summaries, with unavailable coverage counted as zero usable time and labelled as such.
- Cross-camera union assumes the same person and seamless hand-over. It measures potential coverage, not demonstrated continuity.
