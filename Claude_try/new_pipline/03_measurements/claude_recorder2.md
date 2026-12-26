**Verdict: fix one issue before the recorder run.** This is a static review; nothing was executed.

## Blocking

**Recorder taper spreads correction into gaps** (`refine_a.py: weights`, `taper`). Weights are gated by `support>0`, then Gaussian-smoothed with SDs up to 1 s. Unsupported samples can inherit substantial weight from their neighbours, including whole sites near brief detections. `o['plane']` there contains filtered held-path transients, not measurements. This undermines the stated partial-gap support taper, and affects both `uniform` and `stage`.

Fix by forcing zero weight in unsupported intervals with a smooth ramp *inside* supported ones, for example a smoothed eroded mask multiplying the smoothed weights. A hard re-mask would reintroduce derivative spikes. If leakage is intended, say so in `BRANCH.md`.

## Caveats

- **Fixed-axis comparisons are confounded.** `body`, `rout` and `round2` lack the fitted mount that `atten`, `uniform` and `stage` have. For fixed scores, compare against `cal`.
- **`cal` is not an independent rotation-aligned comparator.** A constant mount is absorbed by cross-half Procrustes, so its `r` should equal `body`.
- **Two gates are exported.** `passed` includes the CI condition; `within_margin` does not. Name `passed` as T3 if that matches the historical rule.
- **Uniform differs between branches.** Recorder `uniform` is band-tapered; cached is not. State this beside the comparison.
- **Depth suppression ignores site support.** An unseen site is still attenuated when the clip has a camera fit. Describe the fallback as clip-level, or gate it by site.
- **Missing fit RMS becomes zero**, which signals best quality. Assert it is finite on `seen` samples, or mark those samples unseen.
- **Error fitting uses geometric-mean-like MSEs** (least squares in logs), not arithmetic MSE. Do not interpret the weights as calibrated optimal precisions.
- **T2 status is not written to outputs.** Label recorder results exploratory if T2 failed.
- **Recorder column meanings in `fits` were not verifiable** from the supplied files.

The mount rotation direction, coefficient indexing, depth-attenuation least-squares estimate, cross-half alignment and held-task model selection look consistent.
