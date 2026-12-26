**Verdict: I found no definite blocking error, so these can run.** I judged against the docstrings and inline comments, since no separate protocol was included. Imported functions (`fit`, `score`, `sources`, `observe`) weren't visible.

**Fix or check before relying on results**

1. **Recorder `cal` acceleration (`waves.py`):** `recorder_cal` is dropped, and `coverage.py` treats the single `cal` as shared. Only gyro and quaternion equality are asserted. Add an `acc` equality assertion.
2. **Gyro guard:** it compares outputs only with each other, so a shared error would pass. Also assert `cal['gyr'] == (body_gyr @ M).astype('f')`. `mount_rms` doesn't test this.
3. **Recovered clips (`coverage.py`):** the stored-`acc == cal` assertion holds only if originally there was no track *and* no usable camera normal. Attenuation doesn't depend on track support. Confirm this for every `tracked`/`cached` row. A failure would be loud, not silent.

**Interpretation caveats**

- **Cached vs recorder:** tapering applies only when `BRANCH` is non-empty. Their difference therefore mixes source and taper effects, so don't attribute it to the source alone.
- **Taper support:** the later 6 Hz filter spreads corrections into unsupported intervals. "Stays inside each supported interval" is true of the weights, not the final correction.
- **Mixing diagnostic:** it measures time-varying track weights before the output mount. It isn't a total correction-error estimate.
- **Coverage sensitivity:** unchanged clips can dilute the effect. Also report paired original-to-expanded differences for recovered clips only, with clip and subject counts.
- **Matched scoring:** filtering requires finite `r`, not finite `ratio`, `rmse` or `fixed`. Confirm that `score` also uses identical sample masks and windows across methods.

**Figures**

- Gyro model curves are identical by construction and will hide each other. Plot one "model gyro" line.
- `coverage.png` sets the lower y-limit to zero, which would hide negative correlations.
- `build.py` hard-codes task labels. Map them from `out.index` so a missing or reordered task can't be mislabelled.

The band weighting, taper indexing, gravity-free incremental acceleration and subject-balanced aggregation look consistent, assuming `dd` differentiates along time.
