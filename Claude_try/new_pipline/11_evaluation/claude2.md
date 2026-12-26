**Verdict: fix two items before execution.**

## Blocking

1. **`waves.py`: the exact gyro/quaternion guard can miss NaNs.** Python's `max()` ignores a NaN unless it comes first. A later method, such as `recorder_stage`, could contain NaNs and still pass T5. Use `np.array_equal(x[k], cal[k])` for every method and both `gyr` and `quat`, and record the failures.

2. **`test.py`: T3 has two conflicting margin rules.** `passed` uses `gap`, against the best of body, calibration and uniform. `gap_protocol`/`within_margin` excludes calibration, but never affects `T3 pass`. The supplied protocol does not define T3, so check the governing definition, use one rule for the verdict and label any other as diagnostic.

## Caveats

- **T3 matching:** low-energy NaNs are method-specific, and subject medians then skip them. Methods can therefore be compared on different site-clips. Filter to common finite site/band rows before aggregating, as `waves.py` does.
- **Report comparator waveforms:** `rout` and `round2` are outside the `core` finiteness filter, so their plotted values may use fewer pairs than the other methods. Disclose this or include them in matching.
- **Holm family:** it contains only keys mapped to `MAIN` entries. If "all included keys" means every Figure 3 included key, the correction is too lenient.
- **T4 router:** confirm that `rout` is the protocol's "matched router".
- **T1b waveform check:** `groupby('signal').lo.min().max()>0` passes if *either* acceleration or gyroscope beats both baselines. If both are required, use `x.lo.min()>0`.
- **Synchronisation:** confirm that `sync.lag_samples` was estimated without favouring any compared method. "No lag tuning" cannot be verified from these files.

## Checked, no errors found

- ICC(A,1), rank correlations and CFS associations
- Permutation p-values and the Holm step-down arithmetic
- Shared participant bootstrap with per-key missingness
- Strong-agreement thresholds
- T4 contrast indexing and chair-rise criteria
- Cross-half rotation fitting in T3

This review covers only the supplied code. Imported helpers and input files were not checked.
