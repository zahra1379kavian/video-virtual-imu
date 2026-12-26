**Verdict:** the stored-value replication logic matches the reference: entry order, sway filtering, averaging, rounding tolerance and thresholds. Fix the following before treating T0 as passed. This is a static review; nothing was run.

**Blocking**
1. **The re-extraction gate is too weak** (`00_scoring/run.py`). Matching 19/14/15 can hide large or offsetting per-feature errors, and `.max()` ignores missing values. Assert, entry by entry, the same NaN mask and `people`, and agreement and ICC within a preset tolerance. Also check report-pipeline values, since dropped clips can change them.
2. **New methods are not scored on the same clips as the baseline.** `score(method)` intersects worn, method and `rout`, but not `body`. A candidate with failures gets a different cohort. Use `['body', method, 'rout']` (deduplicated) and report lost clips and people. This must be fixed before using the harness for T1b or T4.

**Check before running**

3. `from common import ...` fails under plain `python 00_scoring/run.py` unless `new_pipline` is on `PYTHONPATH`. `features` and `vimu` also need their library path.
4. Reassigning `features.PRED` and `FEATURES` reaches workers only with `fork`. Under `forkserver` (the Linux default from Python 3.14) or `spawn`, they revert to the original directories and could read stale predictions. Set the multiprocessing context explicitly or pass the paths in each job.
5. Confirm that `body_acc` and `body_gyr` are in the mounted frame, ordered as `vimu.SITES`, and on the same time base as the trial.

**Caveats**

- `@nominal` replaces only accelerometer and gyroscope. Orientation and angles come from the stored trial, and `body_quat` is ignored. This is not an independent re-extraction of those features, nor a test of changed orientation.
- The clip-set assertion misses partial feature loss within a clip. It could also fail if `vimu.catalog()` and `followup.catalog()` differ.
- `counts()` is applied to `people`, ICC and amplitude, where the agreement bins are meaningless. Restrict it to agreement.
- `private/` holds participant-level signals and features. Confirm it is git-ignored, since `00_scoring/` is currently untracked.
