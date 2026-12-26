**Verdict: fix B1–B3 before the evaluation run.** ICC(A,1), Holm, the permutation test and the joint bootstrap look correct. Imported helpers and input schemas were not visible.

**Blocking**

- **B1. Eligible keys can vanish.** Keys with fewer than 10 people are skipped. A non-finite rho/ICC in *any* comparator also removes the key for all methods, including from Holm. `n=g.n.min()` then sees only survivors, so an entry can be "strong" or pass T4 with a side or axis missing. Build the expected key list from the inclusion list. Record missing keys, and make `strong` and the gates fail if any is absent.
- **B2. T5 is incomplete.** There is no exact post-mount gyro equality check and no separate nominal-mounting change. `gates.csv` can therefore report `turning=True` without the protocol's main guard. Add both, or import a saved gyro check and require it.
- **B3. Turning entries can silently disappear.** `.dropna()` drops rows with a missing value in any method, and `len(angle)>0` passes with only one left. Require every expected turning entry, with finite `recorder_stage` and `cal`.

**Fix before interpreting T1b**

- `guard()` prints `matched_ok` but does not require it. An unsuccessful jitter match invalidates that comparator.
- `lo.min().max()>0` is correct only if `contrast.csv` contains exclusively accelerometer/gyroscope, 1–6 Hz rows against the two comparators. Filter and assert this explicitly. If bands are separate, the code requires all of them to pass; confirm that is intended.
- Emit one combined verdict, including the feature-drop condition.

**Caveats**

- `gates.csv` does not reflect T2/T3 disqualification. Include their status so a T4 pass cannot be read as validating the designed model or permitting Stage B.
- `key[:3]` assumes `K` starts with task, condition, feature. Assert the order.
- Confirm `vimu.catalog('evaluation')` is exactly the 35 non-fitting people, and `None` is all 40.
- Confidence intervals are pointwise and conditional on the frozen fit. All results remain exploratory.
- The selection of TUG features containing "turn" includes step count, which may depend on acceleration. A failure there would not by itself show that gyroscope data changed.
