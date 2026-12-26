**Verdict: fix item 1 before running.** The ICC(A,1) formula, Spearman, permutation test, Holm padding, shared participant bootstrap and exact-key intersections look correct. `t4.py` redirects its outputs without overwriting the parent results. This is a static review; imported modules and the full T4/T5 design weren't supplied.

**Blocking**

1. **Partial panels can pass individual gates** (`clinical.py`, `gates`). `avg` holds the mean over whatever keys survived.
   - `len(stand)==20` passes even if standing entries are missing sides or axes.
   - Chair velocity and turning can likewise pass on partial keys.
   - Preservation silently omits expected entries whose body ρ is NaN.

   `complete_keys` records incompleteness globally, but leaves those gate flags `True`. It can also fail because of an entry unrelated to a given gate.

   **Fix:** require `keys == expected` separately for the standing, chair, turning and preservation entries. For preservation, an unestimable expected entry should give "fail/indeterminate". Report this per gate.

**Caveats**

- `all40.csv` and `whole.csv` have `strong=False` because strength is never evaluated (`primary=False`). Use `NA`, or compute p/Holm there if those labels are intended.
- `whole()` applies no visible "clean recording" filter. Verify that `full_recording_worn_features.csv.gz` is already clean. Also report or assert the number of matched participants against the expected 35.
- T1b's waveform test, `.min().max() > 0`, passes if **either** acc or gyro beats both baselines. Confirm that this OR rule is intended. If both signals are required, it is blocking and should be `(x.lo > 0).all()`.
- `complete` is correctly excluded from T1b `passed`, but the non-estimable keys in `guard_missing_keys.csv` should be reported alongside the decision.
- Label `t4/` outputs, including `gates.csv` and the figure, as **post-inspection supplementary**. Its pass flags must not replace the original T4/T5 decision.
- `pivot_table(..., aggfunc='mean')` silently averages duplicate clip-key-method rows. Assert uniqueness before pivoting.
