**Verdict:** I found no sign, column-order or fold-leakage error. Fix items 1–2 before running. This is from reading only; `observe.py`, `vimu`, `sync` and any separate protocol weren't supplied.

**Blocking**

1. **The ablation doesn't fully answer its question (`reduced`).** It drops only `rms` and `ambiguity`, keeping `count` and the `log(support)` offset. If either measures point survival, survival is untested. Remove them in another variant, refitting without `count`, or narrow the claim to "spatial residual and ambiguity".
2. **Selection bias in `direct_mae`, `reduced_mae` and `wins`.** `paired` drops every cell with only one outcome class, although MAE and win fraction are still defined there. These are often the easiest or hardest cases. Summarise them from `tab`, and use `paired` only for AUC.

**Check before running**
- `quality_check.py` writes to `H/'private'` without creating it. Add `mkdir(exist_ok=True)`.
- `+log(test.support)` has no counterpart in the fitted body model. Confirm it matches the intended decision rule. It can change both AUC and MAE.
- Missing observation files silently become zero support in `read`, then disappear. Report clip and window counts per subject and task, and fail on unexpected omissions.

**Caveats**
- In `errors`, body error is filtered on the valid slice, while track and depth corrections are filtered on the full recording and then sliced. This can create edge mismatch, especially at 0.1–1 Hz. Check sensitivity with edge trimming.
- Mount and error coefficients use the same development rows, so training residuals may be optimistic.
- Worn-sensor alignment uses `sync.lag_samples`. Disclose this if it is estimated from each evaluation recording.
- AUC is within subject, task, band and region, but pools sites and clips. Describe it that way.
- The calibration-style plot averages different subjects in different bins. Show subject and window counts.
- This is post hoc: treat the three bands' intervals as exploratory. A positive AUC gain shows better ranking, not lower fused MSE.

**Checks that pass:** the rotation direction, lag masking, depth attenuation formula, coefficient indexing, AUC calculation and plot bin labels are consistent.
