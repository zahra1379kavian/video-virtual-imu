**Verdict: fix item 1 before using the T8 gate.** I reviewed against the script docstring and `claude.md`; no separate protocol was supplied.

## Blocking

1. **Pooled visibility rows ignore `straight`.** `union`, `eroded`, `with OCR` and `bridged` filter only by `views`, while `*_windows` and `*_five` also require straight stretches. The gate can therefore include turn strides, and `union` versus `union_windows` mixes turn inclusion with estimator choice. Apply the straight mask to every non-`full` row, using it for both SD and counts. Keep `full` as the unrestricted worn reference. If the extractor already excludes turns, assert that and correct this comment in the code's logic.

## Fix before reporting

2. **Reference correlation is not verified.** Per-side SD agreement is checked, but the 0.63 CFS association is not. This composite requires both sides and ranks complete cases, whereas `feature_status.py` can use one side. Assert the full-reference `rho` and `n`, or document the difference.

3. **Cycle counts are inflated.** `used` includes windows too short to contribute an SD (<2 or <5 cycles). Count only contributing cycles. Pooled rows also report straight-window counts that do not describe their estimator.

4. **Missing results can look like failure.** With `n<10` or undefined `rho`, `NaN >= .5` prints `False`. Report "undetermined". Also assert that `with OCR` and `bridged` exist in `stretches.csv`; a label mismatch silently gives empty views.

## Caveats

- `union` remains a proxy, not an upper bound. Report `with OCR` and `bridged` beside the gate. Failure does not show that stitching in general is insufficient.
- Report `union`'s interval with the point-estimate decision.
- Complete-case selection may favour well-covered participants. List excluded counts and reasons.
- The full check ignores subjects present in `a` but absent from `ref`. Assert matching subject sets, or explain the extras.
- Using the first walk file assumes it is the recording behind each NPZ. Verify file identity, since length and monotonicity checks cannot.
- Two-cycle SDs are noisy; treat `*_windows` as sensitivity results alongside `*_five`.
