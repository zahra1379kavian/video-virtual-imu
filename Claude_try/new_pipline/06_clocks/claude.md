**Verdict:** fix the blockers below before running stage A or trusting the clock check. T1b inference can run, pending the cache check.

## Blocking

1. **Step 4 doesn't attenuate unobserved depth.** Penalizing `d_s` makes `d_s → 0`, which **retains** the body model's line-of-sight motion (4–6× too large above 1 Hz). Add an explicit frequency-dependent prior or shrinkage on `x_s + d_s` along that direction, and match it in the attenuation-only control.

2. **Step 4 treats tracks as absolute segment positions.** Surface patches are offset from `x_s`, and camera errors are 3–7 px. Use displacement or velocity residuals, or estimate per-track offsets, accounting for rotation of the lever arm.

3. **`clocks.py` isn't frozen or protocol-matched.** It defaults to relaxed margins (0.12/0.04), while §4.2 and its 59/59 validation specify 0.15/0.05. Default to `loose=False`, or label relaxed results separately. Also document the narrow-acceptance branch.

4. **`06_clocks` doesn't validate `accepted()`.** Errors use `refined` rows and `wide_peak/wide_second`; blind acceptance uses `blind` rows and `peak/second`. `camera_groups` and `checked` are therefore different populations. Evaluate the actual blind estimates against references for the same camera groups, using only qualified narrow references. Otherwise, report this only as a refined-row diagnostic.

## Before running or interpreting

- **T1b cache:** existing `pva.pt` is reused without checking inputs, code or weights. Save atomically with provenance. Check that `overwrite=False` cannot silently reuse stale optimization output.
- **T1b is incomplete:** `refine.py` only generates and checks finiteness. It still needs the jitter-matched smoothing control, identical IMU simulation, band scores and intervals. Check orientation changes too.

## Caveats

- Wide/narrow agreement from the same video cannot detect shared bias or establish camera-to-IMU synchronization.
- Ensure accepted rows are unique per camera group and consumers select the correct lag column.
- T3 should hold out both task and person when fitting uncertainty. Otherwise, person-specific error patterns can leak across tasks.
- Five development people give very imprecise person-bootstrap intervals; treat pass decisions as exploratory.

I reviewed only the supplied text; imported HTD and `vimu` behavior is unverified.
