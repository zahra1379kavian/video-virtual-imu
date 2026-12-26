**Verdict:** fix the model-definition blockers before building Stage A/B. The scripts can run for exploration, subject to the checks below.

## Blocking: PIPELINE.md

1. **Depth is not attenuated (§3, step 4).** With no depth evidence, `d_s→0` returns GVHMR's signal, which is 4–6× too large above 1 Hz. Add an explicit frequency-dependent shrinkage or smoothness term on `x_s+d_s` along depth.
2. **Track observation model.** A point-cluster centre is not the projected sensor site. `P(x+d)-u` will absorb surface offsets and rotation lever arms as translation. Fit mesh-point projections, or relative displacements with rotation-predicted offsets.
3. **Stage B is over-constrained.** With fixed joint rotations and segment lengths, only the root can translate the connected body. Independent segment corrections require changing rotations (and the gyroscope), or explicitly allowing non-rigidity.
4. **T3/T4 can pass without establishing the claim.** Leaving one task out reuses the same people. Cross task holdout with person holdout. T4 must also require beating attenuation-only, not merely list it.

## Caveats: PIPELINE.md

- Define temporal/frequency weighting, units and joint-term weight in `E`.
- Step 2 names CoWTracker2 first, then says choose AllTracker. Let T2 decide.
- T8 should use absolute correlation, with an interval.

## Code checks

No definite blocking bug is visible; imported helpers were not inspected.

- `diagnose.py:phases`: verify the worn lag sign, and that `real` was not already aligned. Otherwise every boundary error is biased.
- `diagnose.py:phase_scores`: precision and boundary MAE drop people with no prediction or match. Report their denominators beside the medians.
- `diagnose.py:power`: this checks metadata only, not rise detection or why extraction fails.
- T10 remains incomplete for regularity and TUG total time.
- `extract.py:one`: replacing `acc`, `gyr` and orientation may leave position-derived fields from `body`. Verify which features and phase detectors use them; otherwise Stage A changes may be invisible.
- Verify NPZ quaternions are `wxyz`, acceleration uses the same frame and gravity convention, and timestamps match `video_t`; shape checks cannot establish this.
