**Verdict:** the inverse rotation is mathematically correct. With `R_s = R_n·M`, row vectors map back by `@M.T`, matching `stages.assemble`. Clear one conditional blocker before execution.

**Blocking unless verified**
- **Possible stale derived channels:** the non-HTD branch replaces only `Accelerometer` and `Gyroscope`. If `body` carries acceleration-derived fields (free or linear acceleration, tilt, velocity) and `m.p.replace` does not recompute them, features, phases and eligibility will silently use body-model values for simulated methods.
  - Recompute them with `kinematics_values(Rotation(R), a, dt)`, or confirm that `replace` does so.
  - Test it by perturbing `acc` and checking that the dependent features change.

**Caveats**
- **Checks are weaker than `FRAMES.md` suggests:**
  - `R@m == mounted` properly tests for a constant rotation.
  - The subsequent "forward equivalence" follows algebraically from it. It cannot detect `acc` or `gyr` stored in the wrong frame.
  - Body gyro equality tests this for non-round-2 methods, but round 2 has no equivalent independent check.
- **Time alignment:** this compares cached and body timestamps only. NPZ arrays are checked by shape, so a shifted signal would pass. Verify saved timestamps or provenance if available.
- **Cal equals body:** `anatomical` substitutes exact body arrays for `cal`, so the later feature equality is not an independent test. Report calibration's feature contribution as zero by construction, not as an empirical finding. A strict "better than body" rule cannot pass for `cal`.
- **Post-hoc change:** disclose that this correction followed the failed mounted extraction. Retain both tables. Removing the fitted mount means these feature results do not evaluate mounting accuracy.
- **Re-extraction tolerance:** the >98% overlap rule permits missing stored keys, and extra keys are unchecked. Save and inspect both differences, especially clinical endpoints.
- **Predeclared inclusion:** extraction does not enforce same-clip inclusion or "unavailable is not success". Confirm both in evaluation, which was not supplied.
- **Reproducibility:** `CLAUDE_TRY_STAGES` changes standing signals and filtering. Record its value with the outputs.
- **Docstring:** "same sensor frame" in `extract.py` should now distinguish nominal-frame feature extraction from mounted-frame waveform evaluation.
