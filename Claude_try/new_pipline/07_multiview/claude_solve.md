**Verdict: I found no blocking mathematical error in `solve.py`.** The precision system reduces to single-view Stage A, the depth split is correct, and the whitened shares sum to one in the intended order. The loose/strict cache reuse is also correct. `observe.py`, `clocks.py` and the endpoint scorer weren't supplied, so this doesn't clear them.

**Fix before the full run**
- **Stale outputs:** pilot and full runs share directories, and skipped clips or modes don't remove old files. Use fresh directories or a run manifest.
- **Silent view loss:** `other.csv` existing doesn't show tracking is complete. Log expected, returned and rejected cameras, with reasons.
- **Projection check:** for every added view, assert `view['plane'] · view['normal'] ≈ 0`. Otherwise unobserved depth can leak into `rhs`.
- **Screen identity:** confirm that `accepted(False)` means the original margins, and that every non-main inventory row passed the relaxed screen.

**Verify in unsupplied code**
- Added cameras need correct time offsets, primary-world axes and the primary anchor.
- Integration constants must not survive band filtering. Time-varying precision would turn them into false acceleration, especially at view entry and exit.

**Before scoring, fix in the protocol**
- Name the primary screen. "Show both" otherwise allows choosing the passing one.
- State that paired bounds are against single-view Stage A.
- State whether "above 0.50" means the 1–3 Hz point estimate or its lower bound.
- Define how clips without added views enter the intersection.

**Caveats**
- Views share pose and mesh errors, so summed precisions may be overconfident. `w/(1−w)` can strongly favour near-one weights.
- `covered` means geometric support (`support>.5`), not material track influence. Don't interpret it as accuracy.
- Matching single-view corrections doesn't test the multiview geometry. Add a synthetic two-view case with known 3D motion, unequal weights and a dropout.
- The clock screen reportedly uses a looser margin for walking (0.05 vs 0.15). This conflicts with `PIPELINE.md`'s no-task-rule requirement. Disclose it if `accepted()` does this.
- Passing T7 remains exploratory, since all participants have been used before.
