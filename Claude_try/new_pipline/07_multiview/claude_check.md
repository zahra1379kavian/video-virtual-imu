**Verdict:** the fusion algebra is correct, but confirm item 1 before the full run. Evaluation code wasn't supplied, so the endpoints are unreviewed.

**Potential blockers**

1. **Relaxed screen (`jobs`)**: `loose` accepts every non-main inventory row. Only `strict` consults `accepted(False)` or `study`. Unless `inventory.csv` is already filtered by the relaxed screen, this admits rejected cameras into the primary analysis. Filter explicitly, confirm what `False` means, and assert the expected camera and pair counts for both screens.
2. **Production test**: `check.py` tests a reimplementation and never calls `system()`. Add a synthetic `system()` test with conflicting cameras, dropout, bands, flags and coverage. The real-clip assertion covers only the single-view correction and acceleration, not flags. Compare flags with Stage A too, including category encoding.
3. **Innovation anchor**: confirm that `observation(..., cam)` returns innovations relative to the same primary GVHMR trajectory, in the same world frame, with camera-specific clock offsets applied. Unsupported samples must have zero weight. The projection assertion cannot establish any of this.

**Correct as written**

- Single-view normalization, prior split and `w/(1−w)` precision.
- Whitened three-part precision shares, assuming `R` is orthonormal.
- Reuse of the loose solution when the strict camera set is identical.

**Evaluation requirements and caveats**

- Clear or manifest the output directories. Skipped strict or no-fit clips can otherwise pick up stale files.
- `covered` does not mask `acc`. Evaluation must apply it identically to multiview and single-view, including the lumbar, far-wrist and one-second rules.
- Final filtering and differentiation can carry uncovered-sample corrections into covered samples. Report this, or check sensitivity with eroded masks.
- Adding camera precisions assumes independent errors. Shared pose, mesh and tracker errors can make the fusion overconfident, so treat flags as model weights, not calibrated uncertainty.
- Coverage selects easier geometry and poses. Report retained people, clips and site-seconds for each endpoint; conclusions apply only to that subset.
- `check.py` should fail if no device is supplied; currently it passes without testing anything.
