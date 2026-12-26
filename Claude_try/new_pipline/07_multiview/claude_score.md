**Verdict: no blocking error found in the code shown.** The precision solve, whitened shares, lag trimming, strict/loose reuse, method-column mapping and gain signs are consistent. Imported helpers weren't shown, so check these before the run.

**Check first (blocking if false)**
1. `solve.jobs()`: loose mode accepts every non-main inventory row. Confirm the inventory is already limited to the relaxed screen, and that `accepted(False)` means the original margins.
2. `score.standing`: confirm `CAND` is the single-view recorder Stage A. Otherwise the gate compares against the wrong baseline.
3. `solve.one`: only `correction_m` is checked against Stage A. Also run the single-view correction through `delta_imu` and `@M`, and compare it with `stage/*.npz` acceleration. A mismatch there would enter the measured gain.
4. `cross_half`: confirm it matches the Stage A evaluator. For turns it sees near-side samples before `use` removes them. If it fits on the reference, fit on far-side samples only or document this.

**Small fixes**
- Far wrist: require `body_valid[23-i]` as well, as the protocol asks for both wrists.
- `extract.py`: both multi runs overwrite `multi_completed.csv`. Include the screen in the filename.

**Interpretation caveats**
- `w/(1−w)` treats learned shrinkage weights as independent precisions. Camera errors share the body anchor, so depth precision and dominance flags are not calibrated uncertainty. As `w→1`, one view can dominate.
- The primary-view zero-motion depth prior still pulls against depth measured by another camera. This follows the protocol but may limit the gain.
- Standing needs only 2.5 s of total, not necessarily contiguous, lumbar coverage, while the feature uses the whole clip. Report the covered fraction per screen.
- Standing "agreement" is the mean of the two conditions' Spearman correlations, not the correlation of condition-averaged RMS. State this in the protocol.
- Waveform results apply only to multi-view-covered segments. Report retained seconds and participants.
- Three lower bounds all above zero is a conjunctive gate, so no multiplicity correction is needed for passing. Individual endpoint successes remain exploratory.
