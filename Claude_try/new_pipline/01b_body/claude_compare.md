**Verdict:** don't use this for a T1b pass/fail decision until the three blocking items are fixed. The review is from reading the code only; `sim`, `tat`, `sync` and the HTD export weren't supplied.

**Blocking**

1. **The smoothed control can silently be unsmoothed.** If HTD's jerk is at or below `jerk(c,.15)`, `fc` falls back to 6 Hz, which is raw GVHMR. Clamp to 0.15 Hz or fail, and record a `matched_ok` flag and the residual mismatch. Keeping 6 Hz is reasonable only when HTD is at least as rough as GVHMR.
2. **The main-feature guard is missing.** Nothing checks that entries at 0.75 or more drop by no more than 0.05. Rank correlation on five people is too coarse for that threshold. Before scoring, redefine the guard (e.g. paired per-feature error), or run HTD on all 40 people.
3. **Depth may use the wrong axis for HTD.** `axes` comes from `c`, but HTD optimises global orientation and translation. Verify the world frame is unchanged, or estimate the camera axes per method against the same image.

**Should fix**

- **Depth has no reference.** A smaller RMS could be correction or over-suppression. Project worn acceleration onto the same axis and report the gain. Also normalise `n`.
- **Jitter matching is positional only.** Joint jerk misses axial segment rotation and need not match gyroscope noise. Report angular jerk too, ideally with a second rotation-matched control.
- **Visibility mask:** `waveform_rows` checks only worn validity. Apply one common video/body validity mask to all methods.
- **Reproduction check:** correlation above 0.9999, especially on raw positions, can hide offsets or scale error. Assert tolerances on `maxdiff`, and check orientation.
- **Provenance:** the receipt's existence, frame indices and mean betas don't prove HTD started from this GVHMR run. Check input hashes.
- **Completeness:** `len(notes)==40` can silently skip the summary. Assert against `len(jobs)` and five subjects.

**Caveats**

- With n=5, the 97.5% bootstrap interval is unstable and likely too narrow. Show all five paired differences and call it exploratory.
- Cross-half alignment uses worn data for evaluation. It is acceptable if stated, but also report the `r_fixed` contrasts (frame alignment permitting).
- Confirm `sync` lags were fixed independently of HTD.
- Very low cutoffs on short clips may cause edge effects and non-monotonic jerk. Save the chosen cutoffs and inspect them.
