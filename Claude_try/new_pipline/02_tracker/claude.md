**Verdict: fix blockers 1–3 before using T2 pass/fail.**

## Blocking

1. **LK "refinement" does not refine the tracker.** `lk(..., initial=pred)` still tracks from LK's previous position, with `pred` only as a search guess. It can drift like plain LK.
   - Anchor each frame to the frame-0 template, initialised by `pred[i]`, or combine tracker low frequencies with LK high-frequency increments.
   - Handle lost points; NaN `base` positions are currently fed forward.

2. **"Noise" includes tracking error on the large motion.** A 1% gain error on the 25 px, 3 Hz component alone gives about 0.11 px RMS frame difference, failing the 0.03 limit despite passing the gain criterion.
   - Measure noise from the residual after fitting all injected sine/cosine terms.
   - Report total error separately.

3. **Amplitude, frequency and large-motion interference are confounded.** The 0.01 px response is tested only at 0.1 Hz and beneath 25 px motion, so the gain plot is not a frequency response.
   - Run small-motion clips across amplitude × frequency, plus separate limb-speed and superposed stress clips.
   - Include static repeats, and set the 0.01 px gain criterion only if it is resolvable above that noise.

## Fix or state as caveats

- **Drift:** one endpoint misses mid-clip excursions and includes instantaneous motion error. Use the low-frequency residual or its fitted trend and maximum excursion.
- **Gain:** the sine coefficient mixes gain with lag. Report `hypot(sin, cos)/amp` and phase, and decide explicitly how lag affects passing.
- **Optimistic stimulus:** one still crop translates globally and horizontally. There is no fresh sensor noise, blur, deformation, occlusion or moving boundary against a static background. This may especially favour dense trackers. Call it a controlled lower-bound test, and add several textures, vertical motion and a masked moving foreground.
- **Codec:** matching average bits/pixel does not match recorder GOP, B-frames or rate control. Probe the source and match these.
- **Block inference:** re-querying every 100 frames can accumulate drift for CoTracker and AllTracker. Report this as tracker-plus-wrapper performance.
- **Aggregation:** the median over up to 48 points can hide per-point noise, and changing visibility can introduce steps. Report point counts and use the intended segment estimator.
