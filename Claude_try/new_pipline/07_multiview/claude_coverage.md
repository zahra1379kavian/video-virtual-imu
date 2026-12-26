**Verdict:** I found no confirmed blocking error in `score.py`. Run it after the three checks below. This doesn't cover the multi-camera solver, view screening or `vimu` helpers, which weren't supplied.

**Check before running (blocking if false)**
1. **Cohort:** nothing here excludes development participants. Assert that `views.csv`, after screen filtering, contains only the 35 evaluation participants, including for standing.
2. **Comparator:** assert that `CAND` is the same prediction set as `S/recorder/private/stage`. Otherwise the standing gain isn't against single-view recorder Stage A.
3. **Heading holdout:** `z_view.sum()-r.z_view` leaves out one *row*. This is leave-one-pass-out only if each group has one row per pass. Otherwise sum `z_view` by pass and exclude the whole pass. Also assert `(clip_id, site)` is unique, because later cameras silently overwrite earlier headings.

**Small fixes**
- `HEAD` reaches workers only under `fork`. Python 3.14 defaults to `forkserver` on Linux, so pass it in each job or through an initializer.
- Walking clips are silently lost to missing headings, short windows or displacement under 0.5 m. Add attrition counts like the wrist table.
- The plot's "Insufficient" note appears only if *both* screens lack wrist results. Mark each missing screen.

**Caveats for reporting**
- Adding precisions treats camera errors as independent. A shared GVHMR anchor and similar tracker failures can correlate them, so extra views may be overweighted.
- Normal-direction attenuation remains in the prior even when another camera observes that direction. This follows the protocol but can still damp amplitude. Ensure `w < 1` numerically.
- Wrist rotation uses wearable data from the opposite half. It is cross-fitted alignment, not calibration-free performance.
- Strict and relaxed screens can have different support and participants. Differences between their gains aren't a direct paired comparison.
- Three positive lower bounds is a conjunctive gate. Failure doesn't show that extra views have no effect, especially near 10 participants.

The method indexing, lag-edge exclusion, matched-method support, person-level resampling and `n < 10` gate handling look consistent with the protocol.
