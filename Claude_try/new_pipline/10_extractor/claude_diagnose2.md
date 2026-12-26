No protocol text was supplied, so I checked against the docstrings and internal consistency. Nothing was run.

## Blocking: fix or verify before running

1. **Virtual mount (`extract.py` / `eligibility.py`).** `checks()` adds `virtual_mount` before `ext.extract`, but the saved TUG phases call `ext.extract(trial)` without it. Unless `p.replace` or `ext.extract` handles this, boundary scores and eligibility use different phase detections. Use one shared trial-preparation function, and confirm `replace` sets the `stage=='simulated'` flag you test.

2. **TUG ordering.** `rise[0]['start'] < lower[-1]['end']` accepts overlapping or reversed events. Require `rise[0]['end'] <= lower[-1]['start']`. For `ordered_plus_walks_turn`, also check outward → turn → return order, not just presence.

3. **Phase matching.** Any positive overlap counts as a match, so a tiny overlap inflates precision and recall. Set an IoU or tolerance threshold in advance, or call these "any-overlap" rates.

4. **Time base.** Verify the lag sign, and that `real_aligned_imu` phases aren't already shifted (double correction). If the lag was fitted using a candidate's signals, disclose the favourable bias.

5. **Availability, if it feeds agreement inclusion.** `people >= 30` counts each method separately. Also require ≥30 participants with finite values in both worn and candidate.

## Caveats

- Unmatched phases are excluded from boundary MAE, so report it alongside recall. It is a per-clip mean, then medians across clips and participants.
- `iou` divides by the larger event count, so it penalises misses and extras. It is not matched-pair IoU.
- Precision and recall medians silently omit participants with zero denominators.
- Plot bars count participants with at least one detection or match, not detection rates.
- `.checks` are produced only for the exact name `recorder_stage`. Confirm it equals `CAND`, and remove stale files.
- Shape assertions don't verify timestamp alignment. Check saved times, finite values, quaternion norms, and acceleration gravity convention.
- Re-extraction checks only 98% coverage of stored keys, and ignores extra keys. Report both differences.
- Completion counts aren't asserted, and clips with no selected features disappear from them.
- Walk timing only requires one `step_time` and one `stride_time` event in a window. Confirm that matches the inclusion rule.
