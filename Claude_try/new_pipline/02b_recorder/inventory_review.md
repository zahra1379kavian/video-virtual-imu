**Verdict: fix B1–B3 before anything uses `inventory.csv`.** This is from reading the code only; I haven't seen the CSVs, `vimu` or `tracks`.

## Blocking

**B1. Clock thresholds contradict §4.2.** `accepted()` defaults to `loose=True` (margins 0.12, walk 0.04), and `build()` uses that default. The protocol requires 0.15 and 0.05, and its "59 kept, all correct" validation is for those. Default to `False`. If experiment 23 really used the loose values, correct the protocol and report their validation.

**B2. Offset reference is unverified and may be mixed.** `views.camera_offset_s` and `sync.offset_s` go into the same `offset` column. If the sync value is camera-to-body-camera, while the study value is video-to-IMU or clip time, you must compose it with the body camera's offset. Write down both definitions and signs, then test on cameras that have both values.

**B3. Sway bypasses acceptance.** For `task=='sway'`, non-main study offsets enter without the clock test, and accepted sync values silently overwrite some of them. This is also a task rule, against requirement 1. Use one precedence rule for all tasks, or document and validate the exception.

## Check before running

- **Offset matching:** the join uses subject, task and cameras, not clip or recording. If a subject-task has several recordings, one offset may be applied to the wrong file.
- **Silent drops:** `len(grp)>1` is discarded the same way as no match. Assert `len(grp)<=1` and report counts of rejected cameras.
- **Provenance:** `is_file()` doesn't prove a file is an original. Allow only verified `status` values and recorder paths. Missing sources become `file="."`; store null instead. Assert offsets and origins are finite.

## Caveats

- The `refined` route (peak ≥0.3, lag ≤0.2 s) and the blind route's peak ≥0.3 and lag ≤2.2 s are not in §4.2. Document them.
- The walking-specific margin is in the protocol but conflicts with "no task label anywhere". State it as a preprocessing exception, or use 0.15 everywhere.
- Frame extraction must handle `source_time_base` and nonzero `source_first_pts_s`. This script only records them.
- `.head(25)` can hide failure groups in the printed summary.
