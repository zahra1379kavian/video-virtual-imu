**Verdict:** I found no coordinate-transform or crop-scaling error. You can run this as an exploratory rig diagnostic, but **it cannot decide T6**.

**Blocking for a T6 pass/fail**
1. **Protocol mismatch:** T6 requires a one-time calibration and a clock check within 10 ms. You use estimated rigs (assumed lens, 3–7 px errors) and take offsets as given. Label the output "preliminary geometry; T6 not evaluated".
2. **Pass rule undefined:** fix it before scoring, e.g. per-person median absolute room distance ≤5 cm, plus how many people must pass. Keep hip-centred distance descriptive only, because it removes translation error.

**Check before running**

3. **Person identity:** `track_id >= 0` and a constant ID do not show that the second view follows the participant rather than staff or a bystander. Confirm that the pose files guarantee this, or save box overlays.
4. **Rig circularity:** if the rigs were fitted from these clips' body joints or keypoints, their agreement is partly built in. Report that dependence or hold those clips out.

**Caveats**

5. **Nearest-frame sampling:** pose matching and video decoding each allow 24 ms. At 1 m/s that is 2.4 cm, about half the bar. Interpolate the second view's joints to `t`, or report signed lag. `sampling_ms` currently records only the maximum video lag, not pose/box mismatch or clock error.
6. **Unequal temporal context:** the first view is sliced from a full-clip GVHMR run, while the second is inferred on at most 150 frames. Preprocessing may differ too. Preferably run both on identical windows with the same code.
7. **Selection:** only the first eligible clip per person and camera pair is used. Frame-gap skips and rejections by timing, anchor or length should be counted by reason and person.
8. **Reporting:** save per-person rows and a people-bootstrap interval, not only count/min/median/max. Break results down by camera pair and activity so walking failures are not hidden.
9. **Fallback:** failing T6 does not show that "velocities only" is valid. Differencing removes a constant position offset, but not rotation, scale, timing or changing depth error. Compare room-frame velocities before using that fallback.
