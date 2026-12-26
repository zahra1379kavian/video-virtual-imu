**Verdict:** I found no definite crash or arithmetic bug. Check the three blocking items before treating coverage as evidence. `read_clock`, the pose cleaner, inventories and `common.py` weren't supplied.

## Blocking until verified

1. **Clock mapping:** confirm that `ts + (origin - base)` has the right sign and units. `read_clock` must also enforce §4.2's walking acceptance rule (0.05 peak margin); any finite bound currently passes. Otherwise union coverage and worn-lane overlap can be false.
2. **Participant identity:** `track_id >= 0` does not show that the track is the participant. Confirm that cleaning selects the participant in every camera, or a helper or bystander could count.
3. **Video–worn alignment:** confirm that pilot and Sub021 `aligned` files have the same checked offset correction as the main set. A shift affects six-second passes and contained-stride counts.

## Fix or label before interpretation

- **Visibility:** finite cleaned landmarks may include interpolated, low-confidence or out-of-frame points. Inspect the cleaner and overlay samples from each camera. Call this "landmark availability".
- **Union:** temporal overlap does not establish usable 3D hand-over or stitching. Treat it as optimistic potential coverage. "Eroded" handles only clock bounds.
- **Missing cameras:** summaries exclude missing pose or clock rows, so camera medians use different people. Show `n` in the figure and add paired or all-40 operational results, labelling zeros as unusable rather than invisible.
- **Fragmentation:** one failed landmark group on one frame breaks a stretch. Add a prespecified short-gap sensitivity analysis, without replacing the strict result.
- **Strides:** also summarize total contained strides per side across stretches. The maximum alone cannot inform pooled stride variability or T8. Keep it for within-window requirements.
- **Full recording:** everything is clipped to reference `video_t`. Confirm this spans the whole walk, or report it as reference-video coverage.
- **Saved data:** the `side` strings in `cycles` will likely be object dtype, requiring `allow_pickle=True` to reload. Use a fixed-width string dtype.

## Interpretation

T1 can describe potential observation time. It cannot show that stitching restores clinical relationships; that still requires T8 and actual cross-camera reconstruction.
