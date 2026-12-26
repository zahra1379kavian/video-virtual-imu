**Verdict:** `mesh.cpp` has no blocking errors. Fix items 1–3 in `track.py` before the full run.

**Blocking**

1. **Forward-backward check (`flow`, also in shared `tracking.py`).** The backward pass starts at `a`, the correct answer. On weak texture it can stay there, giving a falsely small `fb`. This contaminates point rejection and T3 uncertainty. Initialise with `q - move` instead.
2. **Stale gating mesh.** Meshes exist every fifth pose sample, but seeding follows video frames, so a mask can be about 67 ms old at 30 fps. Fast limbs may lose valid points or gain wrong ones, biasing uncertainty against speed. Interpolate or render at each seed frame's time.
3. **No registration gate.** `registration` is saved but never checked. A poorly aligned mesh still gates points. Gate per seed frame on a fixed, scale-normalised residual, and record rejections.

**Blocking for steps 2 and 4, not for exploratory recording**

- This produces chained LK displacements, not drift-free positions `u_cs`. Step 4's position term cannot consume them directly. Use a displacement/band-limited term, or a drift-free tracker. Run T2 before treating LK as the chosen tracker.

**Caveats**

- Pose centres and saved `xy` use the nearest sample with no time tolerance. Set NaN beyond about `.7/fps`, and remove the `if False` expression.
- Segments losing every point get NaN counts, not zero kept and the true total. Initialise counts for every seeded segment.
- Alignment assumes decoder `frame.time` and pose frame zero share an origin. Verify on each recorder format, especially `.dav`.
- Gaps over 51 ms reset tracking. Low-frame-rate files may therefore produce no flow.
- Background patches are not checked against the mesh, so people may contaminate them.
- `PARTS` was not supplied: assert that its order matches labels 0–14.
- Mesh depth ordering assumes `camera_axes` returns image-right and image-down axes. Check one side view with a known occluding limb.

The rasterizer's barycentric weights, z-buffer and vertex labelling are correct, as is the similarity fit's site-centred translation.
