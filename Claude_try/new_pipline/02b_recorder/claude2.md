**No protocol text was included**, so I reviewed against the docstring and `claude.md`. `raster`, `inventory.csv` semantics and shared helpers are unverified.

## `track.py`: fix before the full run

**Blocking**

1. **Forward–backward check is still biased.** If forward LK stays at its initial guess, `q=a+move`, so backward initialisation `q-move` equals `a` and `fb≈0`. Textureless points can pass, carrying pose motion. Run the backward pass without `OPTFLOW_USE_INITIAL_FLOW`, and check static or textureless patches given a false `move`.
2. **Background depends on the mesh gate.** A missing or rejected mesh empties all points, including background. A missing body mesh or torso also skips the whole view. At minimum, seed background on rejected seed frames (excluding the pose-derived person region), so controls don't disappear when pose fails.
3. **Stale cache.** `dest.exists()` reuses outputs from older code. Clear pilot tracks or version them.

**Caveats**
- Gaps over 51 ms exclude or fragment low-frame-rate video.
- Clamping the body spline and nearest mocap frame permits frozen poses outside coverage.
- Mesh gating and pose initialisation mean tracks are not independent of pose/body estimates. Don't present their agreement as validation.
- Four clustered points can give unstable rotation and scale. Check point spread.

## `quality.py`: no blocking error for diagnostics

- `accepted` counts sites only, while `points` includes background. Report site attempts and acceptance rate separately.
- Report failed and excluded views from the outcome CSV; these summaries cover successful files only.
- Exclude leftover `*.tmp.npz`.
- `fb` and residual are post-filter consistency measures, not accuracy.

## `claude.md`: outdated

Do not use its verdict for this version. Mesh interpolation, registration gating, pose-time tolerance and segment counts are already addressed. Background seeds inside the render rectangle are checked against the mesh. Its backward-initialisation fix is insufficient (item 1). Its concern that LK displacements are not drift-free positions remains valid.
