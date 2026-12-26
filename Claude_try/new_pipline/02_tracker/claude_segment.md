**Verdict:** `segment.py` can run. Fix item 1 before using `score` or `gate.py`. No separate protocol was included, so I checked against the docstrings and stated gates.

**Blocking**

1. **`bench.py:score` can pass false motion.** All five sinusoids are fitted, but those with zero amplitude are never checked. Their power is also removed from the residual. A static stimulus with a 10 px, 0.5 Hz output would pass noise, drift and gain.
   - Require `observed_px <= tolerance` wherever `px == 0`, using a tolerance fixed beforehand.
   - Also gate on error against true `dx`, such as step RMSE. Residual differences barely register slow wander or off-frequency low-frequency artefacts.

2. **`recorder_lk` is not the recorder estimator.** This blocks any claim that it validates `02b`.
   - `segment.py` initialises LK from the previous fitted shift, while `track.py` uses pose-centre displacement clipped to ±80 px.
   - Seeding also appears to differ (`base.seed` versus the explicit `goodFeaturesToTrack` settings).
   - Match these using an oracle-free equivalent, or rename it as a texture-only LK variant and correct the "real motion estimator" comment in `gate.py`.

**Caveats**

- **Failed fits:** `segment.py` adds zero displacement, permanently offsetting later positions. Full-coverage gating rejects these runs, but their gain, drift and error values are unreliable. Break segments or mark subsequent absolute positions invalid.
- **Scope:** only horizontal rigid translation is tested. This says nothing about vertical motion, rotation, deformation, occlusion or mesh gating.
- **Mesh timing (`track.py:mesh`):** clipped spline times and nearest-motion indices can silently freeze pose outside coverage. Reject samples beyond a time tolerance.
- **Stale outputs:** cached tracks and benchmark arrays are reused after code or input changes. Clear them or record a code/configuration hash.
- **Run order:** run all six `segment.py` outputs before `bench.py score`, then run the gate.

The row count of 240 in `gate.py` is consistent (8 methods × 6 stimuli × 5 frequencies). Its fail-closed logic is sound, but it inherits item 1's false passes.
