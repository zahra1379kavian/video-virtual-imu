**Verdict: fix items 1–3 before running.** I reviewed `observe.py` statically. `tracks.py`, `vimu.py` and the Stage A/T3 scorer weren't supplied, so leave-one-task-out, development-only fitting and fusion are unchecked.

**Blocking**

1. **Mismatched differences.** LK gives a one-frame difference, but `expected` is a central `np.gradient` interpolated to the midpoint. At 30 fps and 6 Hz their gains are about 0.94 and 0.76, so even perfect tracking leaves a body-shaped "correction". Use `expected = axes(tm) @ (pos(ts) - pos(ts-dt))`, interpolating positions.

2. **Perspective term missing.** `uu*depth` gives `Z·du/f`, but lateral motion is `d(uZ/f)`. The omitted `(u-centre)·dZ/f` leaks motion along the line of sight into the correction, especially off-centre during walking and TUG. Add it using site positions and the principal point, or restrict and flag affected samples.

3. **Unverified track contract.** Confirm that `deltas[k]` means `k-1 → k` (the reverse convention shifts by a frame, 72° at 6 Hz). Also confirm column meanings, site order, and that `ts` and `video_t` share a clock. Column 2 is unused. If it is the fit residual, column 3 may not be what `loss` assumes.

**Fix, or declare as a protocol deviation before T3**

- `residual` is temporal roughness of the step, not point agreement within a segment. Like `speed`, it rises with real fast motion, so it may downweight exactly what tracks should recover. Use saved fit residuals if available. Otherwise, a T3 failure applies only to these proxies, not to Step 3 generally.

**Caveats**

- Unseen samples enter `q` as artificial zero motion before smoothing. Use mask-normalised smoothing.
- `seen[idx]` takes the following sample. Require both bracketing samples.
- Missing background drops the observation, contrary to the "subtracted only when measured" comment. State which behaviour you intend.
- Unusable reruns leave old `.npz` files behind. Delete them or filter strictly by `views.csv`.
- Plot labels are hardcoded. Derive them from `out.index`.
- The first `plane=` assignment is dead code.
- These are per-site LK patches from one camera, so T3 does not test segment-wide or multi-camera tracking.

**Before the full run**

Feed synthetic tracks projected exactly from `body_pos`, including depth motion at an off-centre position. All bands of `plane` should be near zero. Then add a known 4 Hz lateral displacement and check its gain, sign and timing.
