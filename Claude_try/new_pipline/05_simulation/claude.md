**Verdict: I found no definite blocking error in the shown code. Run it as an exploratory Stage A, after checking the first two items.** `observe.py`, `vimu` and the T3 scorer weren't supplied.

The algebra checks out: `w/(b+w)` matches the `expit` form, `z/(b+z)` matches the clipped `cross/energy` fit, coefficient indices line up, and the mount direction is consistent.

**Check before running (blocking if violated)**
1. `plane` must be orthogonal to `normal` for every band and sample. `errors()` projects out any along-normal part, but `refine()` applies it on top of depth attenuation. A fused multi-view `plane` that constrains depth would therefore be fitted and applied inconsistently. The protocol's multi-view precision term is not implemented in these files.
2. `plane` must not already be multiplied by `support`, or the taper is applied twice. All four quality variables must also increase with uncertainty, especially confidence and point count, because their slopes are constrained non-negative.

**Fix or state explicitly**
- `uniform=support` means full replacement by tracks (infinitely precise track at full support), not an equal finite precision combined with the body. Rename it or define it that way before T3.
- The weighting assumes independent body and track errors. They share the body estimate, orientation, gravity and worn-reference errors, so call the weights heuristic, not optimal inverse variance.
- `build.py` uses the `all` model, including in-sample development people and tasks. Report T4 on non-development people separately. It is not held-task evidence.
- The newly fitted mount may differ from round two's placement, contrary to pipeline step 5. Verify equivalence. Compare T5 against same-mount `cal`; equality there does not show equality with the archived gyro.
- Clips without observations get no correction, including no attenuation. Report coverage by task and person.
- If `fs` is 30 Hz, repeated `np.gradient` retains only about 57% of acceleration amplitude at 6 Hz. Report this with 3–6 Hz gains.
- The derivative assertion checks that two implementations agree. It does not validate frequency accuracy.

**T3 scorer requirements**
- Load the matching held-task model, never `all`.
- Score only non-development people.
- Apply the original bar in every region, including the trunk and arm intervals.
- Keep `atten` as a separate comparator.
- A T3 failure blocks Stage B, whatever T4 shows.
