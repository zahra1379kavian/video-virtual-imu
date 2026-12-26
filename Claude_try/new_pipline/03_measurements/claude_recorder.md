**Verdict: fix 1 and 2 before treating T3 as the protocol test.** This is from reading the code only; helpers such as `vimu` and `sync` weren't supplied. Since T3 has apparently run already, label any rerun post hoc.

**Blocking**

1. **Time-varying weights corrupt acceleration** (`refine_a.py`). You differentiate `w·p`, which gives `w p'' + 2w' p' + w'' p`. The last two terms are artefacts, potentially large where support tapers quickly (especially the 0.04 s recorder taper) over slow displacement. The error model was fitted without them. The WIMUSim equivalence assert cannot detect this. Blend increments or accelerations consistently, or make weights slow enough, and report `dd(wp) − w·dd(p)`.

2. **LK "residual" is not a fit residual** (`observe.py`). `uu − trend` is temporal roughness, so genuine fast motion lowers track weight, exactly where tracks should help. Use a spatial fit residual. Otherwise declare this a protocol deviation and don't attribute a T3 failure to step 3 generally.

**Important**

3. **`b/(b+t)` assumes independent errors** (`fit.py`). Tracks reuse body depth, camera axes and orientation. If `e_track = e_body + noise`, the best weight is zero, but this formula can give nearly 0.5. Fit the gain directly, as for depth: `w = −E[e_body·Δ]/E|Δ|²`, clipped to [0,1], conditional on quality.

**Caveats**

- **Gate** (`test.py`): including `cal` and requiring positive intervals separately for mid and high bands in every task is stricter than the written T3. Declare the rule and report the protocol version too.
- **Alignment:** each method gets its own cross-half rotation from the scored participant's worn data. Time alignment is shared, rotation is not. Correct the docstring and report `fixed` alongside `r`.
- **Feature outputs:** `build.py` uses the `all` model, including for development participants. Exclude those five from T4; these outputs are not leave-one-task-out.
- **Recorder branch:** choose it as the Stage A candidate without using T3 scores, or disclose the selection. T2 eligibility remains pending unless run elsewhere.

The depth-attenuation regression, mount rotation direction and main array broadcasting look consistent.
