**Verdict:** I found no definite blocking bug in the supplied code. Resolve the three pre-run items below; `fit.py`, `observe.py` and `sync.py` weren't supplied.

**Before running T3**

1. **`uniform` isn't "equal track precision"** (`refine_a.py`). `share=support` replaces the body model's image-plane signal fully wherever support is 1. This is an "always tracks" control, so beating it doesn't show that uncertainty helps. Either rename it, or add a constant-precision control fitted without quality features, on the same four tasks.
2. **Depth attenuation `a` is unbounded here.** Confirm that fitting constrains it to [0,1], or assert it in `refine`. Otherwise it can amplify or invert depth motion. `test.py` uses `keep=False`, so the `flags` assertion won't catch this.
3. **Fix the gate definition** (`test.py`). `lo>0` is required in every trunk/arm band, including slow, for every task (40 cells). The protocol expects the body model to be strong below 1 Hz. If only 1–6 Hz was intended, change it now.

**Verify**
- Each `{task}.npz` excludes that task **and** evaluation participants, including any normalisation or selection.
- `sync.lag_samples` follows the sign assumed here. The edge masking matches that shift.

**Caveats**
- Use `cal`, not `body`, as the gate comparator. Primary `r` should match if `M` is a fixed proper rotation, but `fixed` won't.
- Time-varying `w` and support add acceleration through their derivatives. Check for artefacts at dropouts; the 6 Hz filter may not remove them.
- `flags` are per band and use a diagonal approximation. They aren't one final provenance label per output axis, as Step 5 describes.
- `build.py` applies the `all` model to development people too. Label those results in-sample and exclude them from T4 evaluation.
- Stage A adds explicit depth shrinkage, but the protocol's `d' W d` alone leaves unobserved depth at the body estimate (`d=0`), not zero motion. Correct the equation to match the intended method.
- T3 passing wouldn't establish T4: clinical features, ICC and frailty relations remain untested.
