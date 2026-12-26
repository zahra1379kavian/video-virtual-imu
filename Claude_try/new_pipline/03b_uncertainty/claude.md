**Verdict: fix items 1–3 before running `fit.py`.** The `tr = err + ch` sign, mount rotation direction, product-rule lift and task exclusion look correct.

**Blocking**

1. **Body and track errors use different samples.** `base.body` uses all windows, but the track regression uses only `support>.8`. Their relative precision is confounded by which windows track well (likely stiller, easier ones). Fit both on the same supported windows.
2. **In-plane variance is mis-scaled.** `projected` and `tr` have two degrees of freedom, but `mean(..., axis=1)` divides by three. Depth `d*d` has one. Use `sum/2`; otherwise `b` and `w` are inflated 1.5× relative to `z`.
3. **Unusable views have no fallback.** `one()` deletes the file, while `errors()` always loads it. One unusable development clip crashes fitting, and held-out scoring would crash or drop clips. Save a zero-support observation so these clips use the body model.

**Should fix, or label as heuristic**

4. `depth_share = d²/(d²+z²)`, built from geometric means, is not the least-squares attenuation. With `m = d − z` (the body's depth component), use `a = clip(Σdm / Σm², 0, 1)`, weighting people equally. Apply the same `a` to the no-tracks control, and convert it to precision as `z = b·a/(1−a)`.

**Caveats**

- `residual` is temporal roughness, not segment-fit residual. Real 3–6 Hz motion raises it and may downweight useful tracks. Report it as a proxy.
- Unsupported samples get `q=0`, which looks like perfect quality. Stage A must multiply track precision by `support`, giving exactly zero when unsupported.
- `plane` is a correction to the body model, not absolute position: use `u = Px + plane`.
- Log-MSE fitting estimates geometric-mean error, not variance. Check calibration on held-out data.
- Verify the hardcoded principal point for every source resolution, and polynomial depth extrapolation outside `good` frames.
- `err` and `ch` are filtered over different extents (valid slice versus whole clip). Trim edges.
- The mount is refitted here. It uses the round-two method, not necessarily its frozen placement; state this.
- T3 must compare body, uniform tracks and the model on identical samples, including unsupported ones. Its scoring code was not supplied.
- The relaxed camera margins depart from `PIPELINE.md`; report the original screen alongside, as planned.
