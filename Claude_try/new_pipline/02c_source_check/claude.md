**Verdict: fix `extended.py` before running.** No separate protocol was included, so I reviewed against the docstrings. This is a static review; helpers and `raster.so` were not visible.

## Blocking
**`extended.py`: the `track.P` override breaks tracking.**
- With `fork`, workers inherit the new `P`, so `track.init` looks for `02c_source_check/private/raster.so`. Unless a copy is there, the pool breaks.
- With `spawn` or `forkserver`, the override is lost, and tracks go into the locked `02b` directory.

Remove the parent override and use:
```python
def init_extra():
    track.init()   # loads the original raster
    track.P = P    # redirects outputs
```

## Verify before running (blocking if true)
- **Subject collision:** if `checked.csv` already has `subject`, the merge creates `subject_x/y`, and `x.subject` fails.
- **Path isolation:** patching `fit.P` does nothing if `build` imported `P` directly or has its own paths. It could silently use locked observations.
- **No refitting:** confirm `build.run(...,'all')` and `score` estimate no parameters or mount from these clips.
- **Clock:** `recheck.py` updates `origin` and `first` but keeps the old `offset`. Confirm it is finite and valid for the proven source. `body_offset` also needs a valid main row.
- **Rasterizer:** nearer depth must win (larger projected z appears farther), and labels must be written as `label+1`.

## Caveats
**`recheck.py`**
- A missing provenance entry or verifier exception aborts the whole audit. Record it per job.
- Ensure `private/` exists.

**`extended.py`**
- Report attempted, tracked, scored and failed clips and subjects.
- `extra.csv` is descriptive. Do not compare it directly with locked results from different clips.
- Cached tracks may be stale after source or timing changes.

**`track.py`**
- Backward LK has no initial displacement, unlike forward LK. This may preferentially reject fast motion; report rejection against speed.
- Body splines are endpoint-clamped and mocap lookup has no maximum time gap. Mask unsupported times to avoid frozen poses affecting registration.
- `fits[:,6]` is unweighted RMS including outliers, not the robust fit's inlier error.
- The `dest.exists()` shortcut precedes the provenance check and has no version check.

The similarity transform and site-centred translation are mathematically correct. The main image-to-IMU time conversion is consistent, provided `offset`, `start` and `end` follow that convention.
