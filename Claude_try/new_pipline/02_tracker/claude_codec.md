**Verdict:** fix two blocking issues first. `codec.py`'s shift sign, derivative, normalization, RGB/luma handling and sine/cosine indexing are correct.

## Blocking

**1. Magnitude alone cannot show the drive survived (`codec.py`).** `hypot` accepts wrong-phase or codec-generated energy as signal.
- Save the in-phase (sine) and quadrature (cosine) coefficients, gain and phase for each tone and stage.
- Report complex residual `|(a + ib) − drive|`, where `a` is sine and `b` cosine.
- Show Static HEVC beside it as the floor. It is one realization, not a confidence bound, so don't simply subtract magnitudes.

**2. Lost points can be re-seeded with a hidden offset (`bench.py`, AllTracker/CoTracker).** If `arr[-1]` is NaN, `pos` keeps the position from 100 frames earlier. The next chunk tracks whatever texture is there, but displacement is still measured from the original `points`. This biases the median while the point counts as covered.

Fix: keep an `alive` mask and NaN that point in all later chunks. Then rerun the cached `all`/`co` outputs and their `_lk` refinements, since existing files are skipped.

## Check before scoring

- **`segment_lk`:** its producer wasn't supplied. Confirm `delta[:,0]` is cumulative displacement from frame 0, not a per-frame increment. Also confirm that `count` marks broken integration as unavailable.

## Caveats

- **Codec contrast:** decoded luma gain scales the projected amplitude. Also report a sensitivity fit with per-frame brightness gain and offset.
- **Interpretation:** this is one linear, first-template projector. Failure does not prove HEVC destroyed the information, and success does not show a tracker can recover it without the oracle texture.
- **Template match:** RMSE < 15 gray levels is a loose identity check. Sharing the crop function with `bench.py`, or saving the source template, would be safer.
- **Partial coverage:** gains and phases from gapped series remain diagnostic only. Display `available` and `min_points` beside them. Both pass gates already require full coverage.
- **Scope:** results cover one texture, horizontal translation and one encoding per stimulus. Label `codec.py` as post hoc if added after seeing T2 results.

The benchmark and stricter gates otherwise match the protocol's thresholds.
