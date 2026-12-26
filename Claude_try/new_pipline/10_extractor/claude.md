**Verdict:** fix B1–B3 before scoring. This is a static review; imported helpers were not inspected.

## Blocking

**B1. `extract.py` cache collisions.** `private/{name}` and `{name}.csv.gz` omit mode. Reusing a name such as `stage` across simulation modes silently returns old features, as does re-simulating. Namespace by mode and check source and code hashes.

**B2. Frame confound.** `round2` replaces acceleration and gyroscope but keeps body-model orientation; other simulated methods replace both. Stored `body` also uses nominal orientation. This contradicts the docstring and can alter orientation-derived features. Use one convention, or compare only demonstrably orientation-independent features.

**B3. T0 is not implemented.** `folder is None` produces phases, not features, for `worn`, `body` and `rout`. Re-extract `body` through this path and match stored values on identical clips before comparing new methods.

**B4. `features.py --limit` overwrites the full cache.** Give limited runs a separate filename.

## Fix before claiming pass/fail

- Protocol says median within person; code takes means.
- Protocol defines agreement as Spearman; the CLI reports only ICC and Pearson.
- `agree` reads `private/features/`, not `10_extractor/private/`. Confirm the intended scorer.
- Required intervals, multiplicity correction and main-feature filtering are absent from `agree`.

## Protocol design (before Stage A/B)

- A strong slow-motion body prior preserves the sway drift that tracks should correct. Estimate translational and orientation uncertainty separately.
- `P(x_s+d_s)` must predict the same physical point as `u_cs`. Include the patch offset and rotation, or fit displacements.
- Frequency-dependent `W_body` needs a temporal operator, e.g. ‖H d‖²; per-frame weights cannot express it.

## Caveats

- One missing file or extractor error aborts `extract.py`. In `features.py`, failures are dropped and shrink the paired set. Save a failure and coverage manifest.
- `dropna` across all requested methods correctly enforces same clips, but results change with the method list. Freeze that list per table.
- The ICC(A,1) formula is correct.
