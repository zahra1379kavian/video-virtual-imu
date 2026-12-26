**Verdict:** fix items 1–2 before execution. I found no errors in the ICC(A,1), Holm, permutation or shared-bootstrap calculations. This is a static review of the pasted code only.

**Blocking**

1. **T1b can fail on non-estimable keys.** `guard()` includes `complete=(expected==keys)` in `passed`, but the protocol says to use every *estimable* entry. A key with n<4 or a constant method fails the gate. Report completeness separately.

2. **T5 can pass with a turning feature missing.** `len(angle)>=8` is loose. The labels suggest nine turning entries: four 360° turn and five TUG (180° turn, turn-and-sit, peak speed, mean speed, step count). Name them explicitly, verify the internal feature names, and require all of them to be finite.

**Verify before running**

- `gyro_guard.csv` must come from the current `recorder_stage` versus its calibration-only counterpart. Row and clip counts do not establish this.
- `cal` must use the same recorder mounting and calibration as `recorder_stage`. Otherwise T5 and `delta_position` mix two changes.
- `rout` must be the *matched* router required by T4.
- Assert that the chair-velocity entry exists. A misspelled key currently becomes NaN and looks like a scientific failure.

**Caveats**

- `strong` requires every included key to be estimable. The protocol says "all **eligible** keys". Either use eligible keys or document this stricter rule.
- A constant output from any comparator removes that key for all comparators, including the candidate. Report these separately from low-n exclusions.
- T4's 20 standing results can each average only a subset of keys. State whether this is acceptable.
- `complete_keys` in `gates.csv` is an extra diagnostic, not a stated T4/T5 requirement.
- Passing these gates does not clear T2/T3, so it must not be reported as overall qualification.
- `whole()` should convert infinities to NaN, as `input_table()` does; otherwise the `valid.sum()` assertion can fail.
- `pivot_table(..., aggfunc='mean')` silently averages duplicate clip-key rows. Assert uniqueness.
- In the figures, only Recorder A has intervals. Full-recording CFS points may use different participants from the same-clip points, and their n is not shown. Say both in the caption.
