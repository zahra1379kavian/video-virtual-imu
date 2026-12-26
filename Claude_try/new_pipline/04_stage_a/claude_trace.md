**Verdict:** I found no definite crash or lag-sign error. Fix B1 and B2 before relying on the outputs. Producers and input CSVs weren't supplied, so column meanings are unverified.

## Blocking

**B1. `gate.py`: T2 gates on the wrong thing.**
- It tests only `lk`. In the protocol, LK is the remedy added *if T2 shows too much noise*, and AllTracker is the stated choice.
- Gate on the exact tracker or refined chain that feeds Stage A.
- Confirm `passed` covers noise ≤0.03 px/frame, gain 0.9–1.1 and no 30 s drift. Reject NaNs, because `.all()` skips them.

**B2. `trace.py`: the attribution claim may be wrong.**
- `flags` share the shape of `correction_m`, so they appear to describe position components.
- WIMUSim accelerometer output is in rotating sensor axes and includes gravity from body orientation. Position XYZ flags don't map one-to-one onto it.
- Either propagate attribution to sensor axes, or label the figure "position-correction components". As is, requirement 4 isn't demonstrated.

## Should fix

- `rms_mm` is repeated under all three bands although it isn't band-specific. It is also per-component RMS, not 3D displacement. Report it once and name it accordingly.
- Attribution averages clips within person, but protocol §7 specifies the median. Medians of the three shares need not sum to 1, so either document the mean as an exception or revise the assertion.
- Shares include invalid frames and clips without tracks (counted as body). Apply `body_valid` and report track coverage.
- `gate.py` only prints authorization. Make the Stage B script enforce it, and assert `gates.csv` has exactly one row.

## Verify or caveat

- T3: each of the 80 rows must apply the right rule: non-inferiority everywhere, plus CI-supported superiority at trunk and arms. Requiring both cached and recorder results is stricter than written; fix that choice before scoring.
- T4: `standing` must include both the body-model CI test and the ≤0.05 shortfall against the report's pipeline.
- `gyro_flag==0` is metadata, not evidence for T5. T5 must compare signals and features.
- The example assumes sensor 0 is lumbar, codes 0/1/2 mean body/track/attenuated, and the chosen clip has a source file. Assert these.
- The 1–3 Hz norm hides axis and sign errors. Call it illustrative, not validation.
