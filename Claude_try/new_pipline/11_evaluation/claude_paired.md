**Verdict:** fix item 1 before using the figure. I found no blocking numerical error in ICC(A,1), Holm, permutation or participant bootstrap. This is from reading only, with helper modules unseen.

**Blocking**

1. `waves.py`, figure: "Body and Stage A share the same gyroscope curve" is wrong. Your assertions make recorder Stage A gyro equal **calibration** gyro (`body_gyr @ mount`), not body gyro. The gyro panels also omit both. Plot `cal`, labelled "Calibration / Stage A (mounted)", alongside Body.

**Resolve before reporting**

2. The protocol's supplementary T4-comparator-plus-calibration analysis isn't in these files. If it isn't implemented elsewhere, add it. Give it separate outputs: `gates()` hard-codes `contrasts.csv`, `turning.csv` and `gates.csv`, so reusing it would overwrite the originals.

3. Holm uses only keys mapped to `MAIN` entries. Confirm this equals "all included keys"; otherwise pad to the full inclusion-list count.

**Caveats**

- `paired.py`: `all` and `moving` means include entries with incomplete key lists. Report the number of complete and partial entries, or label these as available-key means.
- A single undefined entry invalidates a whole aggregate bootstrap draw. Report valid-draw counts, especially where intervals are suppressed. Intervals are conditional on defined draws.
- Differences in amplitude ratio don't indicate improvement: compare distance from 1. For RMSE, negative favors Stage A.
- `preservation` also requires every entry to be complete, which is stricter than the stated no-drop rule. Report it separately from `observed_preservation`, especially given the known missing gait keys.
- The gyro gate is effectively guaranteed by the assertions in `waves.py`. It verifies implementation invariance, not gyro accuracy.
- `gates.csv` covers T4/T5 and preservation only. Don't read it as a Stage B pass without T3.
- T1b's waveform rule and `matched_ok` criterion aren't defined in the supplied protocol, so I couldn't verify them. With 4–5 people, its rank-preservation result is very unstable.
