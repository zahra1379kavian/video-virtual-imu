**Verdict:** I found no definite statistical error in the plotting or report code. Fix or verify items 1–3 before running. This is a static review; `clinical.py`, the CSVs and the README weren't supplied.

**Blocking until verified**

1. **Feature labels are positional** (`figures.py`, `report.py`). Only group lengths are checked, so a different order in `ENTRIES` would silently mislabel results. Use an explicit `(group, feature) → label` mapping and assert that its keys equal `ENTRIES`.
2. **Missing `strong` or `n` values are mishandled.** `NaN` is truthy:
   - A missing `strong` turns a row green.
   - A missing `n` crashes `int(count)` in the figure and prints `nan` in the report.

   Assert that `strong` is nonmissing boolean, and test `n` with `pd.notna(n) and n > 0`. A float `n` will also print as `35.0` in the report.
3. **Partial-key entries can look complete.** Entry means use only eligible keys (≥10 people), but neither output shows how many contributed. Display eligible/original keys, for example `2/3`. Confirm that upstream `strong` requires the full original list and ≥20 people per key.

**Caveats to address in the outputs**

- **Candidate status:** call "Recorder A" an exploratory recorder diagnostic. Show the T2/T3 outcome next to the results, unless the README already states it prominently.
- **Cohort:** the HTML scorecard should state that it covers the 35 non-fitting participants, with no independence from the research history.
- **Complete-panel losses:** explain that gait speed and stride length are sparse or empty because of round-two clip availability. Link the supplementary restricted-comparator analysis separately, without substituting its values.
- **Other availability:** confirm that the README shows chair turn-and-sit availability, since it has no eligible key.
- **Sample size:** "minimum paired n" refers to reconstruction pairs. CFS and whole-recording associations may use different denominators, so say so.
- **Axis clipping:** check that no ICC estimate or interval falls outside ±1.05.

**Privacy check** (`report.py`)

`output.get_text()` misses participant IDs or local paths in `href`, `alt` and other attributes. Scan the serialized HTML with base64 image payloads removed. Text rendered inside PNGs still needs a visual check.
