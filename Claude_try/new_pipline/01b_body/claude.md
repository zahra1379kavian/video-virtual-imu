**Verdict:** single-camera coverage is usable as an exploratory proxy after checks 1–2. Do not yet quote union coverage as stitchable. This is from reading the code only.

**Blocking until verified or fixed (`01_coverage/run.py`)**

1. **Offset convention:** `off=syncs.median()` replaces `origin-base`. If experiment 23's `offset_s` is a residual after OCR or clip alignment, tracked cameras are badly misplaced. Confirm it, and compare both values per camera.
2. **Worn-to-video lag:** the first clip's `lag_samples` shifts the whole six-minute walk. Assert that lag agrees across that person's clips, or quantify drift. Otherwise cycles can cross visibility boundaries wrongly.
3. **Union coverage:** OCR-only cameras enter `union` regardless of clock uncertainty, so strides can be assembled across misaligned handovers. Restrict the primary union to reference and accepted cameras; report OCR inclusion as sensitivity.

**Coverage caveats**

- `eroded` is not a guaranteed lower bound: the 0.05 s track bound is unvalidated.
- `ids>=0` does not itself establish that the person is the participant. Verify identity selection.
- Conflicting accepted offsets (range >0.05 s) silently become `ocr`. Flag them.
- Summaries omit unavailable cameras, so medians cover different people. Show paired or all-40 results, distinguishing missing processing from zero visibility.
- Five bilateral strides is descriptive only, not evidence of feature reliability.
- Cleaned landmarks may overstate visibility if cleaning fills occlusions.

**`clocks.py`**

No logical error visible. Check that it reproduces the frozen accepted set, including refined rows, which have no peak-margin criterion.

**`01b_body/audit.py`**

No blocker for a basic audit, but it supports less than its description:

- **Completeness:** check that `mot_times` is finite, increasing and spans `c['t']`. A short motion segment currently passes.
- **Frame:** `hip_height` is computed but never reported or tested. Verify site 0, z-up and plausible height.
- **HMR mismatch:** list clips where `raw != hmr`.
- **Plot labels:** hard-coded names depend on group order; map them from `out.index`.
- **Speed:** pooled site speed is not an accuracy check.

As stated, this does not evaluate T1b: no HTD-Refine or smoothing comparator is run.
