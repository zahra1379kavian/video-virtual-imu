# Why the two virtual IMU figures look alike

22 December 2026 · At least two falls in the previous year · Six cases

**The two analyses share much of the same signal by design.** [Figure 1](../../../results/Claude_suggestion_FPF/virtual_IMU/figures/prior2_auc_by_test.png) uses the AllTracker router. It chooses among four candidates separately for each clip, sensor site and signal. One candidate is the unmodified GVHMR + WIMUSim body simulation. [Figure 2](../../../results/Claude_suggestion_FPF/virtual_IMU/gvhmr_wimusim/figures/prior2_auc_by_test.png) uses that simulation throughout. Both screenshots matched the saved PNGs by SHA-256. The files, caches and fits were separate. The video branch was identical by design.

**Use the comparison to describe what routing changes relative to the body simulation.** It cannot establish independent replication. Both branches originate in camera recordings. The router also learns from worn-sensor waveform errors on other participants.

![Signal overlap and case–control rankings](../../../results/Claude_suggestion_FPF/virtual_IMU/source_audit/prior2_overlap.png)

## What reached the models

One trace is the entire three-axis recording at one site in one clip. The table counts only the paired participants and clips that supplied a UniMTS window. Each AUC uses the mean of the encoder and movement-feature probabilities. A changed pair means the ordering of a held-out case and control changed between runs.

| Test | Body acceleration selected | Exactly equal acceleration | IMU AUC, router | IMU AUC, simulation | Changed IMU pairs | Changed combined pairs |
|---|---:|---:|---:|---:|---:|---:|
| Walk | 12,105 / 12,105 | 11,700 | 0.652 | 0.652 | 0 / 204 | 0 / 204 |
| Turn | 570 / 570 | 540 | 0.583 | 0.583 | 0 / 192 | 0 / 192 |
| Five sit-to-stands | 568 / 570 | 538 | 0.823 | 0.828 | 1 / 192 | 0 / 192 |
| Timed Up and Go | 1,095 / 1,095 | 585 | 0.676 | 0.676 | 0 / 204 | 0 / 204 |
| Sway, eyes open | 77 / 555 | 77 | 0.790 | 0.769 | 28 / 186 | 12 / 186 |
| Sway, eyes closed | 67 / 600 | 60 | 0.813 | 0.808 | 15 / 198 | 9 / 198 |

For sit-to-stand, only the two feet in one clip switched acceleration pathways. The IMU-only correct count went from 158 to 159. Both combined models got the same 167 of 192 pairs right. For eyes-closed sway, 15 pairs switched order, but the net change was only one correct pair (161 to 160). Both values round to 0.81 in the screenshots.

Across **all 1,040 generated clips** from 40 participants, the router selected the body for 14,557 of 15,600 accelerometer traces (93.3%) and 14,619 gyroscope traces (93.7%). Exactly 13,515 accelerometer and 13,578 gyroscope traces were numerically identical. Orientation and angles followed the gyro choice. The accelerometer and gyro choices differed at 208 clip–site combinations. The encoder used acceleration only. The movement features used the signals specified for each measure.

Of the body-selected accelerations, 14,542 were within 1e-8 m/s² sample by sample. The remaining 15 were one recovered TUG clip. Its replay used the video timestamp rate of 128.007662 Hz. Using the native tick rate of 128.008193 Hz reduced the maximum discrepancy from 0.0001923 to 2.3e-12 m/s². No TUG pair changed order. Every non-body acceleration differed from the simulation.

## Quality and validation limits

- **Sway peaks warrant review.** An exploratory screen of vector magnitudes above 20 m/s² found five non-body traces in four participants and one hand trace shared by both runs. The five non-body peaks ranged from 20.3 to 53.2 m/s². The corresponding valid worn-sensor maxima were 9.84 to 12.09 m/s². The largest was a frozen-body upper-leg estimate during eyes-closed sway. It reached 52.4 m/s² even after resampling. The screen is a diagnostic chosen during this audit.
- **The fall-classifier folds held out their test participants.** The upstream reconstruction was generated in advance. The router excluded the person receiving a prediction, but a held-out person's worn data could still contribute to routing other participants, including classifier training participants. Five participants also contributed to reconstruction development. They account for three of the six cases. Excluding them leaves three cases, below the protocol minimum of four. No fall labels entered reconstruction. A fully independent test would freeze reconstruction on separate people or fit every learned reconstruction step inside each outer training split.
- **The filled markers use unadjusted p < 0.06.** The protocol used 0.05. Neither previous-year run passed adjustment over the 36 main comparisons. The best combined sit-to-stand adjusted p-values were 0.160 and 0.142. The blue lines omit one case from the fixed ranks without refitting. The tests against shuffled labels do not test the difference between the methods.

### Sway sensitivity checks

These exploratory checks used fresh leave-pair-out fits. The original results and source files are unchanged. The exclusion removed the same participants from both runs within each affected condition. The substitution used only the archived body acceleration for the five flagged non-body sites, retained all participants and recomputed the features and embeddings. Five embedding rows changed. The movement-feature files were byte-identical.

| Virtual IMU only | Eyes open | Eyes closed |
|---|---:|---:|
| Original router | 0.790 | 0.813 |
| Router with five flagged traces replaced | 0.780 | 0.813 |
| Router with affected participants excluded | 0.776 (35 people) | 0.850 (36 people) |
| Simulation with the same exclusions | 0.782 (35 people) | 0.811 (36 people) |

## Checks performed

1. Replayed all 15 sites from saved GVHMR motion with a 6 Hz motion filter, nominal placements, zero noise and bias, and a 0.25 s guard at both ends. All four signal arrays matched the saved simulation exports exactly. Recomputed tilt calibration, all four candidates, the training losses and all 31,200 router decisions from saved tracks, kinematics and paired references. Every selected signal matched its exported array. This starts at virtual IMU generation. Raw video pose estimation and tracking were outside the replay.
2. Matched clip identities, conditions, native ticks, video timestamps, validity and durations. All 237 differing source indices were simulation-local row numbers versus original recording indices. Matching by time gave the same samples with no repeated ticks between clips of a recording. The two reviewed eye conditions were applied consistently.
3. Rebuilt the feature catalog, participant matrix and fall labels from source tables. Recomputed MotionBERT from stored 2D poses, with zero difference in pooled vectors. Recomputed both UniMTS runs using three groups of five sites, 20 Hz and 10-second windows. All six prepared CSV files per run matched by SHA-256. Each run produced 1,309 windows and 234 participant–test vectors. Five short TUG clips supplied no encoder window and three short-only TUG records were repeated. The paired eyes-open comparison retained 37 of 39 participants. The router had 1,024 extra sway feature columns with at most one observation each. None were selected.
4. Refit all six paired previous-year tasks per run in clean folders, including leave-one-out scores, both ridge sensitivity settings, training-fold feature selection and 500 label permutations. All 60 intermediate CSVs matched byte for byte. A separate direct ridge implementation without the embedding rotation reproduced every observed pair ordering. The largest probability difference was below 0.000029. Verified fusion, permutation counts, p-values, omitted-case ranges and figure rendering. Both PNGs reproduced byte for byte.
5. Fixed a cache key collision between the two files named `evaluate.py` and added source and run checks at input, summary and plotting stages. The old routed preparation manifest predates the source field. Its recorded preparation code hash differs from the current script, but the fresh outputs matched. Crossed inputs and results were rejected. The 23 classification tests passed under both source settings, and 10 simulation tests passed.

## Repeat the cross-check

Run from the repository root after preparing both datasets. These commands read the saved candidate cache, both exports and the completed fits. They write only to the separate [source audit folder](../../../results/Claude_suggestion_FPF/virtual_IMU/source_audit/). To compare against a fresh simulation too, add `--replay /path/to/replay` to the first command using the [generation instructions](../../../algorithms/Claude_suggestion_FPF/virtual_IMU/README.md).

```bash
analysis=classification_predictio_task.analysis.Claude_suggestion_FPF.virtual_IMU
.venv/bin/python -m "$analysis.audit_sources" --workers 4
.venv/bin/python -m "$analysis.plot_overlap"
```

[Trace comparisons](../../../results/Claude_suggestion_FPF/virtual_IMU/source_audit/signals.csv.gz) · [All three model inputs and pair counts](../../../results/Claude_suggestion_FPF/virtual_IMU/source_audit/prior2.csv)
