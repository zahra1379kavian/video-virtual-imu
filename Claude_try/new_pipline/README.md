# What the video IMUs can measure

**Study results · 25 December 2026 · Exploratory analysis**

[Open the offline report](figures/report.html) · [54-feature scorecard](11_evaluation/scorecard.csv) · [Reproduction guide](RUNBOOK.md) · [Original design](PIPELINE.md)

**Keep the previous methods as benchmarks.** The proposed weighting improved trunk acceleration at 1–3 Hz relative to GVHMR. It did not consistently beat simple track replacement, and it fell behind both previous pipelines on standing. Nine movement features agreed strongly with the worn sensors on matched clips. **All nine had identical rank and absolute agreement with GVHMR alone.** The translation correction preserved these strengths without adding to them.

This run produced 15-site virtual signals for 1,040 clips. It tested Stage A as a diagnostic and applied the stopping rules. T3 and T4 failed, so the connected-body Stage B was withheld. The available rig failed the room-position check. Additional cameras were tested for local motion and coverage. There is no validated camera hand-off or reconstructed continuous walk.

## Agreement with worn IMUs

The primary analysis uses the **35 participants outside the five-person fitting group**. Everyone had appeared in earlier research. The results describe this cohort and do not establish clinical interchangeability, individual fall prediction or generalization to new patients.

For the same movement, same clip and same feature definition, take the median within each person. Compute Spearman rank agreement (ρ) and absolute-agreement ICC(A,1) across people. Average over the predefined sides, axes or sensor keys within a feature, then give each feature equal weight. The all-method comparison retained 46 complete entries, including 20 standing entries. Six lacked an included key and two more had too little shared data. Sample size varies by feature.

| Method | Mean ρ | Mean ICC | Entries with ρ ≥ 0.75 | Mean ρ against whole worn recording |
|---|---:|---:|---:|---:|
| GVHMR | 0.535 | 0.470 | 12 | 0.491 |
| Mount calibration only | 0.535 | 0.470 | 12 | 0.491 |
| Depth attenuation only, recorder | 0.532 | 0.484 | 12 | 0.496 |
| Uniform tracks, recorder | 0.561 | 0.524 | 12 | 0.521 |
| Stage A, archived tracks | 0.568 | 0.533 | 12 | 0.521 |
| **Stage A, recorder tracks** | **0.559** | **0.518** | **12** | **0.522** |
| Report pipeline | 0.663 | 0.569 | 16 | 0.594 |
| Round two | 0.670 | 0.561 | 17 | 0.603 |

The supplementary paired bootstrap puts Stage A's mean ρ difference at **+0.024 [−0.016, +0.071]** versus GVHMR, **−0.104 [−0.159, −0.047]** versus the report, and **−0.111 [−0.171, −0.051]** versus round two. For the 26 moving entries alone the difference from GVHMR was −0.0003 [−0.013, +0.012]. On all 40 participants, including the fitting group, 48 entries were estimable. Mean ρ was 0.618 for recorder Stage A, 0.600 for GVHMR, 0.698 for the report and 0.694 for round two.

[Matched results](11_evaluation/same.csv) · [Paired intervals](11_evaluation/feature_differences.csv) · [Whole-recording results](11_evaluation/whole.csv) · [All 40](11_evaluation/all40.csv) · [Analysis rules](11_evaluation/PROTOCOL.md)

### Which measurements agreed strongly

Here n is the smallest paired sample across keys. The ratio is mean absolute virtual magnitude divided by mean absolute worn magnitude. A value of 1 indicates the right average scale. Numbers in brackets are pointwise 95% participant bootstrap intervals.

| Matched movement feature | n | ρ | ICC(A,1) | Ratio |
|---|---:|---:|---:|---:|
| Cadence | 35 | 0.985 [0.949, 0.997] | 0.978 [0.958, 0.992] | 0.997 |
| Step time | 35 | 0.961 [0.910, 0.979] | 0.964 [0.937, 0.979] | 1.000 |
| Stride time | 34 | 0.917 [0.801, 0.970] | 0.772 [0.636, 0.906] | 1.001 |
| Timed Up and Go (TUG) 180° turn duration | 31 | 0.875 [0.735, 0.948] | 0.859 [0.702, 0.947] | 1.014 |
| Five chair rises, total duration | 23 | 0.990 [0.937, 1.000] | 0.996 [0.993, 0.999] | 1.002 |
| Lowering duration | 32 | 0.832 [0.605, 0.940] | 0.894 [0.714, 0.959] | 0.968 |
| 360° turn duration | 23 | 0.952 [0.847, 0.994] | 0.955 [0.855, 0.997] | 0.996 |
| 360° peak angular speed | 23 | 0.919 [0.809, 0.957] | 0.936 [0.854, 0.966] | 1.043 |
| 360° mean angular speed | 23 | 0.987 [0.954, 0.994] | 0.991 [0.982, 1.000] | 0.985 |

The prespecified strong-agreement rule required all keys, n ≥ 20, mean ρ and ICC ≥ 0.75, both lower bounds above 0.50, and positive key-level associations surviving Holm correction at 0.05. There were **71 planned keys within the 54 entries**, 67 scored. Missing keys counted as p = 1. Two-sided tests used 19,999 permutations. The 2,000 bootstrap draws resampled participants together across methods and keys. Descriptive comparisons and associations with the Clinical Frailty Scale (CFS) use pointwise intervals.

**Availability is a separate limitation.** Five-rise duration matched well where it was returned, but only 27 of 40 had a paired estimate before the common-method screen. It misses T10's 30-person availability threshold. For the TUG 180° turn, ρ dropped from 0.875 on matched clips to 0.408 against the full worn recording. The distinction matters for interpreting short clips.

### Frailty and weaknesses

- CFS associations were similar for the TUG 180° turn duration (virtual 0.822, worn 0.825), cadence (−0.347, −0.363) and mean 360° angular speed (−0.485, −0.484). These describe associations with CFS in the observed sample.
- Stride-time SD had ρ 0.578 and ICC 0.706 on clips. Its correlation with CFS was 0.246 virtually and 0.153 for worn clips, against 0.608 for the full worn recording on the matched subset. The clip estimate had only 0.436 agreement with the full recording.
- Harmonic ratio had ρ −0.060 and ICC 0.014 in 15 people. Gait acceleration RMS had ρ 0.621 and ICC 0.407. Its virtual CFS association of −0.527 differed from the worn value of −0.060. That discrepancy makes an apparent clinical association hard to interpret.
- TUG rise duration, return duration and turn step count had ρ of 0.466, 0.528 and 0.385. Even the higher TUG peak and mean angular speed estimates had only 16 paired people. No standing entry met the full strong-agreement rule.

[Movement agreement, absolute agreement and CFS](11_evaluation/movement.png)

[Standing agreement, absolute agreement and CFS](11_evaluation/standing.png)

The figures show the minimum matched n beside each feature and intervals for recorder Stage A. The whole-recording CFS points can have different denominators. See the [exact keys](11_evaluation/same_keys.csv) and [whole-recording keys](11_evaluation/whole_keys.csv).

## What changed in the signals

These are frozen-model results against worn accelerometers on paired site windows. Each cell shows **waveform correlation / RMS ratio**. A ratio above one means excessive amplitude. The study's trunk group includes lumbar, sternum and forehead. The arm group includes upper arms, wrists and hands.

| Method | Trunk 1–3 Hz | Trunk 3–6 Hz | Arms 1–3 Hz |
|---|---:|---:|---:|
| GVHMR | 0.297 / 1.915 | 0.045 / 2.796 | 0.275 / 1.615 |
| Mount calibration only | 0.297 / 1.915 | 0.045 / 2.796 | 0.275 / 1.615 |
| Depth attenuation only | 0.338 / 1.361 | 0.037 / 1.869 | 0.298 / 1.268 |
| Uniform tracks | 0.453 / 1.193 | 0.177 / 1.507 | 0.405 / 1.210 |
| **Recorder Stage A** | **0.395 / 1.197** | **0.080 / 1.606** | **0.336 / 1.244** |
| Report pipeline | 0.330 / 1.555 | 0.050 / 2.161 | 0.296 / 1.498 |
| Round two | 0.576 / 0.949 | 0.318 / 0.969 | 0.480 / 1.073 |

For trunk acceleration at 1–3 Hz, Stage A reduced RMSE from 0.905 to 0.615 m/s². The correlation gain was +0.098 [0.075, 0.120] versus GVHMR and +0.058 [0.045, 0.071] versus attenuation alone. The deficits were −0.058 [−0.073, −0.043] against uniform tracks and −0.180 [−0.206, −0.153] against round two. At 3–6 Hz, waveform recovery remained weak despite reduced amplitude error.

The primary waveform score is normalized inner product over time and axes with a proper rotation fitted on the opposite half of the paired window. This uses reference information during scoring and can absorb constant mounting differences. With fixed axes, 1–3 Hz trunk correlation was 0.333 for calibrated GVHMR, 0.411 for Stage A and 0.580 for round two. Each window required 2.5 contiguous seconds. All methods used identical finite samples and the same frozen video-to-IMU lag. Within person, the summary takes medians across site windows within task, then averages available tasks. It then averages people. Intervals on paired waveform differences use 5,000 participant resamples.

[Accelerometer and gyroscope correlation and amplitude](11_evaluation/signals.png)

[Paired changes in correlation with 95% intervals](11_evaluation/wave_differences.png)

[All signals by region](11_evaluation/signal_summary.csv) · [Per task](11_evaluation/signals.csv) · [Paired differences](11_evaluation/wave_differences.csv)

## How the decisions were made

### T0 and T1 · Scoring and coverage

Re-extraction covered 1,040 clips. The historical means reproduced all 48 estimable entries with 19 / 14 / 15 for GVHMR and 25 / 15 / 8 for the report in the high, middle and low rank-agreement groups. Maximum absolute ICC discrepancy was under 6 × 10⁻⁹. The new analysis uses medians, a different participant subset and a stricter common clip intersection. The historical counts therefore belong to a different comparison.

[Historical score reproduction](00_scoring/replication.png)

Full-walk landmark visibility was checked across 40 people and five cameras. Using the relaxed clock screen increased median straight walking in the union of views from 132.1 to 139.6 seconds. The median longest uninterrupted straight stretch stayed at 4.03 seconds. Only nine people reached five complete strides on each side in one stretch. Clean head, trunk, limb and foot landmarks indicate potential visibility. They cannot verify identity or continuous 3D measurement.

[Coverage by camera and visibility rule](01_coverage/coverage.png)

### T1b · Body model

All clips had stored 15-site trajectories. There were 1,038 with raw motion. Some recovered motion files used a different clock. The tracker compared pelvis alignment before choosing a time origin and rejected failed registrations. [HTD-Refine](https://github.com/ant-research/HTD-Refine) ran on all 40 development clips from five people using the supplied, checksum-verified weights. The smooth control matched HTD's RMS positional joint jerk within 1% on every clip. Angular jerk was not matched.

| Development comparison | 1–6 Hz acceleration r / ratio | Gyroscope r / ratio | Jerk (m/s³) | Approx. depth ratio |
|---|---:|---:|---:|---:|
| GVHMR | 0.181 / 1.347 | 0.283 / 0.872 | 60.36 | 2.249 |
| Jerk-matched GVHMR | 0.231 / 0.867 | 0.283 / 0.766 | 36.75 | 1.707 |
| HTD-Refine | 0.492 / 0.699 | 0.350 / 0.742 | 36.75 | 0.736 |

The acceleration gain over matched smoothing was +0.261 [0.206, 0.309] using a 97.5% interval for the two signal families. Depth is projected in a model-derived frame. The strong-feature safeguard failed on two of 11 entries. Step time dropped from 0.987 to 0.750 and rising duration from 0.800 to 0.600. Only 34 entries could be examined with four or five people, so these estimates are unstable. Per T1b, the base remains GVHMR.

[Body trajectory inputs](01b_body/body.png)

[HTD comparison with matched smoothing](01b_body/bench.png)

### T2 · Tracker performance

TRACKER_RESULTS

[Known-motion tracking error and gain](02_tracker/bench.png)

### Recorder measurements and track quality

The primary inventory yielded 997 original-recorder views for 1,040 clips. The other 43 used calibrated GVHMR without an image update. Of 2,794 additional view candidates, 147 lacked a registered mesh and 23 lacked proven source files. Of the 2,624 tracked additional views, 32 had no fitted body site. Unsupported measurements contribute no direct image weight.

- Rerunning Lucas–Kanade (LK) on full-resolution recorder frames retained **56,760,207 primary and 74,050,526 additional point observations** after filtering. They are repeated frame observations. Median fit fractions were 84.6% and 38.1% of site frames. Median within-view point residuals were 0.213 and 0.347 pixels. Median forward–backward errors were 0.017 and 0.028 pixels.
- The rendered mesh selects seed points. Forward LK is pose-initialized and reverse LK is unseeded. The robust similarity fit estimates translation, in-plane rotation, scale and residuals. Saved point diagnostics include acceptance, photometric error, reverse consistency and fit residual when estimable. These are quality indicators without a calibrated probability interpretation. A consistently moving patch of clothing can still move differently from a sensor.
- A later [source check](02c_source_check/source_counts.csv) verified another 38 primary and 13 additional sources using unchanged trim times and the original pixel check. That brought primary tracking to 1,035 clips. Three remaining clips lacked unique trim records and two spanned files. Substituting recovered primary tracks for 37 evaluation clips from four people in a separate waveform check changed 1–3 Hz trunk r from 0.395 to 0.403 and RMS ratio from 1.197 to 1.157. The original fits, clinical results and multiview comparison stay fixed.

[Registration, fit coverage and point errors](02b_recorder/points.png)

[Effect of recovering additional recorder files](02c_source_check/coverage.png)

