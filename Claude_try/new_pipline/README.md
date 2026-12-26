# What the video IMUs can measure

**Study results · 25 December 2026 · Exploratory analysis**

**Follow-up of 26 December:** [corrected rules and a revised model](12_followup/README.md). It supersedes the
decisions on the body model (T1b), the tracker bench (T2), standing (T4) and gait variability (T8) below.

[Open the offline report](figures/report.html) · [54-feature scorecard](11_evaluation/scorecard.csv) · [Reproduction guide](RUNBOOK.md) · [Original design](PIPELINE.md) · [Review decisions](REVIEW_NOTES.md)

**Keep the previous methods as benchmarks.** The proposed weighting improved trunk acceleration at 1–3 Hz relative to GVHMR. It did not consistently beat simple track replacement, and it fell behind both previous pipelines on standing. Nine movement features agreed strongly with the worn sensors on matched clips. **All nine had identical rank and absolute agreement with GVHMR alone.** The translation correction preserved these strengths without adding to them.

This run produced 15-site virtual signals for 1,040 clips. It tested Stage A as a diagnostic and applied the stopping rules. T2, T3 and T4 failed, so the connected-body Stage B was withheld. The available rig failed the room-position check. Additional cameras were tested for local motion and coverage. There is no validated camera hand-off or reconstructed continuous walk.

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

**No tested tracker passed a moving stimulus under the joint criteria.** All eight methods had sufficient point coverage throughout. Six passed the static trial only. Both the benchmark and the added safeguards against unmodeled step errors and spurious tones gave the same decision. At 0.01 pixels per tone, even the largest fitted gain among the tested methods and frequencies was 0.732, below 0.90. At one pixel per tone, high position correlation could coexist with step noise above 0.03 pixels per frame.

| One-pixel trial | Position r | Fitted noise in px/frame | Linear drift over 30 s in px | Gain range |
|---|---:|---:|---:|---:|
| LK | 0.9996 | 0.060 | 0.017 | 0.995–1.002 |
| AllTracker | 0.9403 | 0.182 | 1.433 | 0.868–0.938 |
| CoTracker3 | 0.9903 | 0.068 | 0.720 | 0.983–1.008 |
| [CoWTracker2](https://github.com/facebookresearch/cowtracker2) | 0.9996 | 0.053 | 0.009 | 0.973–0.998 |
| CoWTracker2 with template LK | 0.9996 | 0.059 | 0.005 | 0.999–1.002 |
| Segment LK | 0.9993 | 0.051 | 0.108 | 0.971–1.002 |

Adding first-template LK to the other two learned trackers also produced about 0.059 pixels per frame of fitted noise. The fixed GVHMR plus segment LK run therefore remains exploratory. No task-specific tracker selection was used.

The benchmark imposed horizontal translation on one study texture for 30 seconds, with five simultaneous frequencies from 0.1 to 6 Hz at each of three amplitudes, plus static, fast and mixed-motion trials. It used a 320 × 320 crop at native pixel spacing, 30 Hz HEVC and approximate recorder bits per pixel. The segment LK test uses a square seed mask and the last estimated shift in place of the real pose initialization. It exercises the motion calculation without validating mesh registration.

A supplementary check projected the smallest imposed displacement onto the derivative of the known original texture. At 6 Hz the fitted amplitude was 0.0100 pixels before rounding, 0.00794 after rounding and 0.00085 after encoding and decoding, with −1.4° phase relative to the input. At 0.1 Hz the decoded amplitude was 0.00561 with −16.8° phase. Allowing linear brightness and contrast changes barely affected the in-phase component. This shows that the test video itself attenuated the signal seen by this estimator. It does not establish what all algorithms could recover on other textures or recordings.

[Small-motion input check](02_tracker/codec.png)

[Tracker protocol](02_tracker/PROTOCOL.md) · [Results by stimulus and frequency](02_tracker/bench.csv) · [Encoding diagnostics](02_tracker/codec.csv)

[Known-motion tracking error and gain](02_tracker/bench.png)

### Recorder measurements and track quality

The primary inventory yielded 997 original-recorder views for 1,040 clips. The other 43 used calibrated GVHMR without an image update. Of 2,794 additional view candidates, 147 lacked a registered mesh and 23 lacked proven source files. Of the 2,624 tracked additional views, 32 had no fitted body site. Unsupported measurements contribute no direct image weight.

- Rerunning Lucas–Kanade (LK) on full-resolution recorder frames retained **56,760,207 primary and 74,050,526 additional point observations** after filtering. They are repeated frame observations. Median fit fractions were 84.6% and 38.1% of site frames. Median within-view point residuals were 0.213 and 0.347 pixels. Median forward–backward errors were 0.017 and 0.028 pixels.
- The rendered mesh selects seed points. Forward LK is pose-initialized and reverse LK is unseeded. The robust similarity fit estimates translation, in-plane rotation, scale and residuals. Saved point diagnostics include acceptance, photometric error, reverse consistency and fit residual when estimable. These are quality indicators without a calibrated probability interpretation. A consistently moving patch of clothing can still move differently from a sensor.
- A later [source check](02c_source_check/source_counts.csv) verified another 38 primary and 13 additional sources using unchanged trim times and the original pixel check. That brought primary tracking to 1,035 clips. Three remaining clips lacked unique trim records and two spanned files. Substituting recovered primary tracks for 37 evaluation clips from four people in a separate waveform check changed 1–3 Hz trunk r from 0.395 to 0.403 and RMS ratio from 1.197 to 1.157. The original fits, clinical results and multiview comparison stay fixed.

[Registration, fit coverage and point errors](02b_recorder/points.png)

[Effect of recovering additional recorder files](02c_source_check/coverage.png)

### T3 · Can uncertainty choose the better source across tasks?

**No, under the specified test.** Each fold fits the mounting rotations and error functions on four tasks from the five development people. The fifth task is scored on other people. Of 80 task × region × band comparisons, **45 passed with cached LK and 45 with the recorder rerun**. The rule required all comparisons to be within 0.02 of the stronger of GVHMR and uniform tracks, with a positive lower bound over GVHMR in each fast trunk and arm band. Recorder Stage A passed all 16 standing comparisons, seven in walking, eight in TUG, nine in 360° turning and five in chair rise. On chair-rise arms at 3–6 Hz it fell 0.218 below the better control.

On the same well-supported recorder windows, the supplementary analysis removed fit residual and ambiguity together, then refit with speed and point count retained. Their inclusion improved within-region discrimination of when tracks beat the body. ROC AUC increased from 0.565 to 0.588 at 1–3 Hz and from 0.563 to 0.615 at 3–6 Hz. The gains were +0.023 [0.017, 0.029] and +0.052 [0.042, 0.063]. Slow-band improvement was uncertain. Absolute log error-ratio discrepancies **increased** in all bands. The diagnostics helped rank measurements, but the fitted error sizes gave poor weights. Comparing the cached run directly with the recorder run does not isolate this effect because the inputs, support and taper also differ.

[Image scale and site support](03_measurements/recorder/support.png)

[Body error and attenuation by region](03b_uncertainty/recorder/uncertainty.png)

[Quality diagnostics with and without point residuals and ambiguity](03b_uncertainty/recorder/quality_check.png)

[Held-task correlation changes relative to GVHMR](03b_uncertainty/recorder/held_task.png)

[Original T3](03b_uncertainty/gate.csv) · [Recorder T3](03b_uncertainty/recorder/gate.csv) · [Point diagnostic comparison](03b_uncertainty/recorder/quality_check.csv)

### Stage A and simulation · What was implemented

1. Use locally fitted camera axes and scale, subtract background flow and convert image steps to metric increments, including the scale-change term. Accumulate the discrepancy from projected body motion. The synthetic perspective test recovered a 1 mm, 4 Hz displacement with cumulative numerical error below 10⁻¹⁰ m. This checks the formula in an ideal case. Reseeded points measure relative steps and do not provide drift-free absolute segment positions.
2. Fit error scales by region, direction and approximate band. Use nonnegative effects of track diagnostics in log squared error, then combine the sources by inverse estimated error. The sources share a pose estimate, so the independence assumption is approximate. Support tapers through gaps. Weight changes themselves contribute 0.003–0.031 m/s² RMS by task, compared with 0.034–0.166 m/s² for the full in-plane update.
3. The printed correction penalty alone would preserve unsupported motion along the view normal. To implement the stated attenuation, add an explicit zero-motion penalty above 1 Hz and fit the suppression fraction on development data. Apply the same attenuation in both controls. This is a per-site, per-band approximation. The [equation and controls](04_stage_a/PROTOCOL.md) and [measurement assumptions](03_measurements/BRANCH.md) are recorded separately.
4. Keep nominal sensor placement. Pool the round-two rotation fit across movements to use one constant rotation per site, avoiding a task-selected mount. Use WIMUSim for the acceleration increment from each corrected trajectory with fixed orientation. Verify against the independent rotated second derivative clip by clip. Save mounted acceleration including gravity, angular velocity, quaternion, position corrections, per-band weights and dominant axis sources. Dominant-axis flags describe the local displacement update before final filtering and differentiation. They cannot uniquely assign each final acceleration sample or gravity to a source.

The refinement takes no movement label. The existing study catalog, accepted clock screen and feature extractor are task-aware. The clock screen uses the walking exception in the design. This run therefore establishes the behavior of a task-independent refinement inside the existing study workflow. It does not demonstrate end-to-end operation on unlabelled video.

[Example of sensor support, position correction and real versus virtual acceleration](04_stage_a/example.png)

[Track dominance by band and body region](04_stage_a/flags.png)

[Change from calibrated acceleration by task](05_simulation/recorder/simulation.png)

### T4 and T5 · Clinical targets and orientation

- **Standing failed.** Mean ρ over 20 entries was 0.367 versus 0.310 for GVHMR. The change was +0.056 [−0.034, +0.167]. The report reached 0.605, leaving a −0.238 difference [−0.368, −0.108], outside the 0.05 allowance.
- **Chair-rise peak vertical velocity failed.** ICC was 0.302 versus 0.306 for GVHMR in 22 people. The change was −0.004 [−0.025, +0.015]. The magnitude ratio was 0.771. The planned ICC target was above 0.43.
- **Preservation.** No observed entry with baseline ρ ≥ 0.75 lost more than 0.05. The full panel cannot certify preservation on gait speed or stride length because too few clips matched round two. The [supplementary T4 comparison](11_evaluation/t4/same.csv) restricts the panel to the methods requested for T4 plus calibration and recovers all 48 estimable entries. Preservation held, standing was unchanged and chair velocity ICC remained low at 0.360 in 31 people. Gait speed and stride length ranked reasonably (0.802 and 0.820, minimum n = 28), with ICC 0.699 and 0.628 and magnitude ratios 1.103 and 1.133.
- **Orientation passed.** All 1,040 simulated gyroscopes and quaternions were identical to calibration alone. All eight evaluable turning entries had zero rank change. This verifies invariance, including the weak 3–6 Hz trunk gyroscope correlation of 0.051. The first extraction attempt mixed mounted axes and anatomical axes. After [diagnosing the mismatch](10_extractor/FRAMES.md), the known constant mount was inverted for the nominal-axis extractor and world-frame equivalence checked. Thus calibration alone and GVHMR produce identical features by construction. Mounted waveforms remain separate.

[Feature agreement versus the body model and report](11_evaluation/comparison.png)

[Target comparisons](11_evaluation/contrasts.csv) · [Gyroscope check](11_evaluation/gyro_guard.csv) · [Turning check](11_evaluation/turning.csv)

### T6 and T7 · What the other cameras add

The requested looser clock screen used peak separation of 0.12, or 0.04 for walking, instead of 0.15 and 0.05. It retained 416 camera groups versus 394. On the subset with two offset estimates the original screen had 59/59 within 10 ms. The relaxation added four checked cases, three within 10 ms and one differing by 498 ms. This compares wide and narrow offsets on refined rows using the same videos. It cannot validate each blind estimate against a separate clock. Previously aligned study views are retained under both screens.

There was no measured lens or room calibration. Rerunning GVHMR on both views of five eligible development pairs from two people gave median joint discrepancies of **0.446–1.599 m** in the assumed rig, well above 0.05 m. Even hip-centred discrepancies were 0.062–0.431 m. These combine geometry, sampling, timing and body-estimation error. Per T6, the full per-camera room reconstruction and position fusion were dropped. T7 uses local motion anchored to one primary body.

[Clock consistency](06_clocks/clock.png)

[Between-view joint discrepancies](06_clocks/geometry.png)

**T7 failed.** Both clock settings gave 922 multiview solutions among 995 evaluation clips with candidate views. Another 37 lacked primary support and 36 lacked a usable additional fit. Single-view reduction was verified against the saved position changes, axis flags and accelerations. Each comparison below uses identical windows within its own clock setting.

| Relaxed screen | People | Single → multiple | Ratio, single → multiple | Paired gain, 95% interval |
|---|---:|---:|---:|---:|
| Walking-direction trunk acceleration, 1–3 Hz | 23 | 0.474 → 0.482 | 0.944 → 0.948 | +0.008 [0.004, 0.012] |
| Walking-direction trunk acceleration, 3–6 Hz | 23 | 0.080 → 0.086 | 2.067 → 2.089 | +0.006 [0.001, 0.013] |
| Anterior-posterior sway RMS, mean ρ over both eye conditions | 15 | 0.170 → 0.207 | 1.008 → 1.064 | +0.038 [−0.014, 0.140] |
| Far wrist in 360° turns | 1 | Insufficient data | — | — |

Walking used 310 clips and 1,825 site-seconds. Heading alignment for scoring excluded the evaluated pass. The 1–3 Hz result remained below 0.50 and below the attenuation-only result of 0.492. Under the original screen it rose from 0.469 to 0.478 on 288 clips and 1,721 site-seconds. The paired standing subset had 30 clips with median lumbar coverage 99.5%. Both screens gave the same standing comparison. In turning, 32 people had some paired wrist visibility, three had 2.5 contiguous seconds and only one met the additional far-side duration rule. None met both duration rules under the original screen. No inference about far-side improvement is possible.

[Multiview change in agreement](07_multiview/gain.png)

[Motion-only method](07_multiview/PROTOCOL.md) · [Comparisons](07_multiview/results.csv) · [Walking coverage](07_multiview/walking_support.csv) · [Wrist coverage](07_multiview/wrist_support.csv) · [Standing coverage](07_multiview/standing_support.csv)

### T8 · Longer observation and stride variability

**The pooled worn-sensor estimate reached the 0.50 point target.** This test detected strides on the full worn recording, then retained complete cycles within visible straight segments with no gaps crossed. It used all 40 people and averaged left and right ranks for the CFS comparison. Full-recording SDs matched the archived full values for all 35 with stored results.

| Worn stride-time SD | People | Median cycles per side | CFS ρ [95% interval] | Ratio to full SD |
|---|---:|---:|---:|---:|
| Full worn recording | 40 | 152.5 | 0.635 [0.364, 0.811] | 1.000 |
| Pool complete visible cycles | 40 | 72 | 0.590 [0.327, 0.776] | 1.006 |
| Median of individual visible-window SDs | 32 | 70 | 0.305 [−0.039, 0.604] | 0.616 |

The lower bound for pooled cycles was below 0.50. Shrinking the intervals, including clock-overlay estimates, or bridging short gaps changed the point estimate to 0.588, 0.589 and 0.583, respectively. Pooling includes across-pass differences and depends here on full-recording event detection. This is evidence for investigating pooled cycles, with no demonstration yet that a video system detects those cycles accurately.

[Visible cycle counts and CFS association](08_stitching/stitching.png)

### T9 · Connected body

The [prerequisite check](09_connected/prerequisites.csv) records why the connected-body model was withheld. T3 and T4 fail even if the tracker criterion is set aside. The four T4 items shown below are completeness, preservation across the entire panel, standing and chair velocity. The supplementary panel passed the first two only. The analysis of Stage A describes a fixed diagnostic. There is no Stage B performance estimate.

[Required checks by test](09_connected/prerequisites.png)

### T10 · Missing features and phase detection

Before restricting to the all-method sample, 43 of 54 entries had some matched output for at least 30 of 40 people. This screen measures availability, independently of agreement.

- Only one of 38 chair-rise participants had eligible power metadata. No paired power or relative power was returned. Height and chair-height inputs were missing or ineligible for 37.
- Five worn participants and zero Stage A participants had enough same-side cycles and valid timing in a usable walking window for regularity.
- No TUG clip yielded the full required sequence even for the worn extractor. Only three people had a detected complete lowering on worn clips, one virtually. Turn-and-sit was paired for one person.
- Compared with worn algorithm phases, the TUG 180° turn overlapped by at least 50% for 32 people. The corresponding count was 22 for rise and 22 for return walking. Median participant overlap scores including unmatched phases were 0.912, 0.770 and 0.516, respectively. This is agreement between two extractor outputs. Manual annotations were not used to establish true boundaries.

[Phase detection and boundary errors](10_extractor/phases.png)

[Availability for every method](10_extractor/availability.csv) · [Extractor checks](10_extractor/eligibility.csv) · [Phase table](10_extractor/phases.csv)

## Interpretation and priorities

1. Retain the simpler baseline for timing and turning while testing it in new people. Report availability with agreement, especially for repeated chair rises and turns.
2. Investigate how to estimate the **size** of tracking and depth errors, including shared body errors, before adding body constraints. The ranking gains alone did not justify the proposed weights. Strong attenuation can reduce error while losing real motion.
3. For gait variability, test pooled, independently detected complete cycles against worn cycles using identical eligibility rules. Acquire measured camera geometry for any future position hand-off. Restore chair metadata and verify TUG boundaries against annotations before claiming power or total time.
4. Keep the development decisions fixed for a new cohort. This exploratory run cannot establish accuracy outside the current study.

The [runbook](RUNBOOK.md) maps files to commands. Each numbered folder contains code, aggregate results and local plots. Review notes record Claude's pre-execution feedback on the relevant code, including issues addressed in later revisions. Tracker and body benchmarks ran concurrently with independent, fixed diagnostic checks. No tracker or body result was used to retune the diagnostic. The server processed the study files on CPU and both TITAN RTX cards. Mac CPU and Metal GPU checks used synthetic equations. Fitted models, original data and participant-level signals remain local.
