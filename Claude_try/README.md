# Why the virtual IMU waveforms do not match, and how far they can be improved

> **Second round (24 Dec 2026): see [ROUND2.md](ROUND2.md).** It finds a clock offset between video and worn sensors
> in every recording, shows that full-resolution 30 Hz point tracks already in the study's cache carry the 1–6 Hz
> motion the body model lacks, corrects an error of this round in how standing signals were assembled, and explains
> the fall-classification gap. Scores there are computed with the clock offset removed and are not directly
> comparable with the tables below. Two statements below are superseded: "Nothing above 3 Hz agrees with the worn
> sensors at any site" (it does once the offset is removed and tracks are used), and the standing results of the
> recommended recipe (they were lowered by the assembly error).

Investigation of 23–24 Dec 2026. The original pipeline is untouched; everything here reads its outputs.
Scope as in `Report.pdf`: 15 sensor sites, five tasks, the report's features and its 35 evaluation people.

## Result in brief

**The waveform mismatch is mainly a measurement limit, and part of it is a calibration problem that can be fixed.**

1. **Root cause.** In walking, turning and the Timed Up and Go, the accelerometer is wrong because the *translation*
   is wrong: position from the body model, differentiated twice, is mostly noise above 1 Hz at the trunk and arms.
   Orientation and timing are not the problem. Nothing above 3 Hz agrees with the worn sensors at any site.
   Separately, the virtual sensor axes are 20–52° away from the worn axes at the limbs, and amplitudes are wrong in a
   systematic way (trunk accelerometer about twice too large, gyroscope half as large at 3–6 Hz).
2. **Ceiling.** With these inputs no model gets far: a template of average gait driven by error-free gait phase from
   the worn shanks reaches r = 0.47 for the trunk accelerometer in walking, and a person's own template 0.58. The
   filters and networks tried here already reach 0.43–0.54. Swapping in the worn translation gives 0.94.
3. **Recommended pipeline** (`hyb5`, four stages on top of the existing export): rotate each virtual sensor into the
   worn frame, translate the accelerometer with a small network, correct the spectrum, and take each person's amount
   of motion from the physical simulation. On 12 people held back from all development:

   | Measure (12 confirmation people) | Report's routed export | Recommended | Paired difference [95% CI] |
   |---|---:|---:|---:|
   | Accelerometer r, walking | 0.39 | 0.52 | +0.13 [0.09, 0.17] |
   | Accelerometer r, 360° turn | 0.30 | 0.39 | +0.09 [0.02, 0.15] |
   | Accelerometer r, Timed Up and Go | 0.41 | 0.42 | +0.01 [−0.05, 0.09] |
   | Accelerometer r, sit-to-stand | 0.68 | 0.72 | +0.04 [−0.01, 0.09] |
   | Accelerometer r, standing sway | 0.30 | 0.19 | −0.11 [−0.17, −0.05] |
   | Gyroscope r, walking | 0.69 | 0.67 | −0.02 [−0.03, −0.02] |
   | Accelerometer r with no per-clip alignment, walking | 0.34 | 0.50 | +0.17 [0.13, 0.21] |
   | Accelerometer amplitude, virtual / worn, five tasks | 0.83–1.71 | 0.88–1.09 | |
   | Clinical features (1,048), median ICC | 0.21 | 0.30 | +0.08 [0.05, 0.13] |
   | Task recognition, worn-trained classifier on virtual, 15 sites | 0.62 | 0.83 | worn on worn: 0.94 |
   | Task recognition, right wrist only, worn → virtual / virtual → worn | 0.55 / 0.47 | 0.80 / 0.80 | worn on worn: 0.82 |

   r is the correlation with the worn signal at 0.1–6 Hz after the report's per-clip axis alignment unless stated.
4. **Most of the downstream gain is calibration, not reconstruction.** Frame and spectrum correction alone gives the
   same agreement across people as the full pipeline (site-descriptor ICC 0.45 → 0.62 in both) and most of the
   classification transfer. The learned translator adds accelerometer waveform agreement at the trunk and arms and
   better single-sensor classification. No method improves how well people are *ranked*: Pearson r across people
   is 0.70 for the routed export, 0.76 for the unprocessed body model and 0.71–0.72 after either pipeline.
5. **Not solved.** Gyroscope waveforms (unchanged or 0.02–0.05 lower), standing sway waveforms (the report's tracked
   tilt remains best), accelerometer at the feet in walking (0.62 against 0.65), eyes-open against eyes-closed sway,
   and anything above 6 Hz.
6. **Fall classification is not measurably better (experiment 11, added 24 Dec).** The existing fall analysis, run
   unchanged on the recommended signals, gives a mean AUC of 0.74 over the six tests against 0.72 for the routed
   export (+0.02 [−0.02, 0.06]; worn sensors 0.80). The new signals do not rank people more like the worn sensors do,
   which is what a fall model needs. Details in [its own section](#fall-classification-with-the-new-signals-experiment-11).

![Agreement by band](figures/fig1_band_agreement.png)

## How the work was protected against leakage

- **People.** 5 development, 23 explore, 12 confirmation people (`lib/splits.py`, random with a fixed seed, set before
  the first fit). All choices were made on the explore people with participant-held-out folds. The recipe was written
  down and committed (`experiments/08_confirm/FROZEN.md`), then scored once on the confirmation people.
- **Fitting.** Network weights, scales, mount rotations, spectral gains and classifiers are fitted without the test
  person's data. One weak dependence exists in the explore folds only: the spectral gains for a test fold are fitted
  on the other folds' out-of-fold predictions, and the networks behind those predictions had the test fold's people
  in training. The confirmation run has no such dependence.
- **Controls** separate three things a "better" signal can be: smoother (`c_smooth`), rescaled (`c_gain`,
  equalisation) and actually better aligned in time and shape (correlation, per band). Squared error is reported but
  never used alone, because it rewards shrinking the signal.
- **Caveat.** The explore numbers favour the chosen recipe. The evaluation people were also used in the earlier work
  in `GPT/`. Quote the confirmation numbers; they come from 12 people and their intervals are wide.

## Root causes (experiment 01, nothing fitted)

| Question | Finding |
|---|---|
| Clock offset between video and worn sensors? | No. Median absolute lag 16–31 ms; correcting it adds 0.02–0.05 to r. |
| Which frequencies agree? | Walking accelerometer r, mean over sites, is 0.51 at 0.1–1 Hz, 0.41 at 1–3 Hz, 0.11 at 3–6 Hz. The gyroscope is 0.78, 0.52, 0.15. |
| Gravity (orientation) or translation? | Translation in the moving tasks: video orientation with the worn translation gives trunk r 0.94 in walking; worn orientation with the video translation gives 0.34. In sway below 1 Hz it is the reverse at the trunk (0.46 against 0.80). |
| Is the axis mismatch a mounting rotation? | Yes, and it depends on the task. The worn frame is defined from the posture in the first seconds of each recording (seated for sit-to-stand and TUG). Fixed-frame wrist accelerometer r in sit-to-stand is 0.10 against 0.73 after alignment. |
| Do raw 2D keypoints hold more than the body model? | A little, at the head and sternum, vertical axis, 1.5–3 Hz (r 0.68 against 0.40 at the head). |
| Stance-leg kinematics for the pelvis? | No. Noisier than the body model's own track (0.45 against 0.52). |

![Gravity or translation](figures/fig2_gravity_translation.png)

![Ceiling](figures/fig3_ceiling_ladder.png)

## What was tried

Twenty hypotheses with their tests and outcomes are in [HYPOTHESES.md](HYPOTHESES.md); scripts and run names in
[experiments/README.md](experiments/README.md). The ones that failed, and why:

| Attempt | Outcome |
|---|---|
| Error-optimal smoothing, or smoothing plus a gain | Walking accelerometer error fell from 1.45 to 1.02 of worn RMS while r fell from 0.34 to 0.19: the cut-off removed the gait signal with the noise. |
| Large temporal network (width 192, 3,000 steps) | Overfit: training loss 0.13, held-out 0.89; worse than its own input for the gyroscope. About 24 training people cannot constrain it. |
| More capacity, spectrogram loss, task label | No gain beyond the regularised network. The spectrogram loss did not stop amplitude shrinkage. |
| Stance-leg kinematics | Joint-angle noise times leg length is worse than the regressed track. |
| Keypoint-anchored translation (all cameras, least squares) | Gain only at 1–3 Hz at trunk and arms; far worse below 1 Hz (perspective drift) and in sway (keypoint jitter); no gain as a network input. |
| Minimum-error translator output used directly | Best error, but clinical-feature ICC 0.22 against 0.21–0.25 for the unprocessed signals and worse classification transfer: shrunken signals do not look like worn ones. |
| Any virtual signal for eyes open against closed | AUC 0.46–0.62 on explore people (worn 0.71–0.77). On confirmation people the intervals are too wide to say more. |

### How this fits with the earlier attempts in `GPT/`

The earlier attempts each adapted one paper and each concluded "keep the current pipeline". The root-cause results
explain why:

| Earlier attempt | Its result | Explanation from this investigation |
|---|---|---|
| SyncTAP (camera timing) | No change in virtual IMU error | Timing is not the problem (lag worth 0.02–0.05 in r) |
| Ray-Flow HMR, QuaMo (smoothing along rays, quaternion filter) | Lower error, weaker foot signals, lost sway | Error-optimal smoothing lowers error and correlation together; the trunk error is noise in translation, which a filter can only remove along with the signal |
| GeoMVT, DenseWarper sampling (multi-view agreement in standing) | No reliable gain | In slow sway the limiting error is tilt, not agreement between views; here too, adding a second view's keypoints did not help |
| Physics-embedded flow matching, Trace Anything (sway) | Adding translation helps sway frequency, hurts magnitude | Same trade-off here: the translator improves sway frequency and shape features, the tracked tilt stays best for magnitude |
| ReLift ideas A and C (corrector after the tracker) | Small or no gain | The ceiling for any model reading these inputs is low (r about 0.5 for the trunk accelerometer) |

None of the earlier attempts addressed the sensor frame or the systematic amplitude error, which is where most of the
downstream gain turned out to be.

## The recommended pipeline

| Stage | What it does | Fitted on |
|---|---|---|
| 1. Frame | One rotation per site and task takes the virtual sensor into the worn sensor's frame. | Other people's worn signals |
| 2. Translator | A small temporal network (width 96, six dilated blocks, left-right mirroring) reads all 15 virtual sensors, the routed export and each sensor's gravity direction, and predicts the worn accelerometer and gyroscope. | 28 people |
| 3. Spectrum | Average power in six bands (0.1–6 Hz) is set to the worn average per task, site and signal. Gains are capped at 3 and nothing is changed above 6 Hz. | Out-of-fold predictions |
| 4. Amount of motion | Moving tasks: the accelerometer keeps the translator's waveform, and its power per band is set clip by clip to that of the calibrated physical signal. Standing: accelerometer and gyroscope come from the translator with only the total power taken from the calibrated tracked tilt. Gyroscope in moving tasks: the calibrated body-model gyroscope, untouched by the translator. | Nothing |

Stage 4 exists because a minimum-error predictor returns the average response and pulls everyone towards the group.
The physical simulation keeps how much each person moves, so the waveform comes from one and the size from the other.

```bash
source Claude_try/env.sh
$py Claude_try/lib/build_cache.py && $py Claude_try/lib/dataset.py          # once
bash Claude_try/experiments/08_confirm/run_confirm.sh                       # train on 28 people, predict and score 12
$py Claude_try/experiments/10_export/export_h5.py --method hyb5             # HDF5 files in the study's layout
```

## Confirmation results

Full tables: [tables/08_final/summary_confirm.md](tables/08_final/summary_confirm.md). The explore counterpart is
`summary_explore.md` in the same folder.

![Waveform](figures/fig4_waveform_confirm.png)

**Waveform, by band** (mean over five tasks; r, with amplitude ratio in brackets)

| Signal and band | Body model | Routed export | Calibration only | Translator, min. error | Recommended |
|---|---:|---:|---:|---:|---:|
| Accelerometer, 0.1–1 Hz | 0.55 (1.25) | 0.59 (1.25) | 0.57 (1.03) | 0.56 (0.78) | 0.55 (1.10) |
| Accelerometer, 1–3 Hz | 0.31 (1.41) | 0.33 (1.26) | 0.34 (0.88) | 0.43 (0.63) | 0.41 (1.00) |
| Accelerometer, 3–6 Hz | 0.06 (1.84) | 0.06 (1.61) | 0.05 (0.84) | 0.13 (0.31) | 0.13 (0.92) |
| Gyroscope, 0.1–1 Hz | 0.68 (1.14) | 0.71 (1.05) | 0.69 (1.04) | 0.69 (0.85) | 0.69 (1.04) |
| Gyroscope, 1–3 Hz | 0.37 (1.02) | 0.38 (0.86) | 0.36 (0.99) | 0.40 (0.61) | 0.36 (1.00) |
| Gyroscope, 3–6 Hz | 0.08 (0.68) | 0.08 (0.43) | 0.08 (0.73) | 0.08 (0.30) | 0.08 (0.84) |

The accelerometer gain sits at 1–3 Hz. Amplitude is right in every band after the correction, but the 3–6 Hz band
is still uncorrelated: its size is now realistic, its shape is not.

Where the accelerometer gain is: trunk and head (walking 0.32 → 0.53, turn 0.31 → 0.44) and arms (walking
0.34 → 0.47). Thighs and shanks gain in walking only (0.38 → 0.48). Feet lose 0.03–0.06 in walking, turning and TUG.

![Spectra](figures/fig8_spectra_walking.png)

One walking clip, chosen as the clip at the median of the recommended method's lumbar agreement (not hand-picked).
The lumbar accelerometer improves, the shank gyroscope is unchanged, and on this clip the wrist is worse:

![Example clip](figures/fig9_example_walking_clip.png)

![Agreement across people](figures/fig7_agreement_across_people_confirm.png)

**Agreement across people**

| Method | Site descriptors: ICC | Site descriptors: Pearson | Clinical features: median ICC [95% CI] | Clinical: minus routed [95% CI] |
|---|---:|---:|---:|---:|
| Body model | 0.50 | 0.76 | 0.25 [0.11, 0.29] | +0.04 [−0.04, 0.07] |
| Routed export | 0.45 | 0.70 | 0.21 [0.10, 0.25] | — |
| Calibration only | 0.62 | 0.72 | 0.26 [0.14, 0.31] | +0.04 [0.01, 0.08] |
| Translator, minimum error | 0.31 | 0.68 | 0.22 [0.11, 0.26] | +0.00 [−0.05, 0.05] |
| Recommended | 0.62 | 0.71 | 0.30 [0.20, 0.34] | +0.08 [0.05, 0.13] |

Site descriptors are eleven plain measures (amplitude per axis and band, jerk, frequency, regularity) at every site,
signal and task. Clinical features are the report's own set and extractor. By task, the clinical gain is in sway
(+0.16 eyes open, +0.11 eyes closed), turning (+0.07) and TUG (+0.05); walking (−0.03 [−0.05, 0.05]) and sit-to-stand
(0.00) do not change. Sway *magnitude* features are still best with the report's tracked tilt (median ICC 0.58 / 0.52
eyes open / closed against 0.45 / 0.43); sway frequency and shape features improve (0.04 / 0.07 → 0.13 / 0.20).

![Classification](figures/fig6_classification_confirm.png)

**Task recognition** (five tasks from 2.5 s windows; balanced accuracy; classifiers trained on explore people)

| Sensors, train → test | Worn → worn | Body model | Routed export | Calibration only | Recommended |
|---|---:|---:|---:|---:|---:|
| All 15 sites, worn → virtual | 0.94 | 0.63 | 0.62 | 0.85 | 0.83 [0.79, 0.86] |
| All 15 sites, virtual → worn | 0.94 | 0.83 | 0.57 | 0.70 | 0.80 [0.70, 0.88] |
| Lumbar, worn → virtual | 0.81 | 0.61 | 0.61 | 0.71 | 0.83 [0.78, 0.89] |
| Lumbar, virtual → worn | 0.81 | 0.71 | 0.64 | 0.75 | 0.78 [0.72, 0.84] |
| Right wrist, worn → virtual | 0.82 | 0.55 | 0.55 | 0.72 | 0.80 [0.75, 0.84] |
| Right wrist, virtual → worn | 0.82 | 0.49 | 0.47 | 0.75 | 0.80 [0.75, 0.87] |

A classifier built on worn sensors now works on video-derived signals almost as well as on worn ones at a single
lumbar or wrist site. With all 15 sites, training on virtual and testing on worn was already 0.83 with the
unprocessed body model and is not improved (0.80).

## Fall classification with the new signals (experiment 11)

Added 24 Dec 2026. The plan, with a prediction of the result, was written and committed before any fall label was
read: [experiments/11_fall_classification/PLAN.md](experiments/11_fall_classification/PLAN.md).

**Question.** `clinical_application/results/Claude_suggestion_FPF/virtual_IMU/figures/prior2_auc_by_test.png` was made
from the routed export. Does it change with the recommended signals?

**Answer: no improvement shown.** The mean AUC rises from 0.72 to 0.74. The interval of the difference includes zero,
and with shuffled labels about three shuffles in four give a larger difference.

**How it was run.** The fall-classification code was not edited. A wrapper redirects only the folder it reads and the
folders it writes (`run_fall.py`). Run on the routed export, the wrapper reproduces the existing result files byte for
byte. The analysis needs all 40 people, so the frozen recipe was refitted in 8 participant folds: every person's
signals come from a fit on the other 35 people. Fall labels are never read when signals are generated. The refit
script reproduces the stored confirmation signals to 0.00001.

![Fall classification](figures/fig10_fall_classification.png)

**Two or more falls in the previous year** (6 cases among 37–40 people; encoder + features; sensors only; held-out AUC)

| Test | Worn sensors | Routed export | Calibration only | Translator alone | Recommended |
|---|---:|---:|---:|---:|---:|
| Six-minute walk | 0.75 | 0.65 | 0.63 | 0.77 | 0.71 |
| 360° turn | 0.71 | 0.58 | 0.63 | 0.59 | 0.60 |
| Five sit-to-stands | 0.77 | 0.82 | 0.81 | 0.86 | 0.83 |
| Timed Up and Go | 0.75 | 0.68 | 0.70 | 0.70 | 0.73 |
| Sway, eyes open | 0.89 | 0.79 | 0.76 | 0.78 | 0.76 |
| Sway, eyes closed | 0.93 | 0.81 | 0.82 | 0.80 | 0.83 |
| **Mean** | **0.80** | **0.72** | **0.73** | **0.75** | **0.74** |
| Difference to routed [95% CI] | +0.08 [0.01, 0.15] | | +0.00 [−0.04, 0.05] | +0.03 [−0.01, 0.07] | +0.02 [−0.02, 0.06] |
| Same difference with shuffled labels, central 95% | ±0.18 | | ±0.11 | −0.13 to +0.14 | ±0.12 |

The interval resamples people with the held-out pair outcomes fixed, as the existing intervals do, so it is too narrow.
The shuffled-label range shows how far two signal sources differ when labels carry no information, so it is too wide
for sources that share real information. The truth lies between them. By the rule set in the plan (both must exclude
zero), nothing here is an improvement, and not even the worn sensors are separated from the routed export.

- **The same figure for the new signals** is in `private/fall/a40_hyb5/results/figures/prior2_auc_by_test.png`, with a
  copy in [figures/fall_recommended/](figures/fall_recommended/). Filled diamonds (unadjusted p < 0.06): sit-to-stand
  and eyes-closed sway. In the existing figure eyes-open sway is filled as well (p = 0.056; now 0.096).
- **Refitting changes little.** The signals exactly as exported for the 35 evaluation people, plus the 5 development
  people from a fit on those 35, give 0.74 as well (+0.02 [−0.03, 0.06]).
- **No result passes the correction for 36 comparisons** with the new signals, for either outcome.
- **The two-year result does not hold up.** In the existing run, the encoder alone in eyes-closed sway reached AUC
  0.86 for two or more falls across two years (adjusted p = 0.034), the only result to pass the correction. With the
  recommended signals it is 0.81 (adjusted p = 0.19), with calibration only 0.89 (0.022), with the body model 0.71.
  It moves between 0.71 and 0.89 with the signal source. Mean two-year AUC: 0.55 routed, 0.57 recommended.
- **Features alone and the encoder alone** do not change either (0.69 → 0.68 and 0.71 → 0.71, mean AUC).

**Why nothing changes.** A fall model can only use differences between people. For the movement measures that exist
for both worn and virtual sensors, the table gives the median Spearman correlation across people between the worn and
the virtual value (no label used; [tables/11_fall/feature_ranking_agreement.csv](tables/11_fall/feature_ranking_agreement.csv)).

| Measures | Routed export | Body model | Calibration only | Translator alone | Recommended |
|---|---:|---:|---:|---:|---:|
| All 531 comparable measures | 0.43 | 0.30 | 0.38 | 0.34 | 0.35 |
| The 105 the worn-sensor fall model picks most often | 0.62 | 0.52 | 0.62 | 0.52 | 0.62 |
| of these, sway with eyes open (21) | 0.60 | 0.35 | 0.45 | 0.36 | 0.46 |
| of these, sway with eyes closed (22) | 0.80 | 0.59 | 0.80 | 0.58 | 0.75 |
| of these, six-minute walk (11) | 0.35 | 0.35 | 0.35 | 0.18 | 0.35 |

The recommended signals rank people no more like the worn sensors than the routed export does, and less so in
eyes-open sway. This is the fall-analysis counterpart of the confirmation result above: calibration and translation
raised agreement in absolute units and the transfer of classifiers between worn and virtual data, but not the ranking
of people. In the fall analysis the model is trained and tested on the same kind of signal, so absolute agreement
gives it nothing.

**Limits.** Six cases. One case moving a few ranks changes an AUC by 0.01–0.03, so this analysis could not have shown
a gain smaller than about 0.12. The walking and Timed Up and Go AUCs are higher with every signal set that contains
the translator (0.65 → 0.68–0.77 and 0.68 → 0.70–0.76). That pattern is worth testing on more people; here it is not
distinguishable from chance. The gravity direction of the rotated standing signals is slightly further from the worn
one than the routed export's (4.7 against 3.9 m/s² mean distance over 15 sites), a side effect of fitting the
rotation on the moving part of the signal.

## What counted against the recipe

`FROZEN.md` listed what would count against it before the run:

- Accelerometer r not above the routed export in walking, turning and TUG: **holds for TUG** (+0.01 [−0.05, 0.09]).
- Results that changed sign between explore and confirmation people: clinical-feature ICC in walking (+0.05 on
  explore, −0.03 [−0.05, 0.05] on confirmation), sway magnitude with eyes closed (+0.04, −0.09), and all-site
  virtual → worn recognition against the body model (+0.02, −0.03, intervals overlapping). Treat these three as no
  demonstrated change.
- Standing sway waveform is worse than the routed export on both groups (−0.11 on confirmation people).

## What this means for the report's three questions

1. **How closely do measures from virtual IMUs agree with measured IMUs across tasks?** Agreement in absolute units
   was held down by frame and amplitude errors that are systematic and correctable: median ICC of the report's
   features rises from 0.21 to 0.30 on untouched people, and of plain signal descriptors from 0.45 to 0.62. Agreement
   in *ranking* people (Pearson about 0.5 for clinical features, 0.7 for descriptors) does not move with any method.
   That part is set by what the video measures.
2. **How do point tracks affect agreement during sway and larger movements?** Removing the track-based signals from
   the translator changes nothing in the moving tasks and halves agreement in sway (accelerometer r 0.28 → 0.13 on
   explore people). Raw keypoints from all cameras add only a narrow 1–3 Hz gain. Tracks matter where the body barely
   moves and nowhere else, as the report found.
3. **Can the amount of movement decide when to rely on tracks?** A standing/moving switch is enough here: the
   recommended pipeline uses the tracked tilt's size in standing and the body model's in moving tasks. Nothing finer
   was needed, which matches the report's finding that the router reduces to a movement threshold.

## Recommendations

1. **Adopt stages 1 and 3 (frame and spectrum) for every export.** They cost nothing at inference, need no network,
   and carry most of the gain in feature agreement and in moving classifiers between worn and virtual data.
2. **Use the full pipeline when the accelerometer waveform or a single trunk or wrist sensor matters.** Keep the
   report's tracked tilt for sway magnitude measures, and the unprocessed foot accelerometer for foot-based gait
   events.
3. **Report three numbers, not one:** correlation (shape), amplitude ratio (size) and Pearson r across people
   (ranking). Error alone is misleading here: the lowest-error signal was the worst for features.
4. **Do not spend more on models that read the same inputs.** The ceiling analysis says the remaining gap
   (r 0.5 → 0.9) needs translation measured to millimetres at 1–6 Hz. Candidates, in order of expected value:
   calibrated multi-camera triangulation of the trunk and head, a higher frame rate for the walkway camera, and dense
   tracking at the native 30 frames/s for the trunk in the image plane. Each should first be tested against the
   "worn translation" ceiling in experiment 01c on a few people.
5. **A short worn calibration per person would remove the mounting uncertainty.** How each strap sat differs by
   14–23° between people, which video cannot know. In walking, a rotation fitted on the same person's other clips
   recovers what the per-clip alignment gives (leg accelerometer r 0.34 against 0.35, experiment 02).
6. **More people before more model.** The network stopped improving after 250 steps with 24 training people.
7. **Do not switch the fall analysis to the recommended signals expecting better classification.** Experiment 11 shows
   no gain. For the two standing tests keep the routed export: its sway measures rank people most like the worn
   sensors. To raise fall classification from video, the lever is the ranking of people (point 4 above), not
   calibration.

## Limits of this investigation

- 12 confirmation people; task-level intervals are wide and three small effects changed sign.
- Classification uses plain window descriptors and logistic regression. It measures how alike the signals are, not
  the best achievable accuracy. Fall history was classified afterwards with the project's own analysis (experiment
  11); with 6 cases it can only detect large differences.
- Features that need orientation use the study's nominal orientation; accelerometer and gyroscope are in the mounted
  frame. The mount rotation is stored with each exported file so a consistent set can be formed.
- Development people have no file in `private/export/hyb5/` (they were in every training set of the confirmed fit).
  The 8-fold refit of experiment 11 has signals for all 40 people (`private/fall/a40_hyb5/virtual_imu/`).
- The worn orientation used to split gravity from translation is the vendor's fused estimate, not a ground truth.
- Keypoint-anchored translation used a scaled-orthographic camera fitted per clip. A calibrated rig could do better;
  that was not available.

## Layout

| Path | Contents |
|---|---|
| `README.md`, `HYPOTHESES.md` | This summary; every hypothesis with its test and outcome |
| `experiments/` | Scripts by experiment, the frozen protocol, figure code |
| `lib/` | Cache, splits, metrics, translator, stages, feature and classification code |
| `tables/` | Aggregate results (no participant-level values) |
| `figures/` | Figures 1–10; `fall_recommended/` holds the fall-analysis figures for the recommended signals |
| `private/` | Cache, predictions, logs, exported signals, fall-analysis runs (not tracked) |
