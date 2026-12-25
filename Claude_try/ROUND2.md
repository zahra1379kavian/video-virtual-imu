# Second round: six weaknesses, their measured causes, and what could be fixed

Investigation of 24 Dec 2026. It continues [README.md](README.md) (first round) and answers the six questions on the
first-round figures plus the question on fall-history classification. The original pipeline is untouched; everything
reads its outputs and caches. Scope as in `Report.pdf`: 15 sensor sites, five tasks.

## Result in brief

**Three things were found that the first round missed, and they change the picture.**

1. **Video and worn sensors are not on the same clock.** Each recording is shifted by its own amount (median size
   30 ms, one in ten above 87 ms) while clips of one recording agree to 2.6 ms. Below 1 Hz that is invisible.
   At 5 Hz, 40 ms is a quarter of a cycle. It hid agreement that exists, and it blurred every model trained on these
   pairs.
2. **The study already holds a better measurement of fast motion than it uses.** Point tracks made on every frame at
   full resolution are in the cache for all 15 sites and every view, but the report's tracks were made at 10 Hz on a
   320-pixel crop. With the clock offset removed, the 30 Hz tracks follow the worn trunk at 3–6 Hz with r = 0.68 in
   walking, where the body model reaches 0.20–0.33.
3. **The first round damaged standing signals when assembling them.** It added the body model's drift below 0.1 Hz,
   which in standing is as large as the whole sway signal.

**What the second-round recipe does with this** (12 people held back from all fitting; their second use):

| Accelerometer agreement with worn (r) | Report's export | Round one | Round two | Round two − round one [95% CI] |
|---|---:|---:|---:|---:|
| Walking | 0.41 | 0.56 | 0.62 | +0.06 [0.04, 0.08] |
| 360° turn | 0.33 | 0.44 | 0.51 | +0.07 [0.04, 0.09] |
| Timed Up and Go | 0.43 | 0.47 | 0.51 | +0.04 [0.00, 0.07] |
| Sit-to-stand | 0.69 | 0.73 | 0.77 | +0.04 [0.01, 0.06] |
| Standing sway | 0.31 | 0.20 | 0.31 | +0.11 [0.05, 0.17] |
| Walking, 3–6 Hz only | 0.12 | 0.37 | 0.53 | +0.15 [0.12, 0.18] |
| TUG / turn / sit-to-stand, 3–6 Hz only | 0.07 / 0.08 / 0.07 | 0.17 / 0.07 / 0.11 | 0.28 / 0.23 / 0.29 | +0.11 / +0.16 / +0.18 |

All three columns are scored with the clock offset removed, so the first-round columns differ slightly from the
first-round README.

**What it does not do.** The gyroscope is unchanged (3–6 Hz: 0.08–0.16). Agreement of the report's clinical features
is the same as in round one (median ICC 0.29 against 0.30; export 0.22). Fall-history classification is unchanged
(mean AUC 0.74 against 0.74 for round one, 0.72 for the export, 0.80 for worn sensors). The reasons are measured
below: they are limits of what these videos record, not of the processing after it.

![Causes above 3 Hz](figures/fig11_fast_band_causes.png)

## How this round was protected against leakage

- **People.** Same split as round one (`lib/splits.py`): all choices on the 23 explore people with
  participant-held-out folds (5 development people in every training set); recipe frozen in
  [`experiments/18_recipe_v2/FROZEN_V2.md`](experiments/18_recipe_v2/FROZEN_V2.md); then one run on the 12
  confirmation people.
- **The confirmation people are in their second use.** No setting was chosen on them, but the problems worked on were
  picked partly from their first-round results, and four descriptive experiments (12c, 13a, 14a, 15c) looked at all 35
  evaluation people without fitting. Their numbers are a second look, not an untouched test.
- **The clock offset uses the worn sensors of the scored recording.** It is one number per recording, estimated from
  tracks against worn sensors (and cross-checked with gyroscopes), the same for every method scored, and unused when a
  virtual IMU is produced. Without it the round-two gain at 3–6 Hz cannot be seen, because the reference itself is
  shifted. Recordings with a weak estimate are left unshifted by a rule set in advance.
- **Fall labels** were read only after the recipe was frozen and the plan written
  ([`experiments/19_fall_v2/PLAN.md`](experiments/19_fall_v2/PLAN.md)). The gap analysis uses rank agreement between
  worn and virtual measures, which needs no label.
- **Rules before results.** The standing signal, the choice between two translators and the reliability rule for the
  offsets were each decided by a rule written before the deciding numbers were computed.

## 1. Frequencies above 3 Hz

**Would rebuilding at the video's 30 frames/s help?** The body model already runs on every frame of true 30 frames/s
video (2688 × 1520, no repeated frames). The *point-track branch* does not: it ran at 10 Hz on a 320-pixel crop, one
tracker pixel covering 3.6–5.5 source pixels. Rebuilding that branch at 30 Hz and full resolution does help, and the
tracks for it already exist.

| Candidate cause | Test | Result |
|---|---|---|
| Frame rate | A known motion (from the worn sensors) re-sampled and passed through the study's own simulation path (12g) | Perfect 30 frames/s: r 1.00 at 3–4.5 Hz, 0.98 at 4.5–6 Hz. Perfect 10 frames/s: 0.85 and 0.14. |
| 6 Hz low-pass | Body model re-simulated with cut-offs 3, 6, 10, 13 Hz and none (12b) | Walking accelerometer at 3–6 Hz: 0.19, 0.16, 0.14, 0.14, 0.14. |
| Differentiation | Second difference at 128 Hz, at 30 Hz, Savitzky–Golay (12b) | 0.16, 0.16, 0.15. |
| Motion estimation | Displacement that has to be measured against the body model's error, band by band (12c) | Trunk in walking: 2.0 mm at 3–4.5 Hz and 0.65 mm at 4.5–6 Hz; body-model error 4.9 and 2.5 mm. Gyroscope: the body model has about half the worn amplitude at 3–6 Hz and coherence below 0.1 at the trunk. |
| Position noise in general | White noise added to the known motion (12g) | 1 mm: r 0.95 / 0.81 in walking. 3 mm: 0.77 / 0.52. |
| **Clock offset** | The same test with an offset (12g); measured offsets (12d, 12e) | 20 ms: 0.89 / 0.78. 40 ms: 0.60 / 0.27. 60 ms: 0.19 / −0.35. Measured: median size 20–45 ms by task, SD 41–57 ms between recordings. |

Is the offset a clock offset and not a property of the tracks? Two independent signals give the same value per
recording: vertical trunk acceleration from tracks, and thigh and shank angular velocity from the body model (median
difference 9 ms; r = 0.98 where they agree within 20 ms, which is 80% of moving recordings). Two tracked patches agree
with each other at 3–6 Hz (0.78, 0.68) and two worn sensors do (0.91, 0.69), while patch against sensor was 0.38 and
0.17 before the offset was removed (14b).

**What was done.** (1) A track channel for the translator: the in-image part of each site's motion above 1 Hz from the
30 Hz tracks of every view (`lib/tat.py`). (2) Training on synchronised pairs: each worn target advanced by its
recording's offset; nothing is shifted when a signal is produced. Same people, folds and scoring:

| Translator (explore people) | Walking, whole band | 1–3 Hz | 3–6 Hz | TUG / turn / sit-to-stand at 3–6 Hz |
|---|---:|---:|---:|---:|
| Round one | 0.54 | 0.68 | 0.37 | 0.14 / 0.06 / 0.11 |
| + track channel | 0.57 | 0.68 | 0.39 | 0.17 / 0.11 / 0.18 |
| + track channel + synchronised pairs | 0.63 | 0.74 | 0.53 | 0.27 / 0.20 / 0.25 |

**What remains.** The gyroscope above 3 Hz. The translator's own gyroscope is better there (walking 0.18 → 0.28) but
ranks gait-timing measures worse (median Spearman 0.67 → 0.53) and lowers worn → virtual recognition (0.89 → 0.80),
so the calibrated body-model gyroscope was kept. In standing nothing above about 3 Hz is recoverable (section 4).

## 2. Translation

**Root cause, by axis** (14a; worn orientation used throughout so that only translation differs). In walking the
camera looks along the walkway. Above 1 Hz the body model's trunk acceleration along that viewing direction is
2.15 m/s² at 1–3 Hz and 2.29 at 3–6 Hz, against 0.56 and 0.37 for a worn horizontal axis: four to six times too
large. The lateral axis is 1.6–2.9 times too large. The vertical axis has the right size (1.01 against 1.09).

![Axis and ceiling](figures/fig12_axis_ceiling.png)

No single axis repairs it: at the trunk r is 0.29 as is, 0.48 with the worn vertical component, 0.52 with worn depth,
0.76 with both horizontal components. At thighs and shanks depth alone takes 0.30 to 0.70, because a swinging leg
moves along the view.

**How translation can be measured better from the available video.**

| Measurement | Where it helps | Evidence |
|---|---|---|
| 30 Hz full-resolution tracks, image plane | Trunk, head, arms, at 1–6 Hz; all tasks | Vertical trunk acceleration at 1.5–3 Hz: walking 0.58 → 0.67, sit-to-stand 0.51 → 0.72, TUG 0.54 → 0.68, turn 0.21 → 0.41 (13a, before removing the offset). With it removed, walking: 0.83 at 1.5–3 Hz, 0.72 at 3–4.5 Hz, 0.61 at 4.5–6 Hz (12d). |
| The same tracks from a second view | The axis one camera does not see | Walking trunk, 1–3 Hz, three-axis accelerometer: 0.29 body model, 0.32 one view, 0.40 every view (13b). |
| Raw 2D keypoints | A little, at 1–3 Hz | Weaker than tracks at every band above 1.5 Hz (13a); the 5 Hz low-pass of the cleaned keypoints is not the limit (cleaned and raw agree to 0.01). |
| 10 Hz tracks on a 320-pixel crop (the report's) | Up to about 3 Hz | 0.32 at 3–4.5 Hz, 0.04 at 4.5–6 Hz in walking. |
| Anything, for thighs, shanks and feet | Not from the image plane | The body model is equal or better at every band (feet in walking, 0.5–1.5 Hz: 0.64 against 0.37); fast, self-occluding segments lose their tracks. |

**What it bought in the final signal.** In sit-to-stand, turning and TUG the tracks add information the translator did
not have (linear probe, 13d: sit-to-stand arms at 3–6 Hz 0.11 → 0.33; turning trunk 0.04 → 0.19). In walking they add
little once the translator is trained on synchronised pairs: the remaining error is the depth axis.

## 3. The reconstruction ceiling

The first-round ladder (figure 3) mixed two kinds of ceiling. The gait-template numbers (0.47 with other people's
template, 0.58 with a person's own) are ceilings of a *model class*: what any model can do that only knows gait phase.
They say that half of the trunk signal in walking is not a repeatable function of phase; they do not say what the
video can measure. The measurement ceilings are these:

| Condition (walking, accelerometer, 0.1–6 Hz) | Trunk and head | Arms | Thighs and shanks | Feet |
|---|---:|---:|---:|---:|
| Body-model translation (worn orientation) | 0.29 | 0.26 | 0.30 | 0.49 |
| Perfect image plane from the one camera, body-model depth | 0.59 | 0.58 | 0.65 | 0.75 |
| **Perfect image plane, no depth information above 1 Hz** | **0.85** | **0.73** | 0.70 | 0.62 |
| Worn translation on all axes (video orientation; round one) | 0.94 | 0.84 | 0.90 | 0.96 |
| Round two, as delivered (explore people) | 0.63 | 0.58 | 0.54 | 0.65 |

- **Trunk and arms: methodological.** One camera, tracked perfectly in the image, would give 0.85 at the trunk
  (0.91 at 3–6 Hz). The gap from 0.63 is the in-image measurement and how it is used, not geometry. Tracker noise is
  not what limits it (two patches agree at 0.7–0.9 where a patch and a sensor agree less); what a patch of clothing on
  the front of the trunk does and what a strapped sensor on the back feels are not the same motion above 3 Hz.
- **Thighs, shanks and feet in a frontal view: fundamental for this camera.** Their main acceleration is along the
  viewing direction; removing fast depth lowers the feet to 0.62. Only a second, side-on view changes that (worn
  lateral and depth together: 0.86 and 0.87).
- **Standing above about 1 Hz: fundamental at this resolution.** The motion is tenths of a millimetre (section 4).
- **Anything at 3–6 Hz without synchronisation: unmeasurable as agreement**, whatever the reconstruction.

## 4. Standing sway

![Standing](figures/fig13_standing_sway.png)

**Causes, each measured.**

1. **Size.** In quiet standing the worn lumbar accelerometer is 33 mm/s² at 0.1–0.5 Hz and 9–16 mm/s² in each band
   above; the feet are at 4–7 mm/s², the sensors' own floor. At 0.1–0.5 Hz, 70–97% of the power is gravity seen
   through tilt; above 0.5 Hz it is translation. As displacement the trunk moves 2.4 mm at 0.5–1 Hz and 0.2 mm at
   2–3 Hz. With 0.3 mm of position noise a perfect method would reach r 0.47 at 1–3 Hz and 0.23 at 3–4.5 Hz (12g).
2. **Settling.** The first 5 s and last 2 s of a clip (23% of its length) hold 36–45% of the power at trunk and legs
   and 51–53% at arms and hands: lowering the arms, shifting the feet. Whole-clip agreement at the arms is partly a
   measure of that.
3. **The exported signal has no fast part.** It keeps the gravity term only, from 10 Hz low-resolution tracks: its
   amplitude is 0.46 of worn at 0.5–1 Hz and 0.17 at 1–2 Hz. A pendulum has both terms with the same sign
   (f = D″ − (g/h)·D); from 30 Hz full-resolution tracks, with no fitted gain, trunk agreement in quiet standing goes
   from 0.49 to 0.65 at 0.5–1 Hz, 0.19 to 0.44 at 1–2 Hz and 0.03 to 0.25 at 2–3 Hz, at 0.74–1.08 of the worn
   amplitude.
4. **Round one made it worse twice.** The translator's shape is poorer than the physical signal in standing (0.24
   against 0.37), and the assembly added the body model's drift below 0.1 Hz (0.08–0.09 m/s² at the lumbar): waveform
   0.38 → 0.31, ranking of sway size 0.64 / 0.71 → 0.55 / 0.57.

**What was done, and the trade-off that remains.** With the assembly fixed, seven standing signals were compared under
a rule fixed in advance. No single one is best at everything:

| Standing signal (explore people) | Waveform r | r at 1–3 Hz | Sway-magnitude ranking, closed / open | Frequency-and-shape ranking | Eyes open vs closed, lumbar (virtual → worn) |
|---|---:|---:|---:|---:|---:|
| Round-one hybrid | 0.23 | 0.01 | 0.54 / 0.48 | 0.49 / 0.35 | 0.47 |
| Report's export as it is | 0.39 | 0.09 | 0.77 / 0.67 | 0.20 / 0.27 | 0.51 |
| **Report's signal, worn frame, spectrum corrected (recommended)** | 0.37 | 0.09 | 0.79 / 0.70 | 0.38 / 0.38 | 0.49 |
| Report's signal below 0.5 Hz + weighted 30 Hz pendulum above (alternative) | 0.38 | 0.32 | 0.77 / 0.66 | 0.42 / 0.31 | 0.49 |
| 30 Hz pendulum, spectrum corrected | 0.37 | 0.31 | 0.73 / 0.63 | 0.43 / 0.27 | 0.64 |
| Translator shape, round-two inputs | 0.24 | 0.08 | 0.53 / 0.61 | 0.40 / 0.43 | 0.65 |

On the confirmation people the recommended signal gives 0.31 (round one 0.20, export 0.31) and sway-magnitude ranking
0.82 / 0.39 (round one 0.76 / 0.37). The alternative did better there than the signal chosen by the rule: 0.33 overall,
0.44 against 0.17 at 1–3 Hz, 0.15 against 0.01 at 3–6 Hz, frequency-and-shape ranking 0.41 / 0.28 against 0.21 / 0.24.
If waveform agreement in standing is the aim, use the alternative.

**Ranking of sway magnitude could not be raised above the report's own signal.** Tried on the lumbar horizontal SD
(15c): tracker (10 Hz against 30 Hz), band, the translation term, a noise share from disagreement between cameras,
joining the two trackers at 0.5 Hz, and one lean angle shared by trunk and legs. Report's export: 0.52 / 0.75 (eyes
closed / open, explore people). Best alternatives: 0.67 / 0.54 and 0.58 / 0.60. Adding the translation term or bands
above 0.5 Hz adds tracker noise to every magnitude statistic.

## 5. ICC up, Pearson down

**The calculations are correct.** ICC(A,1) recomputed from mean squares agrees with `lib/features.icc` to
2 × 10⁻¹⁶ over 19,736 descriptor comparisons.

**What the two numbers measure.** For two measurements of the same people, Lin's concordance factorises exactly into
Pearson r times a term C_b that is 1 only when virtual and worn values have the same mean and the same spread across
people; ICC(A,1) differs from that product by 0.011 at the median here. Pearson r asks only whether people are ordered
and spaced alike. A method can therefore gain ICC by fixing size while losing some ordering.

![ICC and Pearson](figures/fig14_icc_pearson_decomposition.png)

| Standing, 12 confirmation people | Pearson r | C_b | ICC | Spearman | Pearson without its most influential person |
|---|---:|---:|---:|---:|---:|
| Body model | 0.82 | 0.70 | 0.51 | 0.49 | 0.38 |
| Routed export | 0.52 | 0.32 | 0.18 | 0.33 | −0.04 |
| Calibration only | 0.53 | 0.50 | 0.25 | 0.30 | −0.03 |
| Round-one hybrid | 0.61 | 0.76 | 0.45 | 0.39 | 0.10 |

- Against the export and calibration, the hybrid's higher ICC comes mostly from C_b (0.76 against 0.32 and 0.50): its
  values have the right size.
- **The body model's Pearson of 0.82 is one person.** That person is 2.8 SD above the others on both worn and virtual
  descriptors; leaving them out lowers r most in every one of 240 amplitude descriptors, to 0.46. On the 23 explore
  people the body model's r is 0.32 and the hybrid's 0.37. Removing the settling windows does not change it (0.83).
- **What it says about reconstruction quality.** In standing no method orders people well on plain descriptors
  (Spearman 0.3–0.5). Round one fixed size, not ordering. With 12 people a Pearson r can rest on one of them; rank
  correlation and a leave-one-out range are now reported beside it.

## 6. Which task, site and signal fails, and why

[`tables/17_task_atlas/a_atlas_v4a_s_oe.csv`](tables/17_task_atlas/a_atlas_v4a_s_oe.csv) holds every cell with the
measured quantities behind it. Of 150 cells (five tasks, 15 sites, two signals; explore people), 29 are below r = 0.4
with the round-two signal: 24 in standing, the feet's gyroscope in sit-to-stand, and three hand or shank
accelerometer cells in turning and TUG.

| Round two, r by task and site group | Trunk, head | Arms, hands | Thighs, shanks | Feet |
|---|---:|---:|---:|---:|
| Walking, accelerometer / gyroscope | 0.63 / 0.65 | 0.58 / 0.67 | 0.54 / 0.71 | 0.65 / 0.76 |
| TUG | 0.57 / 0.49 | 0.45 / 0.58 | 0.44 / 0.65 | 0.55 / 0.69 |
| 360° turn | 0.60 / 0.77 | 0.48 / 0.62 | 0.44 / 0.69 | 0.60 / 0.68 |
| Sit-to-stand | 0.83 / 0.79 | 0.81 / 0.70 | 0.75 / 0.74 | 0.41 / 0.24 |
| Standing | 0.40 / 0.21 | 0.27 / 0.21 | 0.36 / 0.16 | — |

| Mechanism | Where | Measured by | Fundamental or fixable |
|---|---|---|---|
| Signal below what video resolves | Standing, every site; feet in sit-to-stand (they do not move) | Worn RMS below 0.1 m/s² or 0.03 rad/s | Fundamental at this resolution |
| Motion along the viewing direction | Thighs, shanks, feet and hands in walking, TUG, turning | Swapping in worn depth raises r by more than 0.15 | Needs a side view |
| Translation noise | Trunk and arms, all moving tasks | Body-model amplitude more than 1.5 times worn | Reduced by the track channel and the translator; depth part remains |
| Sparse fast events | Feet and shanks at heel strike; standing (settling) | Kurtosis above 6 with more than 15% of power at 3–6 Hz | Partly: timing now learnable with synchronised pairs; a strapped sensor's own response is not in the video |
| Sensor axes differ from the nominal placement | Hands and wrists in TUG and sit-to-stand | r with no fitting far below r after alignment | Fixed on average by the mount rotation; per person needs a calibration pose |
| Clip ends | Every task | Error in the first 0.25 s is 2.8 times, at 0.5–1 s 1.5 times the error beyond 1 s (walking) | Fixable upstream: run the body model with a margin of at least 1 s and discard it. The study's guard is 0.25 s |
| Clock offset | Every recording | 12e | Fixed for scoring and training by synchronisation; at acquisition by a shared trigger or a sync movement |

The drift of the hybrid line at the ends of the first-round walking figure is the clip-end error: it is already in
the body-model signal (ratio 1.85) and the spectral stages add 0.07; padding them changed nothing (17b).

## The second-round recipe

| Stage | What it does | Change from round one |
|---|---|---|
| 0. Synchronise (training only) | Advance each worn target by its recording's clock offset | New |
| 1. Frame | One rotation per site and task into the worn sensor's frame | Unchanged |
| 2. Translator | Small temporal network, all 15 sites in and out | + track-anchored translation channel; trained on synchronised pairs |
| 3. Spectrum | Power in six bands set to the worn average per task, site and signal | Applied to an extended clip |
| 4. Moving tasks | Accelerometer: translator waveform, power per band from the calibrated physical signal. Gyroscope: calibrated body model | Unchanged logic |
| 5. Standing | The report's tracked-tilt signal in the worn frame with corrected spectrum; only the clip mean from the body model | New |

```bash
source Claude_try/env.sh && source Claude_try/experiments/18_recipe_v2/env_v2.sh
$py Claude_try/experiments/13_translation/c_build_tat.py tat_all_x1        # track channel, once
$py Claude_try/experiments/15_sway/b_build_rout2.py                        # standing rebuilt from 30 Hz tracks, once
$py Claude_try/experiments/12_frequency/e_sync_table.py                    # one clock offset per recording
$py Claude_try/experiments/12_frequency/f_build_synced_dataset.py          # synchronised training pairs
bash Claude_try/experiments/18_recipe_v2/run_confirm_v2.sh                 # train on 28 people, predict and score 12
```

### Confirmation results

Full tables: [`tables/18_recipe_v2/summary_confirm.md`](tables/18_recipe_v2/summary_confirm.md) and
`summary_explore.md`.

![Waveform by band](figures/fig15_waveform_by_band_confirm.png)

| Measure (12 confirmation people) | Report's export | Round one | Round two | Round-one logic on the new inputs |
|---|---:|---:|---:|---:|
| Plain descriptors, 15 sites: median ICC / Spearman | 0.45 / 0.66 | 0.62 / 0.66 | 0.64 / 0.67 | 0.67 / 0.68 |
| Report's clinical features: median ICC | 0.22 | 0.30 | 0.29 | 0.27 |
| Report's clinical features: median Spearman | 0.40 | 0.44 | 0.43 | 0.39 |
| Sway-magnitude ranking, eyes closed / open | 0.81 / 0.39 | 0.76 / 0.37 | 0.82 / 0.39 | 0.55 / 0.31 |
| Task recognition, worn → virtual, 15 sites | 0.62 | 0.83 | 0.81 | 0.82 |
| Task recognition, virtual → worn, 15 sites | 0.57 | 0.80 | 0.76 | 0.87 |

Downstream agreement did not move with the waveform gain. Two readings, both supported: the features that matter rank
people by quantities the waveform gain does not touch (section 7), and with 12 people differences of 0.03 are noise.
For moving a classifier between virtual and worn data, the translator-shaped standing signal ("round-one logic on the
new inputs", `v4a_hyb5`) is the better choice (0.87 against 0.76; 0.89 against 0.79 on explore people).

**Against the recipe, as listed before the run:** clinical-feature ICC and Spearman are not above round one (0.29
against 0.30; 0.43 against 0.44); virtual → worn task recognition is lower with the recommended standing signal; the
TUG interval touches zero; standing is equal to the export, not above it.

## 7. Fall-history classification

![Fall history](figures/fig17_fall_history.png)

**Why the gap exists.** The fall models are trained and tested on one kind of signal, so only how well a signal
*ranks people* matters. For the measures the worn-sensor fall model itself selected, the agreement in ranking between
worn and virtual values was computed without any label, and the AUC it implies was predicted with the normal
attenuation model AUC_virtual = Φ(ρ·Φ⁻¹(AUC_worn)):

| Test | What the worn model relies on | Rank agreement ρ (export) | Worn AUC | Virtual AUC | Predicted from ρ |
|---|---|---:|---:|---:|---:|
| Sway, eyes open | Lumbar sway magnitude | 0.60 | 0.92 | 0.80 | 0.80 |
| Sway, eyes closed | Lumbar sway area, medio-lateral power | 0.80 | 0.90 | 0.83 | 0.85 |
| 360° turn | Head-to-trunk heading, head pitch, trunk excursion | 0.68 | 0.74 | 0.67 | 0.67 |
| 6-min walk | Stance, stride and swing time variability | 0.35 | 0.74 | 0.50 | 0.59 |
| TUG | The same orientation measures, sub-task durations | 0.40 | 0.68 | 0.48 | 0.57 |
| 5× sit-to-stand | (virtual already at the worn level) | 0.59 | 0.81 | 0.83 | 0.70 |

(Features-only model.) Over the six tests the prediction correlates with the observed AUC at r = 0.88 and has the same
mean (0.70 against 0.69). **The gap is what the measurement error of the fall-relevant measures predicts.** To come
within 0.03 of the worn AUC a test needs ρ of about 0.85.

**What round two changed** (40 people, every person's signals from a fit on the other 35; the project's analysis
unchanged; plan and prediction written first):

| Previous-year outcome, encoder + features | Worn | Export | Round one | Round two | Round two, alternative standing |
|---|---:|---:|---:|---:|---:|
| 6-min walk | 0.75 | 0.65 | 0.71 | 0.71 | 0.71 |
| 360° turn | 0.71 | 0.58 | 0.60 | 0.61 | 0.61 |
| 5× sit-to-stand | 0.77 | 0.82 | 0.83 | 0.83 | 0.83 |
| TUG | 0.75 | 0.68 | 0.73 | 0.67 | 0.67 |
| Sway, eyes open | 0.89 | 0.79 | 0.76 | 0.80 | 0.80 |
| Sway, eyes closed | 0.93 | 0.81 | 0.83 | 0.81 | 0.82 |
| **Mean** | **0.80** | **0.72** | **0.74** | **0.74** | **0.74** |

Round two minus export: +0.014 [−0.021, 0.050]; differences of ±0.10 arise with shuffled labels. Round two minus worn:
−0.062 [−0.135, 0.005]. **No improvement shown, as predicted.** The project's own figure for the new signals is
[`figures/fall_round2/prior2_auc_by_test.png`](figures/fall_round2/prior2_auc_by_test.png).

Label-free check: over all 531 matched measures the median rank agreement with worn is 0.45 for round two, 0.43 for
the export and 0.35 for round one; in standing with eyes closed 0.50 against 0.37 and 0.35. For the measures the worn
model selected it is 0.82 / 0.57 in standing (export 0.80 / 0.60; round one 0.75 / 0.46).

**All six tests in one model** (added on request; `experiments/19_fall_v2/combined_tests.py`). For each modality the
six tests' encoder values and movement features are placed side by side and the project's procedure is run unchanged
(same 20-feature limit, leave one case and one control out, 500 label shuffles). The script first reproduces the
project's stored per-test AUCs (largest difference 6 × 10⁻¹⁷). 36 people have all six tests, 6 of them cases.

| All six tests, encoder + features | Virtual IMU only | Video only | Virtual IMU + video |
|---|---:|---:|---:|
| GVHMR + WIMUSim | 0.83 (p = 0.046) | 0.74 | 0.79 |
| Routed export (report) | 0.81 (p = 0.070) | 0.74 | 0.78 |
| Round two | 0.85 (p = 0.030) | 0.74 | 0.78 |

Pooling the tests gives a virtual-IMU model at the level of the best single test, and again does not separate the
three signal sets: omitting one case moves each of these AUCs between about 0.80 and 0.99. p-values are unadjusted.
Figures with the added row: `figures/fall_combined/<set>/prior2_auc_by_test.png`. The worn-sensor counterpart of this
row was not computed.

**Why it cannot be closed with these videos, by test.**

- **Standing** needs lumbar sway size ranked at about 0.87; six ways of measuring it stay at 0.5–0.75 (section 4).
  The limit is millimetre-level motion seen at about 2 mm per pixel.
- **Walking** needs stride-to-stride timing variability. No signal set ranks it better (median over gait-timing
  measures 0.65–0.67 on explore people; the selected variability measures 0.03–0.35 over 40 people). Published video
  gait events are off by 20–30 ms on average (Stenum et al. 2021), as large as the stride-time SD being measured.
- **Turning and TUG** need orientation of head against trunk. Those measures come from the body model's orientation,
  which no stage of this pipeline changes (heading separation of sternum and lumbar: ρ −0.13 to 0.09).
- **Six cases.** The standard error of one AUC is about 0.1; a gap of 0.06 could not be shown closed even if it were.

## Fundamental limits and methodological ones

| Limitation | Kind | Evidence |
|---|---|---|
| No agreement above 3 Hz | **Methodological** for the accelerometer in moving tasks: clock offset and choice of measurement | 0.12 → 0.53 in walking |
| Gyroscope above 3 Hz | Open: body-model rotation has half the worn amplitude there; no image measurement of rotation was built | 12c |
| Depth-axis translation from one camera | **Fundamental** for that camera; a second view lifts it | 14a, 13b |
| In-image translation at trunk and arms | **Methodological**: ceiling 0.85, delivered 0.63 | 14a |
| Thighs, shanks, feet in a frontal view | **Fundamental** for that view | 14a |
| Standing above about 1 Hz | **Fundamental** at 2 mm per pixel | 12c, 12g, 15a |
| Ranking of sway magnitude | At its limit with the cached tracks (0.5–0.75) | 15c |
| Standing waveform in round one | **Methodological** (assembly), fixed | 15d |
| Clip ends | **Methodological**, upstream | 17c |
| Per-person sensor placement | Fundamental without a calibration pose | Round one |
| Fall classification below worn | Follows from the three ranking limits above | 19a |

## What this means for the report's three questions

1. **How closely do measures from virtual IMUs agree with measured IMUs across tasks?** Part of the disagreement
   reported at 1–6 Hz was a clock offset in the reference, not a failure of the virtual signal. With it removed and
   used in training, accelerometer agreement on untouched-for-fitting people is 0.51–0.77 in the four moving tasks and
   0.31 in standing. Agreement of derived measures is set by how well people are ranked, which the waveform gain does
   not change.
2. **How do point tracks affect agreement during sway and larger movements?** More than the report could show, because
   its tracks were 10 Hz at low resolution. At 30 Hz and full resolution, tracks carry the image-plane motion of trunk
   and arms up to 6 Hz in every task and the 0.5–3 Hz part of sway. They do not help thighs, shanks and feet, and they
   do not improve the ranking of sway magnitude.
3. **Can the amount of movement decide when to rely on tracks?** The switch between standing and moving still
   suffices for the final signal. Inside standing the useful split is by frequency, not by amount of movement: the
   report's slow tilt signal below 0.5 Hz, the 30 Hz tracks above.

## Recommendations

1. **Record a synchronisation event** (a jump or a heel drop in view of the camera with sensors on) in every
   recording, or trigger both systems together. Until then, estimate one offset per recording from tracks
   (`lib/sync.py`) before training or scoring anything above 1 Hz.
2. **Re-run the point tracks at 30 Hz and full resolution** as the standard track branch. The cached Lucas–Kanade
   tracks already beat the 10 Hz tracks above 0.5 Hz; a modern tracker at full resolution was not tested and is the
   obvious next step.
3. **Use the round-two recipe when the accelerometer waveform matters**, with the alternative standing signal if
   standing waveform matters, and with the translator-shaped standing signal (`v4a_hyb5`) if a classifier has to move
   between virtual and worn data.
4. **Never take the slow part of a standing signal from the body model.**
5. **Cut clips with a margin of at least one second** on each side for the body model and discard it.
6. **For fall classification, do not expect gains from waveform work.** The three targets are the ranking of lumbar
   sway size (needs finer resolution on the trunk: a closer or longer-lens view), stride-timing variability (needs a
   higher frame rate or foot contact measured directly) and head-to-trunk orientation (needs a better orientation
   estimate than the body model's spine).
7. **A side view of the walkway** is what the legs and feet need; no processing of the frontal view replaces it.
8. **Report rank correlation and a leave-one-out range** beside Pearson r and ICC whenever fewer than about 20 people
   are compared.

## Limits of this round

- 12 confirmation people in their second use; intervals are wide for everything except waveform agreement.
- The clock offset is estimated with the worn sensors of the scored recording. It is method-independent, but scores
  with it are not comparable with the first-round tables or the report's.
- Offsets in standing come from the pendulum signal and are less certain. Of 234 recordings, 37 have no reliable
  estimate and are left unshifted (16 standing and 13 TUG recordings among them).
- The cached tracks are frame-to-frame Lucas–Kanade steps (median over up to 36 points per patch). A better tracker
  could do better; none was run on the videos in this round.
- The body model was not re-run. Its inputs for most walking clips were keypoints low-passed at 5 Hz; that was shown
  not to limit the keypoints' own content, but its effect inside the body model was not tested.
- Published work used is listed, with what was and was not verified, in [LITERATURE.md](LITERATURE.md). No paper was
  found that reports video-against-worn agreement by frequency band, or video-against-IMU gait-event timing.

## Layout of this round

| Path | Contents |
|---|---|
| `ROUND2.md`, `LITERATURE.md` | This summary; verified references and how each bears on a finding |
| `HYPOTHESES.md` (second part) | Sixteen root-cause and eleven solution hypotheses with tests and outcomes |
| `experiments/12_frequency` … `20_report_v2` | Scripts by question; index in `experiments/README.md` |
| `lib/resim.py`, `tracks.py`, `tat.py`, `sway.py`, `sync.py` | Re-simulator, cached-track readers, track-anchored translation, pendulum, clock offsets |
| `tables/12_*` … `tables/19_*` | Aggregate results (no participant-level values) |
| `figures/fig11`–`fig17`, `figures/fall_round2/` | Figures of this round (the folder is listed in `Claude_try/.gitignore`) |
| `private/` | Offsets, datasets, predictions, logs (not tracked) |
