# Follow-up: corrected rules and a revised model

**26 December 2026 · exploratory, same 40 participants as before**

This folder corrects two test rules of `PIPELINE.md` that were mine and wrong, runs the two follow-ups proposed
after the first run, and repairs the weakness that made the first model fail in standing. Everything is scored
with the unchanged code of `11_evaluation/clinical.py` and `03b_uncertainty/test.py`. The baselines of the first
run are reproduced exactly (GVHMR 0.535, Stage A 0.559, report's pipeline 0.663, round two 0.670).

**Outcome.** Three weaknesses of the first model are repaired, and one of my rules is reversed by the data.

- **Body model.** HTD-Refine, now run on 969 of the 1,000 evaluation clips, doubles trunk accelerometer
  agreement at 1-3 Hz (0.29 to 0.57) and is the only method that improves the gyroscope. It reaches the level of
  round two, which was trained on this cohort's worn sensors, without using any worn data. It leaves the
  moving-task features where they were (+0.005 [−0.034, 0.044]).
- **Standing.** A quiet-stance term lifts standing from 0.37 to 0.59-0.64, the level of the report's pipeline and
  round two (0.60 and 0.62), with no task label.
- **Gait variability.** With a stride detector made for short clips and strides pooled across clips, virtual and
  worn stride-time SD agree at 0.90, and the relation to frailty rises from 0.06 to 0.45-0.47.
- **Overall.** The revised model reaches 0.696 on the main features, against 0.566 for GVHMR and 0.677 for the
  report's pipeline on the same clips. On features it is not distinguishable from the two earlier pipelines
  (+0.02 with intervals across zero). On signals it is ahead at the trunk at 1-3 Hz and in the gyroscope, and
  behind round two above 3 Hz and at the legs.
- **Relation to frailty.** Unchanged against GVHMR on the main features (section 7).

| Same 969 evaluation clips, 35 people | Main features, rank agreement / ICC | Trunk accelerometer 1-3 Hz, r / amplitude ratio | Trunk gyroscope 1-3 Hz, r |
|---|---:|---:|---:|
| GVHMR | 0.566 / 0.487 | 0.288 / 1.93 | 0.292 |
| Report's pipeline | 0.677 / 0.577 | 0.322 / 1.55 | 0.304 |
| Round two | 0.677 / 0.567 (46 entries) | 0.573 / 0.94 | 0.297 |
| **Revised model (HTD-Refine + quiet-stance term)** | **0.696 / 0.584** (0.692 / 0.579 on the 46) | **0.649 / 0.90** | **0.365** |

Features are 48 estimable entries. 31 evaluation clips could not be refined and are left out for every method
(section 2), which is why GVHMR reads 0.566 here and 0.535 on all 1,000 clips.

All 40 participants had been used before and several variants were tried on the evaluation people, so these
numbers describe this cohort and are not a validation.

## 1. What was wrong and how it is corrected

| Rule in `PIPELINE.md` | What was wrong | Correction used here |
|---|---|---|
| T1b guard: "no entry at 0.75 or more drops by over 0.05", on five people | With five people a rank correlation moves in steps of 0.1. The smoothing control failed the same guard (step time 0.987 to 0.850) | HTD-Refine is run on the evaluation people and judged by paired intervals, per entry and per group (section 2) |
| T2 bars: noise at most 0.03 pixel per frame, gain 0.9-1.1 from 0.01 pixel | Not tied to the signal they protect. At 0.01 pixel the recorder's compression keeps 9-56% of the motion, so no tracker could pass | Tracker noise expressed as an acceleration and compared with the worn signal in the same band (section 3) |
| Step 4: "orientation is left to the body model" | In quiet stance most of the sway signal is gravity seen through the body's lean. A position-only correction cannot produce it | A quiet-stance term that sets the lean from the tracks (section 4) |
| Section 5.2: gait variability "needs more observation time" | T8 showed the clips hold enough strides. What fails is stride detection on short clips | A stride detector for short clips and pooling across clips (section 5) |

## 2. HTD-Refine on the evaluation people

**Coverage.** HTD-Refine needs the raw GVHMR result, the boxes and the clip video. They existed for 262 of the
1,040 clips. For the other 778 (recovered walking bouts and TUG passes) only the final motion had been kept.
`gvhmr_raw.py` repeats the study's GVHMR step for the 747 stored motions that have a recipe and keeps the raw
files. Every one reproduces the stored motion (largest difference 0.004 mm in position, 8e-6 rad in rotation).
HTD-Refine then ran on 1,035 clips. 1,009 pass the check that the re-simulated GVHMR signals equal the stored
ones: 969 evaluation clips of all 35 people and the 40 development clips.

| Evaluation clips left out | Reason |
|---|---|
| 26 (18 walking, 3 TUG, 2 turn, 2 chair rise, 1 standing) | Their raw files exist only in the study's archive, and that motion is not the one their stored signals were made from |
| 3 long chair-rise clips | No recipe to repeat GVHMR |
| 2 standing clips | No stored motion |

Run time on two GPUs: 50 minutes to regenerate GVHMR, 90 minutes of HTD-Refine for the first 262 clips and 3 h
20 min for the other 773. With two workers per card 148 clips ran out of GPU memory and were rerun alone.

**Decision rule, not blind.** I fixed it after a code test had shown me partial results for 16 of the 34 people.
Adopt HTD-Refine if (a) at the trunk at 1-3 Hz the gain over GVHMR and over GVHMR smoothed to the same jerk has
its interval above zero for accelerometer or gyroscope, and (b) for the moving-task entries the paired difference
to GVHMR in mean rank agreement has its lower bound above −0.05 and no entry that GVHMR has at 0.75 or more has
its whole interval below −0.05. It was first read on the 222 evaluation clips that had raw files and is read
again here on all 969. Both readings are given.

**Signals** (968 clips with a scored worn window, same site windows for every method; correlation / amplitude ratio).

| Method | Trunk 1-3 Hz | Trunk 3-6 Hz | Arms 1-3 Hz | Legs 1-3 Hz | Trunk gyroscope 1-3 Hz |
|---|---:|---:|---:|---:|---:|
| GVHMR | 0.288 / 1.93 | 0.045 / 2.83 | 0.265 / 1.61 | 0.328 / 1.10 | 0.292 |
| GVHMR smoothed to the same jerk | 0.302 / 1.70 | 0.069 / 0.65 | 0.277 / 1.48 | 0.337 / 0.96 | 0.296 |
| Tracks wherever supported (GVHMR base) | 0.448 / 1.19 | 0.179 / 1.51 | 0.398 / 1.20 | 0.360 / 0.90 | 0.292 |
| **HTD-Refine** | **0.566 / 0.87** | **0.212 / 0.53** | **0.501 / 0.91** | **0.462 / 0.80** | **0.365** |
| HTD-Refine + tracks | 0.555 / 1.06 | 0.295 / 0.91 | 0.557 / 1.00 | 0.458 / 0.91 | 0.365 |
| Report's pipeline | 0.322 / 1.55 | 0.049 / 2.15 | 0.287 / 1.49 | 0.338 / 0.88 | 0.304 |
| Round two | 0.573 / 0.94 | 0.317 / 0.96 | 0.474 / 1.07 | 0.506 / 0.91 | 0.297 |

- Trunk accelerometer at 1-3 Hz: +0.278 [0.243, 0.308] over GVHMR, +0.265 [0.232, 0.294] over the smoothing
  control, −0.006 [−0.023, 0.010] against round two. Error falls from 0.91 to 0.38 m/s².
- Trunk gyroscope at 1-3 Hz: +0.073 [0.058, 0.088] over GVHMR and +0.068 [0.054, 0.083] over round two.
- By task, trunk accelerometer at 1-3 Hz: walking 0.36 to 0.79, TUG 0.31 to 0.63, turn 0.23 to 0.59, chair rise
  0.56 to 0.80. Standing stays at 0.07, which is why the quiet-stance term is needed (0.46 with it).
- The line-of-sight amplitude falls from 2.30 times the worn one to 0.76 (smoothing control 1.59).
- At 3-6 Hz HTD-Refine is too smooth (amplitude 0.53) and stays below round two (−0.104 [−0.129, −0.077]).
  At the legs at 1-3 Hz it is also below round two (−0.044 [−0.065, −0.022]).
- Tracks on top of HTD-Refine help at the arms (+0.056 [0.046, 0.065] at 1-3 Hz, +0.143 at 3-6 Hz) and restore
  the amplitude at 3-6 Hz, but lower the trunk at 1-3 Hz slightly (−0.012 [−0.022, −0.002]).

**Main features** (48 estimable entries: 28 moving, 20 standing; rank agreement / ICC).

| Method | All | Moving tasks | Standing |
|---|---:|---:|---:|
| GVHMR | 0.566 / 0.487 | 0.731 / 0.681 | 0.336 / 0.216 |
| GVHMR smoothed to the same jerk | 0.553 / 0.504 | 0.696 / 0.661 | 0.354 / 0.285 |
| HTD-Refine | 0.594 / 0.546 | 0.735 / 0.684 | 0.397 / 0.354 |
| **HTD-Refine + quiet-stance term** | **0.696 / 0.584** | **0.735 / 0.684** | **0.640 / 0.443** |
| HTD-Refine + tracks + quiet-stance term | 0.680 / 0.562 | 0.736 / 0.701 | 0.603 / 0.366 |
| Stage A + quiet-stance term | 0.679 / 0.570 | 0.730 / 0.687 | 0.606 / 0.407 |
| Report's pipeline | 0.677 / 0.577 | 0.731 / 0.682 | 0.600 / 0.429 |

- Moving tasks, HTD-Refine against GVHMR: +0.005 [−0.034, 0.044] in rank agreement, +0.003 [−0.027, 0.037] in
  ICC. Against the smoothing control: +0.040 [0.007, 0.073].
- No entry that GVHMR has at 0.75 or more has its whole interval below −0.05. Step time stays at 0.96-0.97.
  HTD-Refine has 12 moving entries at 0.75 or more against 14: two cross the line by 0.03-0.05.
- Standing before the quiet-stance term: +0.061 [0.003, 0.116] in rank agreement, +0.138 [0.080, 0.227] in ICC.
- Single stride durations against the worn reference strides (789 walking clips): error SD 36.6 to 35.1 ms with
  the mid-swing detector and 37.1 to 32.7 ms with the study extractor.
- Entries that move the wrong way, with intervals that reach zero: the extractor's stride-time SD (rank
  agreement 0.60 to 0.41, −0.18 [−0.39, 0.01], 21 people) and chair-rise peak vertical velocity (ICC 0.43 to
  0.28, −0.16 [−0.29, 0.03]).
- Entries that improve: TUG chair-rise duration (ICC 0.23 to 0.66, +0.43 [0.00, 0.75]) and gait acceleration
  RMS (ICC 0.23 to 0.40, +0.17 [0.02, 0.29]).
- HTD-Refine + quiet-stance term against the report's pipeline: +0.019 [−0.032, 0.071]. On the 46 entries that
  round two also has: 0.692 / 0.579 against 0.677 / 0.567, +0.016 [−0.033, 0.068].

**Verdict by the rule.** On all clips both criteria are met: the signal gains have their intervals above zero,
the moving-task difference is +0.005 with lower bound −0.034, and no entry is lost. On the first 222 clips the
feature criterion had not been met (−0.025 [−0.077, 0.024]). The rule was not blind and the second reading adds
clips of the same people, so this describes the cohort and confirms nothing. In words: HTD-Refine clearly
improves the signals and leaves the moving-task features where they were.

The smoothing control matched HTD-Refine's joint jerk within 1% on 1,007 of 1,009 clips. Two standing clips
could not be matched.

All clips: [Signals](all_waves.csv) · [by task](all_waves_task.csv) · [paired differences](all_waves_contrasts.csv) ·
[Feature groups](all_groups.csv) · [entries](all_entries.csv) · [entry differences](all_entry_contrasts.csv) ·
[with round two](all_round2_groups.csv) · [Stride timing](all_strides_detection.csv) · [Jerk and depth](htd_jerk_depth.csv)

First 222 clips: [Signals](htd_waves.csv) · [Feature groups](htd_groups.csv) · [entries](htd_entries.csv) ·
[Stride timing](htd_strides_detection.csv)

## 3. Tracker bench in physical units

The bench noise of each tracker is converted to an acceleration per band (white step noise up to 15 Hz, the
study's image scale of 2.1-2.8 mm per pixel) and set against the worn trunk accelerometer in that band.

| | 0.1-1 Hz | 1-3 Hz | 3-6 Hz |
|---|---:|---:|---:|
| Lucas-Kanade noise floor (m/s²) | 0.002 | 0.012 | 0.032 |
| CoWTracker2 noise floor (m/s²) | 0.002 | 0.012 | 0.031 |
| Worn trunk signal, walking (m/s²) | 1.24 | 1.40 | 0.91 |
| Worn trunk signal, 360° turn (m/s²) | 0.77 | 0.62 | 0.51 |
| Worn trunk signal, standing (m/s²) | 0.092 | 0.043 | 0.044 |
| Signal to noise, moving tasks | 347-1285 | 54-123 | 16-26 |
| Signal to noise, standing | 44 | 4.0 | 1.5 |

- Tracker noise does not limit any moving task: the signal is 16 to 123 times the noise at 1-6 Hz.
- In standing the tracks carry sway up to about 3 Hz. Above 3 Hz the signal is at the noise floor.
- CoWTracker2 gives no advantage over Lucas-Kanade on this measure.
- The bench is one rigid texture in pure translation. Clothing, re-seeding and occlusion add noise that it does
  not contain, so these floors are lower bounds.

[Table](t2_floor.csv) · [Code](t2_floor.py)

## 4. Standing: the quiet-stance term

**Why Stage A failed.** `05_simulation/build.py` computes the change of the accelerometer from the change of
position with the body model's orientation held fixed. For a body that leans as a rigid stick about the ankles,
a sensor at height h that moves horizontally by D reads `D'' - (g / h) D`. At 0.3 Hz the gravity term is 2.8
times the translation term for h = 1 m. The body model's lean carries noise as large as the whole sway signal.
Stage A's tracks had 0.59-0.74 weight in standing and still reached only 0.37, because they corrected the small
term and left the large one to the body model.

**The term.** It uses no task label and no worn data (`quiet.py`).

1. **Gate, from the body model of any video.** Quiet stance means: lumbar higher than 0.45 of body height above
   the lower foot, both feet and the lumbar slower than 0.05 m/s (1 Hz low-pass), for at least 10 s. The
   constants are physical choices fixed before scoring.
2. **Signal inside the gate.** The three trunk sensors take the inverted-pendulum signal of `lib/sway.py`
   (gravity and translation terms, no fitted gain) from the Lucas-Kanade displacement of that stretch, 0.1-6 Hz,
   averaged over the cameras that see it.
3. **Noise share from the cameras.** The cameras measure the same displacement, so their scatter about the mean
   estimates how much of the mean is measurement noise. Each frequency band is scaled by the square root of one
   minus that share. The median share at the lumbar is 0.25.
4. Gyroscope, limb sensors and everything outside the gate are unchanged.

**Where the gate opens.** In 77 of 79 standing clips, for a median 98% of the clip, and in none of the 961
clips of the other four tasks. The two standing clips it misses are shorter than 10 s.

**Result, 20 standing entries, 35 evaluation people, same clips.** Values are mean rank agreement, mean
ICC(A,1) and the number of entries at 0.75 or more.

| Method | Rank agreement | ICC | Entries ≥ 0.75 |
|---|---:|---:|---:|
| GVHMR | 0.310 | 0.205 | 0 |
| Stage A (first run) | 0.367 | 0.309 | 0 |
| Stage A + quiet-stance term, without the noise share | 0.564 | 0.313 | 0 |
| **Stage A + quiet-stance term** | **0.587** | **0.408** | **3** |
| Report's pipeline | 0.605 | 0.431 | 4 |
| Round two | 0.619 | 0.382 | 5 |

- Against Stage A: +0.221 [0.084, 0.361]. Against GVHMR: +0.277 [0.141, 0.401].
- Against the report's pipeline: −0.017 [−0.120, 0.077]. Against round two: −0.032 [−0.118, 0.053].
- The 26 moving-task entries are identical to Stage A, because the gate never opens there.
- Trunk waveform in standing at 1-3 Hz: 0.42 with amplitude ratio 1.02 (Stage A 0.13, report's pipeline 0.20
  with ratio 0.16). Below 1 Hz: 0.43 against 0.51 for the report's pipeline.

**Variants tried, all reported.** The term without the noise share was the first one scored (0.564). Four
variants followed on the same people: with the noise share (0.587), band limited to 2 Hz (0.561, ICC 0.406),
slow band from the long-range tracker (0.547), and that with the noise share (0.576). The noise share is kept
because it is the only one that uses a measured uncertainty, and it was chosen after seeing these numbers.

**Limits.** The gate fired only in standing recordings, so its behaviour in a long pause inside another movement
is untested. Eyes-open entries stay at 0.4-0.6 for every method. No standing entry is linked to frailty in this
cohort (worn sensors 0.14 on average).

[Entries](final_entries.csv) · [Groups](final_groups.csv) · [Paired contrasts](final_contrasts.csv) ·
[All variants](standing_groups.csv) · [Gate by task](gate_by_task.csv)

## 5. Gait variability: strides pooled across clips

T8 took the strides from the full worn recording. The open part was whether strides can be found on the clips.

**Step A, the study extractor on the clips.** Of the 2,648 reference strides that lie inside the clips it finds
64% from the worn sensors and 46% from the virtual sensors, and 13% and 34% of what it finds is not a reference
stride. A person's pooled stride-time SD then comes out near 130-150 ms against a true 45 ms.

**Step B, a detector for short clips** (`stride_peaks.py`). One event per cycle: the mid-swing peak of the
shank's angular velocity. Stride time is the interval between two successive peaks of the same shank. The same
code runs on worn and virtual sensors and uses no task label.

**Step C, pooling.** All strides of a person are pooled over the clips. Strides further than three scaled median
deviations from the person's median are dropped, then the SD is taken. At least 10 strides per side are needed.

| Stride-time SD | People | Agreement with worn, same clips and method (rank / ICC) | Relation to frailty (CFS) |
|---|---:|---:|---:|
| Worn, full recording (reference) | 40 | — | 0.635 [0.361, 0.810] |
| Worn, reference strides inside the clips | 32 | — | 0.576 [0.246, 0.801] |
| Virtual, study extractor, median of clip SDs (first run) | 26 | 0.560 / 0.465 | 0.063 [−0.316, 0.461] |
| Virtual, study extractor, pooled and trimmed | 19-21 | 0.681 / 0.363 | 0.449 [−0.012, 0.748] |
| **Virtual, mid-swing detector, pooled and trimmed** | **35** | **0.888 [0.797, 0.939] / 0.864 [0.764, 0.931]** | **0.449 [0.135, 0.718]** |
| Worn on the clips, mid-swing detector, pooled and trimmed | 35 | — | 0.435 [0.123, 0.689] |
| Virtual from HTD-Refine, same detector and pooling (789 walking clips) | 35 | 0.895 [0.805, 0.943] / 0.871 [0.772, 0.935] | 0.474 [0.154, 0.722] |

- The virtual sensors now measure this quantity as the worn sensors do on the same clips: rank agreement 0.89,
  ICC 0.86, amplitude ratio 0.99.
- Its relation to frailty rises from 0.06 to 0.45, with the interval above zero, and equals the worn sensors on
  the same clips (0.44).
- It does not reach the full recording (0.635). The remaining gap is in the detector and the clips, and is the
  same for worn and virtual sensors.
- The body model does not matter for this measure. On the 789 walking clips that have a refinement, GVHMR gives
  0.901 / 0.864 and a relation to frailty of 0.447, HTD-Refine 0.895 / 0.871 and 0.474, the worn sensors 0.451.

**Limits.** This is a second definition of stride-time variability, to be listed as a secondary feature. It
agrees with the extractor's full-recording SD at only 0.43-0.46, because a mid-swing-to-mid-swing interval
differs from a contact-to-contact interval by about 33 ms per stride even on the worn sensor. About 60-66% of the
detected strides are outside the extractor's straight-walking strides. A sharper event (the zero crossing that
ends the swing) was tried and was worse (0.21-0.28).

[Detection](strides_detection.csv) · [Agreement](strides_agreement.csv) · with HTD-Refine: [detection](all_strides_detection.csv),
[agreement](all_strides_agreement.csv) · [Code](stride_peaks.py), [scoring](strides_score.py)

## 6. The revised model

One model for every movement. It takes no task label and no worn data.

1. **Body.** GVHMR, then HTD-Refine on its output (rotations and positions).
2. **Quiet-stance term.** Where the body model shows sustained quiet stance, the trunk sensors' accelerometer
   comes from the tracked displacement through the inverted pendulum, with the cameras' noise share (section 4).
3. **Virtual IMUs.** WIMUSim on that body, nominal sensor placement.
4. **Gait variability.** Mid-swing stride detector on the virtual shank sensors, strides pooled over the clips
   (section 5). This is a feature definition, added beside the study extractor.

Removed from the first design: the weights fitted from track quality (step 3), the line-of-sight attenuation
(HTD-Refine brings that amplitude to 0.76 by itself), and the connected body (stage B).
Optional: tracks on top of the refined body, if the arms or the 3-6 Hz band matter.

**Result on all clips that could be refined** (969 evaluation clips, 35 people): 0.696 / 0.584 on the 48 main
entries (GVHMR 0.566 / 0.487, report's pipeline 0.677 / 0.577) and 0.692 / 0.579 on the 46 that round two has
(round two 0.677 / 0.567). At the trunk at 1-3 Hz: 0.65 (GVHMR 0.29, round two 0.57).

**If a clip cannot be refined** (31 clips here) the same model runs on plain GVHMR with tracks used
wherever they are supported. On all 1,000 evaluation clips that version reaches 0.654 / 0.569 on 46 entries
(GVHMR 0.535, report's pipeline 0.663, round two 0.670) and 0.51 at the trunk at 1-3 Hz.

**What it does not do.**
- It does not raise the moving-task features. They come from the body model's timing and rotation, and 14 of
  the 28 were already at 0.75 or more.
- Above 3 Hz the signals stay weak (0.21-0.30 at the trunk; round two 0.32).
- The quiet-stance switch has only ever opened in standing recordings.
- The extractor's own stride-time SD, regularity and the TUG phase durations are not improved.
- It does not change the relation to frailty (section 7).

**Next.**
1. Keep the raw GVHMR files in every future run. Regenerating them took 50 minutes here; HTD-Refine needs about
   25 s per clip alone on a GPU.
2. Freeze the model as described and test it on new participants.

## 7. Relation to frailty: revised model against the GVHMR baseline

**No difference on the main features.** For each entry the rank correlation with the Clinical Frailty Scale (CFS)
is computed for the virtual feature and for the worn feature on the same clips and people. The gap is the mean
absolute difference between the two; 0 means the worn relation is reproduced.

| | Entries | GVHMR | Revised model | Report's pipeline | Revised − GVHMR |
|---|---:|---:|---:|---:|---:|
| 969 clips, 35 people (HTD-Refine + quiet-stance term) | 48 | 0.110 | 0.123 | 0.138 | +0.013 [−0.061, 0.047] |
| Same, entries where the worn relation is at least 0.3 | 27 | 0.083 | 0.097 | 0.106 | +0.014 [−0.034, 0.038] |
| Same, moving-task entries | 28 | 0.105 | 0.102 | 0.106 | −0.003 [−0.054, 0.032] |
| 1,000 clips, 35 people (GVHMR-based version of the model) | 48 | 0.123 | 0.130 | 0.135 | +0.007 [−0.058, 0.043] |
| Same, entries where the worn relation is at least 0.3 | 26 | 0.089 | 0.087 | 0.105 | −0.002 [−0.027, 0.022] |

- GVHMR already reproduces the worn relations: across entries the virtual and worn correlations agree at
  0.93-0.94 for both, and at 0.97 on the entries with a worn relation.
- The features linked to frailty are timing and rotation measures of the moving tasks, and these are the same in
  every method. Examples (GVHMR / revised model / worn): TUG 180° turn duration 0.81 / 0.80 / 0.82, TUG mean
  turning speed −0.81 / −0.83 / −0.81, five-rise duration 0.59 / 0.59 / 0.59, cadence −0.35 / −0.34 / −0.36.
- Where the virtual relation is too weak, the revised model does not change it: gait speed −0.60 / −0.59 /
  −0.75, stride length −0.56 / −0.55 / −0.72, rising duration 0.22 / 0.25 / 0.56, TUG outward walk 0.43 / 0.41 /
  0.57.
- Single entries move both ways with HTD-Refine, each on 15-25 people. Closer to the worn relation: harmonic
  ratio (−0.16 to 0.26, worn 0.21) and gait acceleration RMS (−0.51 to −0.21, worn −0.07). Further from it: the
  extractor's stride-time SD (0.18 to −0.02, worn 0.29) and TUG return walk (0.36 to 0.55, worn 0.32).
- What the revised model improves (standing agreement, signals) has little relation to frailty in this cohort
  even with worn sensors: mean absolute correlation 0.23 over the standing entries.
- The virtual standing features relate to CFS more strongly than the worn ones (0.35 against 0.23). That is a
  relation the worn sensors do not show, so it is not counted as a gain.
- Against round two on 46 entries: −0.006 [−0.058, 0.039].

**One gain, from the stride method and not from the body model.** Stride-time variability with the mid-swing
detector and pooled strides relates to CFS at 0.45 [0.13, 0.71] on GVHMR signals and 0.47 [0.15, 0.72] on
HTD-Refine signals, against 0.06 with the extractor on clips (section 5). The worn sensors on the same clips
give 0.45.

All clips: [Summary](all_frailty.csv) · [paired differences](all_frailty_contrasts.csv) · [per entry](all_frailty_entries.csv) ·
[with round two](all_round2_frailty.csv) · GVHMR-based version: [summary](final_no_round2_frailty.csv),
[paired differences](final_no_round2_frailty_contrasts.csv) · First 222 clips: [summary](htd_frailty.csv)

## 8. Reproduce

```bash
source Claude_try/new_pipline/env.sh; export py gp        # from the repository root
# raw GVHMR files for the clips that kept only the final motion, then HTD-Refine on every clip
for i in 0 1 2 3; do CUDA_VISIBLE_DEVICES=$((i%2)) "$gp" 12_followup/gvhmr_raw.py $i 4 & done; wait
for i in 0 1; do CUDA_VISIBLE_DEVICES=$i "$gp" 12_followup/htd_all.py $i 2 & done; wait      # 262 clips with raw files
for i in 0 1; do CUDA_VISIBLE_DEVICES=$i "$gp" 12_followup/htd_rest.py $i 2 & done; wait     # the other clips
# first-run based sets (Stage A and uniform tracks with the quiet-stance term)
R=$PWD/05_simulation/recorder/private; B=$PWD/01b_body/private; D=$PWD/12_followup/private/sets
"$py" 12_followup/gate_audit.py
"$py" 12_followup/build_quiet.py stage_quiet_dn=$R/stage:dn uniform_quiet_dn=$R/uniform:dn
"$py" 12_followup/extract.py stage_quiet_dn=$D/stage_quiet_dn uniform_quiet_dn=$D/uniform_quiet_dn
# virtual sensors from the refined body, tracks, quiet-stance term, features, scores, waveforms, strides
bash 12_followup/after_htd.sh
# panels without HTD-Refine (all 1,000 evaluation clips) and the stride analysis of section 5
"$py" 12_followup/score.py final body,recorder_stage,recorder_uniform,body_quiet_dn,stage_quiet_dn,uniform_quiet_dn,rout,round2
"$gp" 12_followup/waves.py final recorder_stage=$R/stage recorder_uniform=$R/uniform \
      stage_quiet_dn=$D/stage_quiet_dn@$R/stage uniform_quiet_dn=$D/uniform_quiet_dn@$R/uniform
"$py" 12_followup/strides.py worn body rout "round2:$CLAUDE_TRY_PRIVATE/pred/a40v2_oe"
"$py" 12_followup/stride_peaks.py worn body "round2:$CLAUDE_TRY_PRIVATE/pred/a40v2_oe"
"$py" 12_followup/strides_score.py worn body round2 worn_peaks body_peaks round2_peaks
"$py" 12_followup/t2_floor.py
```

The `htd_*` tables are the first reading on 222 clips, made with the same commands under the panel name `htd`.

Participant-level signals, features, stride tables and the regenerated GVHMR files (2.7 GB) stay in
`12_followup/private/` and `01b_body/private/`. The tables beside this file hold aggregates only.
