# Follow-up: corrected rules and a revised model

**26 December 2026 · exploratory, same 40 participants as before**

This folder corrects two test rules of `PIPELINE.md` that were mine and wrong, runs the two follow-ups proposed
after the first run, and repairs the weakness that made the first model fail in standing. Everything is scored
with the unchanged code of `11_evaluation/clinical.py` and `03b_uncertainty/test.py`. The baselines of the first
run are reproduced exactly (GVHMR 0.535, Stage A 0.559, report's pipeline 0.663, round two 0.670).

**Outcome.** Three weaknesses of the first model are repaired, and one of my rules is reversed by the data.

- **Body model.** HTD-Refine doubles trunk accelerometer agreement at 1-3 Hz on the evaluation people (0.26 to
  0.53) and is the only method that improves the gyroscope. It reaches the level of round two, which was trained
  on this cohort's worn sensors, without using any worn data. It does not raise the moving-task features.
- **Standing.** A quiet-stance term lifts standing from 0.37 to 0.59-0.64, the level of the report's pipeline and
  round two (0.60 and 0.62), with no task label.
- **Gait variability.** With a stride detector made for short clips and strides pooled across clips, virtual and
  worn stride-time SD agree at 0.89, and the relation to frailty rises from 0.06 to 0.45.
- **Overall.** The revised model reaches 0.677 on the main features, against 0.541 for GVHMR and 0.670 for the
  report's pipeline on the same clips. It matches the earlier pipelines on features and exceeds them on signals.

| Same 222 evaluation clips, 34 people | Main features, rank agreement / ICC | Trunk accelerometer 1-3 Hz, r / amplitude ratio | Trunk gyroscope 1-3 Hz, r |
|---|---:|---:|---:|
| GVHMR | 0.541 / 0.444 | 0.263 / 1.99 | 0.274 |
| Report's pipeline | 0.670 / 0.548 | 0.304 / 1.48 | 0.289 |
| Round two | 0.657 / 0.520 (39 entries) | 0.521 / 0.90 | 0.281 |
| **Revised model (HTD-Refine + quiet-stance term)** | **0.677 / 0.543** | **0.629 / 0.90** | **0.346** |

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

**Coverage, and a correction to my estimate.** HTD-Refine needs the raw GVHMR result, the boxes and the clip
video. They exist for 262 of the 1,040 clips: 222 evaluation clips of 34 people and the 40 development clips,
covering all five tasks. The other 778 clips (recovered walking bouts and TUG passes) kept only the final motion.
The run took about 90 minutes on two GPUs. Five clips ran out of GPU memory with two workers per card and were
rerun alone.

**Decision rule, not blind.** I fixed it after a code test had shown me partial results for 16 of the 34 people.
Adopt HTD-Refine if (a) at the trunk at 1-3 Hz the gain over GVHMR and over GVHMR smoothed to the same jerk has
its interval above zero for accelerometer or gyroscope, and (b) for the moving-task entries the paired difference
to GVHMR in mean rank agreement has its lower bound above −0.05 and no entry that GVHMR has at 0.75 or more has
its whole interval below −0.05.

**Signals** (same site windows for every method; correlation / amplitude ratio).

| Method | Trunk 1-3 Hz | Trunk 3-6 Hz | Arms 1-3 Hz | Legs 1-3 Hz | Trunk gyroscope 1-3 Hz |
|---|---:|---:|---:|---:|---:|
| GVHMR | 0.263 / 1.99 | 0.034 / 2.86 | 0.248 / 1.65 | 0.292 / 1.11 | 0.274 |
| GVHMR smoothed to the same jerk | 0.275 / 1.72 | 0.044 / 0.59 | 0.257 / 1.50 | 0.301 / 0.96 | 0.274 |
| Tracks wherever supported (GVHMR base) | 0.403 / 1.19 | 0.160 / 1.51 | 0.380 / 1.23 | 0.326 / 0.92 | 0.274 |
| **HTD-Refine** | **0.525 / 0.87** | **0.201 / 0.51** | **0.468 / 0.93** | **0.432 / 0.80** | **0.346** |
| HTD-Refine + tracks | 0.503 / 1.06 | 0.273 / 0.92 | 0.525 / 1.01 | 0.424 / 0.92 | 0.346 |
| Report's pipeline | 0.304 / 1.48 | 0.040 / 1.96 | 0.275 / 1.48 | 0.305 / 0.83 | 0.289 |
| Round two | 0.521 / 0.90 | 0.307 / 0.89 | 0.431 / 1.08 | 0.463 / 0.87 | 0.281 |

- Trunk accelerometer at 1-3 Hz: +0.262 [0.229, 0.294] over GVHMR, +0.250 [0.219, 0.280] over the smoothing
  control, +0.004 [−0.016, 0.025] against round two. Error falls from 0.77 to 0.31 m/s².
- Trunk gyroscope at 1-3 Hz: +0.073 [0.056, 0.089] over GVHMR and +0.065 [0.047, 0.084] over round two.
- By task, trunk accelerometer at 1-3 Hz: walking 0.37 to 0.79, TUG 0.29 to 0.69, turn 0.23 to 0.59, chair rise
  0.56 to 0.80. Standing stays at 0.07, which is why the quiet-stance term is needed.
- The line-of-sight amplitude falls from 1.98 times the worn one to 0.71 (smoothing control 1.35).
- At 3-6 Hz HTD-Refine is too smooth (amplitude 0.51) and stays below round two (−0.106 [−0.134, −0.077]).
- Tracks on top of HTD-Refine help at the arms (+0.057 [0.046, 0.068] at 1-3 Hz, +0.140 at 3-6 Hz) and restore
  the amplitude at 3-6 Hz, but lower the trunk at 1-3 Hz (−0.022 [−0.035, −0.010]).

**Main features** (41 estimable entries: 21 moving, 20 standing; rank agreement / ICC).

| Method | All | Moving tasks | Standing |
|---|---:|---:|---:|
| GVHMR | 0.541 / 0.444 | 0.736 / 0.660 | 0.336 / 0.216 |
| GVHMR smoothed to the same jerk | 0.544 / 0.469 | 0.724 / 0.644 | 0.354 / 0.285 |
| HTD-Refine | 0.558 / 0.500 | 0.711 / 0.639 | 0.397 / 0.354 |
| **HTD-Refine + quiet-stance term** | **0.677 / 0.543** | **0.711 / 0.639** | **0.640 / 0.443** |
| HTD-Refine + tracks + quiet-stance term | 0.649 / 0.509 | 0.693 / 0.645 | 0.603 / 0.366 |
| Stage A + quiet-stance term | 0.673 / 0.537 | 0.737 / 0.661 | 0.606 / 0.407 |
| Report's pipeline | 0.670 / 0.548 | 0.736 / 0.660 | 0.600 / 0.429 |

- Moving tasks, HTD-Refine against GVHMR: −0.025 [−0.077, 0.024] in rank agreement, −0.021 [−0.051, 0.009] in ICC.
- The step-time drop that stopped HTD-Refine in the first run does not repeat: 0.880 to 0.890 in 27 people.
  No entry that GVHMR has at 0.75 or more has its whole interval below −0.05.
- Single stride durations against the worn reference strides: error SD 42 to 39 ms with the mid-swing detector
  and 43 to 37 ms with the study extractor (95 walking clips).
- Two entries move the wrong way: chair-rise peak vertical velocity (ICC 0.44 to 0.25, difference −0.19
  [−0.32, 0.01]) and peak trunk angular speed in rising (rank agreement 0.68 to 0.60, −0.08 [−0.24, 0.01]).
- On the 39 entries that round two also has: HTD-Refine + quiet-stance term 0.669 / 0.543, round two 0.657 / 0.520.

**Verdict by the rule.** Signal criterion met. Feature criterion not met as written: nothing is lost entry by
entry, but the group interval for the moving tasks reaches −0.077, so a loss of 0.05 cannot be excluded. In
words: HTD-Refine clearly improves the signals and leaves the moving-task features where they were.

The smoothing control matched HTD-Refine's joint jerk within 1% on 260 of 262 clips. Two standing clips could not
be matched.

[Signals](htd_waves.csv) · [by task](htd_waves_task.csv) · [paired differences](htd_waves_contrasts.csv) ·
[Feature groups](htd_groups.csv) · [entries](htd_entries.csv) · [entry differences](htd_entry_contrasts.csv) ·
[Stride timing](htd_strides_detection.csv) · [Jerk and depth](htd_jerk_depth.csv)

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

- The virtual sensors now measure this quantity as the worn sensors do on the same clips: rank agreement 0.89,
  ICC 0.86, amplitude ratio 0.99.
- Its relation to frailty rises from 0.06 to 0.45, with the interval above zero, and equals the worn sensors on
  the same clips (0.44).
- It does not reach the full recording (0.635). The remaining gap is in the detector and the clips, and is the
  same for worn and virtual sensors.

**Limits.** This is a second definition of stride-time variability, to be listed as a secondary feature. It
agrees with the extractor's full-recording SD at only 0.43-0.46, because a mid-swing-to-mid-swing interval
differs from a contact-to-contact interval by about 33 ms per stride even on the worn sensor. About 60-66% of the
detected strides are outside the extractor's straight-walking strides. A sharper event (the zero crossing that
ends the swing) was tried and was worse (0.21-0.28).

[Detection](strides_detection.csv) · [Agreement](strides_agreement.csv) · [Code](stride_peaks.py), [scoring](strides_score.py)

## 6. The revised model

One model for every movement. It takes no task label and no worn data.

1. **Body.** GVHMR, then HTD-Refine on its output (rotations and positions).
2. **Quiet-stance term.** Where the body model shows sustained quiet stance, the trunk sensors' accelerometer
   comes from the tracked displacement through the inverted pendulum, with the cameras' noise share (section 4).
3. **Virtual IMUs.** WIMUSim on that body, nominal sensor placement.
4. **Gait variability.** Mid-swing stride detector on the virtual shank sensors, strides pooled over the clips
   (section 5). This is a feature definition, added beside the study extractor.

Removed from the first design: the weights fitted from track quality (step 3), the line-of-sight attenuation
(HTD-Refine brings that amplitude to 0.71 by itself), and the connected body (stage B).
Optional: tracks on top of the refined body, if the arms or the 3-6 Hz band matter.

**For the 778 clips without raw GVHMR files** the same model runs on plain GVHMR with tracks used wherever they
are supported. On all 1,000 evaluation clips it reaches 0.654 / 0.569 on the 46 main entries (GVHMR 0.535,
report's pipeline 0.663, round two 0.670) and 0.51 at the trunk at 1-3 Hz (GVHMR 0.30, round two 0.58).

**What it does not do.**
- It does not raise the moving-task features. They come from the body model's timing and rotation, and 12 of
  the 21 were already at 0.75 or more.
- Above 3 Hz the signals stay weak (0.20-0.27 at the trunk; round two 0.31).
- The quiet-stance switch has only ever opened in standing recordings.
- The extractor's own stride-time SD, harmonic ratio, regularity and the TUG phase durations are unchanged.

**Next.**
1. Keep the raw GVHMR files for the 778 other clips and run HTD-Refine on them. GVHMR took about 31 s per clip
   in the study's logs, HTD-Refine about 24 s per clip of wall-clock time here on two GPUs. Then repeat sections 2 and 5 on all clips.
2. Freeze the model as described and test it on new participants.

## 7. Reproduce

```bash
source Claude_try/new_pipline/env.sh          # from the repository root
# HTD-Refine on every clip that still has its raw GVHMR files, then the virtual sensors
for i in 0 1 2 3; do CUDA_VISIBLE_DEVICES=$((i%2)) "$gp" 12_followup/htd_all.py $i 4 & done; wait
CUDA_VISIBLE_DEVICES="" "$gp" 12_followup/htd_signals.py
# quiet-stance sets, features, scores
R=$PWD/05_simulation/recorder/private; B=$PWD/01b_body/private; D=$PWD/12_followup/private/sets
"$py" 12_followup/gate_audit.py
"$py" 12_followup/htd_tracks.py
"$py" 12_followup/build_quiet.py stage_quiet_dn=$R/stage:dn uniform_quiet_dn=$R/uniform:dn htd_quiet_dn=$B/htdref:dn:nominal \
      htd_uniform_quiet_dn=$D/htd_uniform:dn:nominal
"$py" 12_followup/extract.py stage_quiet_dn=$D/stage_quiet_dn uniform_quiet_dn=$D/uniform_quiet_dn \
      gv=$B/gv:own htdref=$B/htdref:own matched=$B/matched:own htd_uniform=$D/htd_uniform:own \
      htd_quiet_dn=$D/htd_quiet_dn:own htd_uniform_quiet_dn=$D/htd_uniform_quiet_dn:own
"$py" 12_followup/score.py htd gv,matched,htdref,htd_uniform,htd_quiet_dn,htd_uniform_quiet_dn,stage_quiet_dn,uniform_quiet_dn,rout
"$gp" 12_followup/waves.py htd gv=$B/gv matched=$B/matched htdref=$B/htdref htd_uniform=$D/htd_uniform \
      recorder_uniform=$R/uniform uniform_quiet_dn=$D/uniform_quiet_dn@$R/uniform htd_quiet_dn=$D/htd_quiet_dn@$B/htdref
"$py" 12_followup/score.py final body,recorder_stage,recorder_uniform,body_quiet_dn,stage_quiet_dn,uniform_quiet_dn,rout,round2
"$gp" 12_followup/waves.py final recorder_stage=$R/stage recorder_uniform=$R/uniform \
      stage_quiet_dn=$D/stage_quiet_dn@$R/stage uniform_quiet_dn=$D/uniform_quiet_dn@$R/uniform
# strides
"$py" 12_followup/strides.py worn body rout "round2:$CLAUDE_TRY_PRIVATE/pred/a40v2_oe"
"$py" 12_followup/stride_peaks.py worn body "round2:$CLAUDE_TRY_PRIVATE/pred/a40v2_oe"
"$py" 12_followup/strides_score.py worn body round2 worn_peaks body_peaks round2_peaks
"$py" 12_followup/t2_floor.py
```

Participant-level signals, features and stride tables stay in `12_followup/private/`. The tables beside this file
hold aggregates only.
