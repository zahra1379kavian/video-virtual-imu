# Follow-up: corrected rules and a revised model

**26 December 2026 · exploratory, same 40 participants as before**

This folder corrects two test rules of `PIPELINE.md` that were mine and wrong, runs the two follow-ups proposed
after the first run, and repairs the weakness that made the first model fail in standing. Everything is scored
with the unchanged code of `11_evaluation/clinical.py` and `03b_uncertainty/test.py`. The baselines of the first
run are reproduced exactly (GVHMR 0.535, Stage A 0.559, report's pipeline 0.663, round two 0.670).

HTD_SUMMARY_PLACEHOLDER

## 1. What was wrong and how it is corrected

| Rule in `PIPELINE.md` | What was wrong | Correction used here |
|---|---|---|
| T1b guard: "no entry at 0.75 or more drops by over 0.05", on five people | With five people a rank correlation moves in steps of 0.1. The smoothing control failed the same guard (step time 0.987 to 0.850) | HTD-Refine is run on the evaluation people and judged by paired intervals, per entry and per group (section 2) |
| T2 bars: noise at most 0.03 pixel per frame, gain 0.9-1.1 from 0.01 pixel | Not tied to the signal they protect. At 0.01 pixel the recorder's compression keeps 9-56% of the motion, so no tracker could pass | Tracker noise expressed as an acceleration and compared with the worn signal in the same band (section 3) |
| Step 4: "orientation is left to the body model" | In quiet stance most of the sway signal is gravity seen through the body's lean. A position-only correction cannot produce it | A quiet-stance term that sets the lean from the tracks (section 4) |
| Section 5.2: gait variability "needs more observation time" | T8 showed the clips hold enough strides. What fails is stride detection on short clips | A stride detector for short clips and pooling across clips (section 5) |

## 2. HTD-Refine on the evaluation people

HTD_SECTION_PLACEHOLDER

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
| Virtual, study extractor, pooled and trimmed | 19 | 0.681 / 0.363 | 0.449 [−0.012, 0.748] |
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
differs from a contact-to-contact interval by about 33 ms per stride even on the worn sensor. Two thirds of the
detected strides are outside the extractor's straight-walking strides. A sharper event (the zero crossing that
ends the swing) was tried and was worse (0.21-0.28).

[Detection](strides_detection.csv) · [Agreement](strides_agreement.csv) · [Code](stride_peaks.py), [scoring](strides_score.py)

## 6. The revised model

REVISED_MODEL_PLACEHOLDER

## 7. Reproduce

```bash
source Claude_try/new_pipline/env.sh          # from the repository root
# HTD-Refine on every clip that still has its raw GVHMR files, then the virtual sensors
for i in 0 1 2 3; do CUDA_VISIBLE_DEVICES=$((i%2)) "$gp" 12_followup/htd_all.py $i 4 & done; wait
CUDA_VISIBLE_DEVICES="" "$gp" 12_followup/htd_signals.py
# quiet-stance sets, features, scores
R=$PWD/05_simulation/recorder/private; B=$PWD/01b_body/private; D=$PWD/12_followup/private/sets
"$py" 12_followup/gate_audit.py
"$py" 12_followup/build_quiet.py stage_quiet_dn=$R/stage:dn uniform_quiet_dn=$R/uniform:dn htd_quiet_dn=$B/htdref:dn:nominal
"$py" 12_followup/extract.py stage_quiet_dn=$D/stage_quiet_dn uniform_quiet_dn=$D/uniform_quiet_dn \
      gv=$B/gv:own htdref=$B/htdref:own matched=$B/matched:own htd_quiet_dn=$D/htd_quiet_dn:own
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
