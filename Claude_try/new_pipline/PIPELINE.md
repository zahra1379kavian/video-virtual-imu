# New pipeline: point tracks constrain the 3D body model

Written 25 Dec 2026. Status: design. Nothing in sections 3 to 5 has been built yet; section 2 lists what has been
measured. All measurements so far are exploratory, because every participant has already been used.

## 1. Aim and requirements

**Research question.** Can virtual IMUs reconstructed from video reproduce the wearable-sensor measures that the
literature links to fall risk and frailty in older adults?

**Requirements.**

1. One pipeline for any movement. No task label is used anywhere, and no rule of the form "tracks for task A, body
   model for task B". The five tasks are used to show that the pipeline generalises.
2. Point tracks improve the 3D body model; the virtual IMU is then simulated from the improved body.
3. Success is judged on the main features (`Claude_try/literature_features/`, 54 entries from the literature), by
   agreement with the worn sensors and by the relation to frailty.
4. Every output axis is traceable: measured by tracks, taken from the body model, or attenuated because nothing
   observes it.

**Terms.** *Body model*: GVHMR, a network that returns the 3D posture and path of the body from one camera.
*Tracks*: image positions of points on the body followed from frame to frame. *Line of sight*: the direction from a
camera to the person; motion along it does not move the image. *Image plane*: the two directions a camera does see.
*Agreement*: rank correlation across people between a virtual feature and the same worn-sensor feature.

## 2. What the evidence says

### 2.1 Strengths and weaknesses of the two sources

| Property | Body model | Tracks | Evidence |
|---|---|---|---|
| Posture, orientation, slow motion | Strong: timing, turning and duration features agree at 0.9 or more | Not a source | Experiment 24 guard, same-clips table |
| Gyroscope | Good below 1 Hz; 0.09-0.10 at 3-6 Hz | Three-axis 0.14-0.27 at 3-6 Hz; worse than the body model below 3 Hz | Experiment 23 |
| Fast image-plane translation, trunk and arms | Mostly noise above about 1.5 Hz | Trunk accelerometer 0.43 to 0.66 at 1-3 Hz and 0.15 to 0.56 at 3-6 Hz | Experiments 13, 23 |
| Fast translation along the line of sight | 4 to 6 times too large above 1 Hz | Not observed by one camera (0.09) | Experiments 14, 23 |
| Standing sway | Slow drift as large as the sway itself (agreement 0.41) | 0.59-0.64, the same for two different trackers | Experiment 24, same-clips table |
| Legs and feet | Better than tracks in walking and turning | Hurt in walking (feet 0.53 to 0.46) and turning (legs 0.24 to 0.15); help in chair rise (legs 0.33 to 0.46 at 1-3 Hz) | Experiment 13b |
| Noise floor | Not measured as a position noise; its acceleration is mostly noise above about 1.5 Hz at trunk and arms | 0.014 pixel per frame on trunk patches (0.03 mm) | Experiments 12, 13; 25 Dec noise check |

The last two rows are why neither "always tracks" nor a rule by task is right: at the same body site, tracks help or
hurt depending on how that part moves at that moment.

### 2.2 Baseline on the main features (worn and virtual taken from the same clips)

Table: `Claude_try/literature_features/feature_status_same_clips.csv`. 48 of the 54 entries can be computed.

| Signal set | Agreement 0.75 or more | 0.5 to 0.75 | Below 0.5 |
|---|---|---|---|
| Body model alone | 19 | 14 | 15 |
| Report's pipeline (router) | 25 | 15 | 8 |

- In the moving tasks the two sets are identical (the router always picks the body model): 19 of 28 entries at 0.75
  or more.
- In standing the body model reaches 0.41 on average and the report's pipeline 0.64.
- Lowest entries on the same clips: harmonic ratio 0.22, TUG chair-rise duration 0.47, turn step count in the TUG
  0.45, TUG return-walk duration 0.51, rising peak trunk angular speed 0.53, gait acceleration RMS 0.58.

### 2.3 Like for like matters

An earlier table (`feature_status.csv`) compared virtual features from the video clips with worn features from the
whole recording. In walking the video holds about 22 passes of 6 s per person; the worn sensor holds the full
6-minute walk. On the same clips the picture changes:

| Feature | Agreement, whole recording | Agreement, same clips | Worn vs frailty, whole recording | Worn vs frailty, same clips |
|---|---|---|---|---|
| Stride-time SD | 0.19 | 0.75 | 0.63 | -0.05 |
| Gait speed | 0.68 | 0.87 | -0.76 | -0.83 |
| Step-time SD | 0.66 | 0.75 | 0.59 | 0.49 |
| Gait acceleration RMS | 0.64 | 0.58 | -0.62 | -0.26 |
| TUG 180-degree turn duration | 0.44 | 0.88 | 0.55 | 0.83 |

So stride-time variability is reconstructed well on the windows the cameras see, but on those short windows it no
longer relates to frailty even when measured by the worn sensor. That is a coverage limit, not a reconstruction
error. Step-time variability does survive short windows (virtual against frailty 0.51, worn 0.49).

**Rule from here on:** every comparison is made on the same clips first. The whole-recording comparison is reported
second, as the gap that only more coverage can close.

## 3. The model

One body, two kinds of measurement, combined by how certain each one is.

```
all cameras ─┬─> body model per camera ──────┐
             │                               ├─> uncertainty ─> one refinement ─> refined body ─> WIMUSim ─> 15 IMUs
             └─> tracks on every segment ────┘      (step 3)       (step 4)                        (step 5)
```

### Step 0. Inputs

- Video from every camera that sees the person (five in this study). Use the original recorder files for tracking,
  not the re-encoded copies.
- Camera clocks aligned with each other from the video itself (section 4.2).
- A camera model for each view (section 4.3).

### Step 1. Body model

- GVHMR on each camera gives, per frame, the joint rotations, the pelvis path and the body shape.
- It is the starting estimate for everything and the final word on orientation.
- Today it is run on one camera per clip. The multi-camera steps need it on every camera.

**Choice of body model (checked 25 Dec 2026 on the papers' own tables).** GVHMR stays as the base.

| Candidate | What it is | Why it does or does not fit this study |
|---|---|---|
| GVHMR | Offline, uses the whole clip; strongest of the compared models with static cameras | Fixed cameras and offline processing are exactly this study's setting |
| HTD-Refine (CVPR 2026) | Not a replacement: a refinement run on top of GVHMR that matches predicted joint velocities and accelerations | Worth testing. Static-camera benchmark (RICH): acceleration error 6.8 to 4.8 m/s^2, jitter 13.0 to 3.6. Its optimisation has the same form as step 4 |
| Human3R (2025) | Online, several people, scene and camera in one pass | Not suitable. Static cameras: position error 184.9 against 126.3 mm for GVHMR; acceleration error 143 against 10 m/s^2; its state is reset every 100 frames |
| OnlineHMR (2026) | Causal (no future frames) version of TRAM for streaming | Not needed. Less accurate than GVHMR in camera space (43.7 against 37.0 mm on 3DPW) and less smooth than offline TRAM |

Cautions for HTD-Refine: its benchmarks are 30 frames/s recordings of young, healthy people; no test on fast or
very small motion was found, and lower jitter can also come from smoothing; its velocity predictor is trained on
BEDLAM, RICH and H36M; release of code and weights was not confirmed. No benchmark measures what an IMU needs in
older adults, so the choice is made by test T1b on this study's own data.

### Step 2. Tracks tied to the body

- Many points on each of the body segments are tracked in each camera.
- The body-model mesh, rendered into the image, tells which segment each point lies on. No task or movement label
  is involved.
- For each segment, camera and frame, the points are reduced to one robust estimate of the segment's image position
  (and its rotation in the image), with a residual that says how well the points moved together.
- Tracker: the refinement needs positions that do not drift over a 30 s clip and steps that are precise to a few
  hundredths of a pixel. CoWTracker2 is the first candidate for the drift-free part. A Lucas-Kanade refinement on
  the full-resolution frames is added only if test T2 shows that its noise is too high. In standing, Lucas-Kanade
  and AllTracker already gave the same feature agreement, so choose AllTracker which is newer.

### Step 3. An uncertainty for every measurement

This step replaces the router. It uses only quantities available in any video.

- **Tracks.** Uncertainty grows with the residual of the segment fit, with low tracker confidence, with image speed
  (blur and large jumps), and when few points of the segment are visible.
- **Body model.** Uncertainty depends on direction and frequency: small for slow motion and orientation, larger for
  fast motion in the image plane, largest for fast motion along the line of sight.
- The functions that turn these quantities into uncertainties are fitted once on the five development people
  (where worn sensors show the true error) and then frozen. They never see the task.
- Expected behaviour, without any rule: a still or slowly moving part with a clean track is taken from the tracks;
  a fast-swinging leg with a poor track falls back to the body model; a stance foot, which does not move in any
  camera, is held still.

### Step 4. One refinement

For each segment `s` a correction `d_s(t)` is added to the body model's position `x_s(t)`. The corrections minimise

```
E =  sum over cameras c, segments s, frames t of   w_track(c,s,t) * | P_c (x_s + d_s) - u_cs |^2      (follow the tracks)
   + sum over segments s of                        d_s' W_body d_s                                    (stay near the body model)
   + sum over joints of                            (change in segment length)^2                      (keep the body connected)
```

- `u_cs` is the tracked image position of segment `s` in camera `c`, `P_c` the camera's projection.
- `w_track` and `W_body` are the inverse uncertainties of step 3; `W_body` is defined per direction and frequency.
- With one camera, nothing in `E` supports fast motion along the line of sight, so the prior pulls it towards zero:
  it is attenuated, not guessed. With several cameras, one camera's line of sight lies partly in another's image
  plane, and the same equation recovers it.
- Joint rotations, and therefore orientation and the gyroscope, are not changed.

Two stages of the same idea:

- **Stage A (first).** Each sensor site separately, without the joint term: a frequency-weighted combination of
  body model and tracks. Experiment 24 was the special case with a fixed 1 Hz split and trunk sites only.
- **Stage B (only if stage A passes).** The full problem on the connected body inside WIMUSim, which is
  differentiable: tracks act as a second simulated sensor that the body's motion must reproduce.

### Step 5. Virtual IMUs

- WIMUSim simulates the 15 sensors from the refined body (body, motion, sensor placement, hardware).
- The sensor placement on each segment is the calibration already used in round two.
- Each output axis carries a flag: measured by tracks, body model, or attenuated.

### What is deliberately left out

| Left out | Reason |
|---|---|
| Router or any task rule | Requirement 1; the same site flips with how it moves (section 2.1) |
| Gyroscope from track rotation | 0.14-0.27 at 3-6 Hz against a bar of 0.5, and worse than the body model below 3 Hz |
| 3D point tracker for depth | Depth comes from a single-camera depth network; a trunk acceleration of 1 m/s^2 at 2 Hz is a 6 mm movement, so about 1 mm at several metres is needed |
| Learned video-to-IMU network | 40 people; a regression reached 0.66 on an axis the camera measures at 0.09 by exploiting how regular gait is |
| An own tracker or body model | No ground-truth tracks; published trackers needed synthetic pre-training plus large real-video sets |

## 4. Using the five cameras

### 4.1 What they offer

| Use | Expected value | Evidence |
|---|---|---|
| Coverage: longer continuous observation | Highest. The features that lose their meaning on short windows need it (section 2.3) | Same-clips table; untested how much the five views add |
| Line-of-sight motion of one camera seen by another | Real but noisy at the trunk in walking | Walking-direction trunk acceleration 0.50 against 0.40 at 1-3 Hz and 0.36 against 0.08 at 3-6 Hz; correct scale (gain 1.07); error about twice the signal; adds at most +0.09 to the three-axis trunk score |
| Forward-backward sway in standing | Likely useful: three views spanning about 50 degrees in 84% of standing clips | Report's pipeline, which already uses the views, reaches 0.80 on forward-backward RMS against 0.32 for the body model |
| Far-side limbs | Useful for arms in turning | Far-side forearm error 2.0 against 2.8-3.0 (normalised), experiment of 23 Dec |
| Overall path and gait speed | Small room left | Gait speed already 0.87 on the same clips |

### 4.2 Clocks

- Each camera has its own clock; offsets reach about 2 s.
- They are aligned from the video: vertical velocity of three trunk patches, 0.7-6 Hz.
- A blind offset is kept only if its correlation peak clears every other peak by 0.15 (0.05 in walking). On 146 test
  cameras this kept 59, all correct.
- Usable today: 3,322 views of 961 moving-task clips. In walking the trunk is seen by two or more usable cameras in
  62% of samples.

### 4.3 Geometry

- In walking the body camera looks along the walkway. The second camera (mostly ch1, sometimes ch2) is about 138
  degrees away, so it looks back along the walkway about 40 degrees off the walking line and sees roughly two
  thirds of the walking-direction motion in its image. No camera looks straight across the walkway.
- The present rig estimate uses assumed lens values and has errors of 3-7 pixels. For velocities and accelerations
  a local camera fitted to the body model's own 3D layout is enough (used in experiment 23). For positions in the
  room (stitching, overall path) a proper one-time calibration of the five cameras is needed.

### 4.4 What has to be added

1. GVHMR on every camera (about five times the present compute).
2. One body in the room: the cameras' body estimates merged, weighted by their uncertainties.
3. Hand-over between cameras so that a walk seen by different cameras in turn becomes one continuous record.

## 5. What to expect, and what the remaining features need

### 5.1 Expected from the model (from measured results)

- Standing: from 0.41 towards 0.6 and above on the 20 entries.
- Chair-rise peak vertical velocity: absolute agreement (ICC) from 0.42 to about 0.68; relation to frailty from
  -0.38 towards the worn value of -0.56.
- Trunk and arm signals at 1-6 Hz better in every task.
- The entries already at 0.75 or more stay where they are.

### 5.2 Not expected from the model, and what each needs

| Features | What limits them | What is needed |
|---|---|---|
| Stride-time variability, gait acceleration RMS, harmonic ratio as clinical measures | On the short windows the cameras see, even the worn sensor loses the relation to frailty | More continuous steady walking in view: all five cameras stitched, or a longer straight path in the cameras' field. The literature reports that variability needs far more strides than mean measures (Hollman et al. 2010: under 20 strides for speed and cadence, hundreds for the variability of stride velocity; seen in a search summary only) |
| Step and stride regularity | The extractor asks for five cycles in one window; a 6 s pass does not hold them | The same coverage; or a definition that pools passes, applied to worn and virtual alike |
| Harmonic ratio along the walking direction | That axis is the line of sight; the feature uses stride harmonics up to about 18.5 Hz, above the 15 Hz limit of 30 frames per second | A second camera for the axis; a higher frame rate for the upper harmonics; or a band-limited variant reported as secondary |
| TUG chair-rise and return-walk durations, turn step count in the TUG | Phase boundaries and step counting on short events (0.45-0.51) | Not yet diagnosed: check the phase detection on virtual signals before any modelling |
| Chair-rise power, TUG total time | The extractor does not return them (power: one person even for worn sensors) | Extractor repair |

### 5.3 Can training on public walking data close these gaps?

Not the coverage gap. What is missing is observation time, not model skill: the worn sensor itself, cut to the
video windows, loses the feature (section 2.3). A model trained elsewhere can only predict the long-walk value from
what the clips show, and that is a prediction, not a measurement.

- In this cohort such a prediction would mostly restate two features the pipeline already measures. The whole-walk
  worn stride-time SD is tracked by the virtual step-time SD on the clips at 0.66 and by virtual gait speed at
  -0.63. Once those two are accounted for, its remaining relation to frailty is 0.19 (39 people; not
  distinguishable from zero).
- Public motion data under-represent older adults. Yu, Wang and Zheng (arXiv 2511.11713, 2025) surveyed 41 public
  motion-capture walking datasets: eight include older adults (121 people), and the general-purpose sets that give
  ages include none. "Old-style" walking performed by young actors showed about 30% of the speed variability of
  the young group, the opposite of real ageing. A model trained on such data would pull a frail person's gait
  towards regular gait, which is the wrong direction for variability features.
- No public set with raw video, worn sensors, older adults and long walks was found: Toronto Older Adults Gait
  Archive 14 people; MoVi 90 people with video, motion capture and IMUs (ages not checked); WearGait-PD 100
  patients and 85 age-matched controls with wearables and a walkway, video used for annotation (search summary
  only, release of the video not confirmed).

Public data does help in two places:

1. **How much walking must the cameras see?** A large worn-sensor set with long walks can be cut into video-like
   windows to find the stride count at which each feature keeps its clinical relation. This is test T8 with more
   people and needs no video.
2. **Fitting and checking the pipeline outside this cohort.** The frozen settings of step 3 can be fitted on an
   external set with video and worn sensors (MoVi is the candidate), so that the 40 participants are only tested,
   and the whole pipeline can be validated there.

## 6. Tests and experiments

Order matters: each test decides whether the next one is worth running. Every pass bar is relative to a baseline on
the same people and metric, and every test reports correlation and amplitude together. The bars are proposals to be
fixed in the script before each test is scored.

| Test | Question | Method | Pass | If it fails |
|---|---|---|---|---|
| T0 Scoring | Can any new signal set be scored on the same clips? | Run the extractor per clip for new sets (`lib/features.py extract`), then the same-clips table | Body model reproduces section 2.2 | Fix before anything else |
| T1 Coverage map | How much continuous steady walking do the five cameras see, per person? | For every camera, the time the whole body is visible over the full recording; strides per uninterrupted stretch | Reported, no bar | Decides whether the features of 5.2 are reachable with this rig |
| T1b Body-model bench | Does HTD-Refine on top of GVHMR give a better starting body? | Five development people, same clips; gyroscope and accelerometer by band, amplitude along the line of sight, main features; comparators: GVHMR, and GVHMR smoothed to the same jitter (to separate measurement from smoothing) | Better than both comparators with the interval above zero on accelerometer or gyroscope at 1-6 Hz; no entry at 0.75 or more drops by over 0.05 | Keep plain GVHMR |
| T2 Tracker bench | Which tracker meets step 2? | Insert known sub-pixel motion (0.01-1 pixel, 0.1-6 Hz) and limb-speed motion into the study's own frames, re-encode like the recorder; measure noise, gain and drift for Lucas-Kanade, AllTracker, CoTracker3, CoWTracker2 | Noise at most 0.03 pixel per frame, gain 0.9-1.1, no drift over 30 s | Add the Lucas-Kanade refinement |
| T3 Uncertainty (core) | Does a label-free uncertainty predict where tracks beat the body model? | Fit step 3 on four tasks, score the fifth, for each of the five tasks; existing tracks; accelerometer by body region and band | Held-out task: at least as good as the better of body model and uniform tracks minus 0.02 in every region; better than the body model at trunk and arms with the interval above zero | No general model of this kind on this rig; report it as the answer to question 3 |
| T4 Stage A on features | Does stage A move the main features? | All sites, all tasks, one setting; same-clips table; comparators: body model, attenuation-only control, uniform tracks, report's pipeline | Standing above the body model (0.41) with the interval above zero and not below the report's pipeline (0.64) by more than 0.05; chair-rise ICC above 0.43 with the interval above zero; no entry at 0.75 or more drops by over 0.05 | Stage B is not justified |
| T5 Orientation guard | Is the gyroscope untouched? | Gyroscope and turning features before and after | No change beyond 0.02 | Remove the offending term |
| T6 Cameras: clocks and geometry | Are five views usable together? | One-time calibration; clock check as in 4.2; body models of two cameras compared in the room | Offsets within 10 ms on the checked cameras; joint positions of two cameras agree within 5 cm | Use the multi-camera term for velocities only |
| T7 Cameras: gain | What do extra views add? | Stage A with one camera against all cameras, same stretches; walking-direction trunk acceleration, forward-backward sway, far-side arms | Above the one-camera result with the interval above zero; trunk baseline to beat: 0.50 at 1-3 Hz | Keep extra cameras for coverage only |
| T8 Stitching | Do longer records restore the long-walk features? | First with worn sensors alone, cut to the windows that stitching would cover | Worn stride-time SD on those windows relates to frailty at 0.5 or more | These features need a different recording set-up; state it |
| T9 Stage B | Does the connected body add to stage A? | Refinement inside WIMUSim on the development people, then all | Better than stage A on the main features or at the limbs, interval above zero | Keep stage A |
| T10 Extractor | Why are power, regularity and TUG total time missing, and are the TUG phases detected correctly? | Inspect the extractor on worn and virtual signals of the same clips | Features returned for at least 30 people | List as not available |
| T11 Final evaluation | Does the pipeline answer the research question? | Main features, same clips and whole recording; agreement, ICC, relation to frailty; comparators: body model, calibration only, report's pipeline, round two | Stated per feature family in advance, from the results of T3-T9 | Report as found |

## 7. Evaluation rules

- **Same clips first** (section 2.3); whole recording second.
- **Generality:** everything fitted is fitted without the task and checked by leaving one task out.
- **Comparators in every table:** body model, calibration only, the report's pipeline, and an attenuation-only
  control that uses no tracks.
- **People:** settings are fitted on the five development people. All 40 have been used before, so results are
  exploratory until new participants or an external data set are available.
- **Statistics:** median within person, statistics across people, intervals by resampling people, and a correction
  for the number of features when single features are claimed.
- **Wording:** "linked to fall risk and frailty in the literature", not "predicts falls" (6 fallers in this cohort).

## 8. Risks

1. Step 3 may not work without a task label. T3 is the earliest test of this.
2. Clothing moves differently from a strapped sensor above about 3 Hz (inferred from experiment 23, not measured
   directly). This caps what any image measurement can reach in that band.
3. The largest clinical gaps (section 5.2) are coverage, which the model does not change.
4. Multi-camera gains measured so far at the trunk are small; the case for the extra compute rests on T1, T7 and T8.

## 9. Where the numbers come from

| Topic | Location |
|---|---|
| Main feature list and sources | `Claude_try/literature_features/SOURCES.md`, `feature_status.py` |
| Same-clips baseline | `Claude_try/literature_features/feature_status_same_clips.csv` |
| Rotation and depth checks | `Claude_try/experiments/23_rotation_depth/`, `Claude_try/tables/23_rotation_depth/` |
| Trunk-track feature test | `Claude_try/experiments/24_trunk_tracks_features/`, `Claude_try/tables/24_trunk_tracks_features/` |
| Tracks by body region and task | `Claude_try/tables/13_translation/b_tat_accelerometer_by_group.csv` |
| Round two and the clock offset between video and worn sensors | `Claude_try/ROUND2.md` |

## 10. Corrections after the first run (26 Dec 2026)

Four statements above were wrong or could not be tested as written. The text above is left as it was run; the
corrected versions and their results are in `12_followup/README.md`.

| Where | Statement | Why it was wrong | Corrected version |
|---|---|---|---|
| T1b | "no entry at 0.75 or more drops by over 0.05", on five people | With five people a rank correlation moves in steps of 0.1, and the smoothing control failed the same guard | Run on the evaluation people; judge by paired intervals per entry and per group |
| T2 | Noise at most 0.03 pixel per frame, gain 0.9-1.1 from 0.01 pixel | Not tied to the signal; at 0.01 pixel the recorder's compression keeps 9-56% of the motion | Tracker noise as an acceleration against the worn signal in the same band |
| Step 4 and section 5.1 | Orientation is left to the body model; standing expected at 0.6 | In quiet stance the sway signal is mostly gravity through the body's lean, which a position correction does not change. The 0.6 came from experiment 24, which included the lean | A quiet-stance term sets the lean from the tracks, gated by measured stillness |
| Sections 5.2 and 5.3 | Gait variability needs more observation time | T8: the clips hold enough strides; stride detection on short clips is what fails | A stride detector for short clips and pooling across clips |

Outcome of the corrected T1b (969 of the 1,000 evaluation clips, 35 people, after the raw GVHMR files of the
other clips were regenerated): HTD-Refine raises trunk accelerometer agreement at 1-3 Hz from 0.29 to 0.57 and
the trunk gyroscope from 0.29 to 0.37, both beyond the smoothing control, and leaves the moving-task features
where they were (+0.005 [-0.034, 0.044]; on the first 222 clips -0.025 [-0.077, 0.024]). The step-time drop seen
on five people does not repeat (0.96 to 0.97). The choice of body model under Step 1 is therefore revised: GVHMR
refined by HTD-Refine. The relation of the main features to frailty is the same as with GVHMR.

Step 3 (weights fitted from track quality) is withdrawn: the first run's T3 showed that these measures barely
separate good from bad tracks (ROC AUC 0.59-0.62), and using the tracks wherever they are supported gave better
signals at the trunk and arms.

