# How sway reconstruction changes with gravity, translation and angular rate

**Correcting the sign fixed the direction of the lumbar signals. Adding translation reduced mean-frequency error in both conditions. Learning additional gains from acceleration and angular rate gave mixed results.** For a single starting model, I recommend the full pendulum with gains set to one. It is competitive with both fitted versions, avoids five-person calibration and reproduces the review's ideal signals.

I used [Idea 1](../suggestions_to_improve.md) with the physics check and two-frequency example in the [local review](../docs/iclr_miccai_review.md). The repository already had a [four-band correction](../results/problem2/README.md). This experiment reruns both that version and the original model, then tests a continuous trajectory with analytic derivatives and an optional joint calibration. It changes only quiet standing. Tracking, the body estimates, the moving tasks and the router are unchanged.

## Results on worn IMUs

Gains were fitted on **10 clips from five development participants**. Evaluation used **69 clips from 34 different participants**, with 34 eyes-open and 35 eyes-closed clips. Repeated clips were averaged within person and condition. The study's full feature extractor computed the outcomes. Mean frequency has 34 paired people with eyes open and 33 with eyes closed.

Each cell gives **eyes open / eyes closed**. Larger absolute-agreement ICC(A,1) and smaller mean absolute error (MAE) are better.

| Reconstruction | Mean-frequency ICC | Mean-frequency MAE (Hz) | Median ICC, 67 magnitude features |
|---|---:|---:|---:|
| Body model | −0.004 / −0.069 | 0.724 / 0.738 | 0.240 / 0.356 |
| Original tilt | 0.088 / 0.103 | 0.207 / 0.268 | 0.487 / 0.646 |
| Only reverse the original sign | 0.088 / 0.104 | 0.207 / 0.268 | 0.487 / 0.646 |
| Repository pendulum, unit gains | 0.381 / 0.312 | 0.108 / 0.151 | 0.565 / 0.596 |
| Repository pendulum, four fitted gains | 0.364 / 0.412 | 0.126 / 0.138 | 0.380 / 0.553 |
| Analytic model, gravity only, unit gains | 0.088 / 0.103 | 0.207 / 0.268 | 0.435 / 0.403 |
| **Analytic model, full force, unit gains** | **0.382 / 0.312** | **0.108 / 0.151** | **0.565 / 0.596** |
| **Analytic model, joint calibration** | **0.372 / 0.296** | **0.110 / 0.158** | **0.541 / 0.601** |

**What translation adds.** Holding the entire trajectory, rotation, gyro and unit gains fixed, adding translation reduced mean-frequency MAE by 0.099 Hz [0.060, 0.133] open and 0.117 Hz [0.095, 0.139] closed. Acceleration amplitude error fell from 51.7% to 34.9%. At the same time, waveform RMSE rose by 0.0037 m/s² [0.0007, 0.0085]. A weak signal can score well on RMSE while losing fast motion.

**What learning adds.** Joint calibration improved fixed-axis waveform correlation slightly over analytic unit gains, but mean-frequency MAE was 0.002 Hz higher open and 0.007 Hz higher closed. Against the repository's fitted correction it reduced waveform RMSE by 13.1% for acceleration and 3.9% for angular rate. The repository's fitted correction had the highest eyes-closed frequency ICC. The paired difference for joint calibration versus that correction was −0.116 [−0.208, 0.023].

**Where results got worse.** Compared with original tilt, eyes-closed AP RMS agreement fell from 0.794 to 0.608 and area agreement fell from 0.825 to 0.645 with joint calibration. The two median magnitude changes, +0.054 open and −0.045 closed, both had intervals crossing zero. Mean-frequency bias improved, but Pearson correlation across people fell from 0.515 to 0.461 open and from 0.618 to 0.578 closed. Better agreement in absolute units does not establish better ranking of individuals.

![Paired changes in feature agreement for unit gains and joint calibration](figures/changes.png)

Points show change from original tilt. Lines show paired 95% bootstrap intervals. The last three rows summarize median ICC by feature family. Parentheses give feature counts. AP means forward–backward and ML means side-to-side.

[Five lumbar outcomes](tables/lumbar_panel.csv) · [All 187 sway features per condition](tables/feature_agreement.csv) · [Paired changes and intervals](tables/paired_changes.csv)

## Direction and signal errors

The comparisons below use the original anatomical axes and timestamps, with both eye conditions equally weighted. RMSE is averaged over people after computing each clip's error across three axes and time. The last column uses the study's separate alignment procedure, fitting a rotation on the opposite half of each clip.

| Lumbar reconstruction | Acceleration r | Acceleration RMSE (m/s²) | Angular rate r | Angular rate RMSE (rad/s) | Aligned acceleration r |
|---|---:|---:|---:|---:|---:|
| Original tilt | −0.434 | 0.08538 | −0.272 | 0.01849 | 0.423 |
| Sign only | 0.434 | 0.05399 | 0.272 | 0.01426 | 0.423 |
| Repository fitted | 0.412 | 0.05839 | 0.267 | 0.01293 | 0.401 |
| Analytic gravity only, unit gains | 0.434 | 0.04593 | 0.271 | 0.01235 | 0.423 |
| Analytic full force, unit gains | 0.431 | 0.04965 | 0.271 | 0.01235 | 0.418 |
| Analytic joint calibration | 0.436 | 0.05072 | 0.274 | 0.01243 | 0.424 |

The sign change accounts for most of the fixed-axis improvement. Alignment largely hides it. Joint calibration reduced fixed-axis acceleration and angular-rate RMSE by 40.6% and 32.8% versus original tilt. Yet mean gyro RMS was only 0.00550 rad/s versus 0.01265 worn. Gyro amplitude error rose from 40.9% to 56.5%, a change of +15.6 percentage points [7.6, 24.3]. The ideal pivot's gyro exaggeration does not generalize to these tracked human trials.

[Waveforms by condition and site](tables/waveforms.csv) include lumbar (6360), sternum (7490) and forehead (7507). Dynamic waveforms use the common longest valid interval and the project's 0.1–6 Hz filter. Amplitude error is the mean absolute difference of clip RMS values divided by mean worn RMS. The lumbar and sternum tracks covered the scored samples. Forehead coverage averaged 85%, so its waveform comparison includes body-model fallback.

## What the tracks recover

![Signed agreement of lumbar acceleration and angular rate by frequency band](figures/band_agreement.png)

Joint calibration, both conditions pooled. The score is the real part of the normalized complex inner product of Hann-windowed virtual and worn Fourier coefficients in each band. It preserves direction and phase. The error bars are participant bootstrap intervals. AP motion pairs with angular rate about the left axis and ML motion with rate about the forward axis. Only intervals with tracking support enter this calculation.

AP acceleration agreement declined from 0.612 at 0.1–0.5 Hz to 0.103 at 1.5–2 Hz. At 1.5–2 Hz, ML acceleration and both gyro intervals included zero. The strongest evidence is below 1 Hz, especially for AP motion. These results describe the cached tracks and synchronization used here. They do not establish a hardware limit.

[Band agreement, RMS ratios and intervals](tables/band_agreement.csv) · [Fitted gains for the 13 non-foot sites](tables/calibration.csv)

## Review checks

The [mixed-frequency example](tables/mixed_frequency.csv) uses the specified 20 s of 5 mm at 0.25 Hz plus 1.64 mm at 1 Hz. The 3.5 Hz filter, 10 Hz resampling and planar spectral feature 30 come from the project.

| Ideal input | ML RMS (m/s²) | Mean frequency (Hz) |
|---|---:|---:|
| Review full-force reference | 0.072180 | 0.722686 |
| Sign-corrected tilt, gain 1.95 | 0.072162 | 0.322812 |
| Analytic full force, unit gains | 0.072180 | 0.722687 |
| Analytic full force, participant gains | 0.070073 | 0.731525 |

In the [ideal sweeps](tables/ideal_sweeps.csv), gain 1.95 produced about 156%, 98%, 39% and 20% of true lateral force RMS at 0.25, 0.5, 1 and 1.5 Hz. Its gyro RMS stayed near 195%. The analytic unit model recovered both within 0.02% for all 12 drives, using the central eight seconds and the repository's nonlinear truth.

With [actual tracks from 13 rendered scenes](tables/rendered_trials.csv), median lateral force correlation across 12 moving scenes changed from −0.912 to +0.961 and median centered three-axis force RMSE fell from 0.09395 to 0.02369 m/s² with joint calibration. Median force amplitude at the drive frequency was still only 49% of truth. On the stationary scene, spurious dynamic force rose from 0.00156 to 0.00270 m/s². This shows how differentiating noisy displacement can create false motion.

## Model and evaluation details

- [The model](analytic_pendulum.py) fits a sine series after removing the endpoint line. Gains interpolate at 0.30, 0.75, 1.25 and 1.75 Hz and a cosine taper reaches zero at 2 Hz. Analytic derivatives give horizontal velocity and acceleration. The lever height fixes the vertical position through `z = sqrt(h² − x² − y²)`. One rotation gives projected gravity and its derivative gives the gyro, with a static sensor mount. In the small-angle limit the horizontal accelerometer reads `x″ − gx/h`. A rigid ankle pivot cannot represent independent trunk rotation or yaw.
- [The experiment](experiment.py) reuses the original AllTracker displacements and body-model mounting estimates. The original scalar gain, refitted from development trials, was 1.9529 for the lumbar site. The four-band repository model fits acceleration RMS alone. The new model fits each horizontal motion axis by band using both acceleration and angular rate. For each paired channel let q be predicted over worn band RMS and r be signed agreement. The clip gain is `sum(q × (1+r)/2) / sum(q²)`, balancing normalized squared waveform and amplitude errors. Medians are taken within person and across development people. The adjustment away from one is multiplied by the square of positive median agreement, with unit gain below three people. This shrinkage rule is a modeling choice. Gains act on displacement before both signals are computed.
- Method IDs in the first table's order are `body`, `legacy`, `sign_only`, `repo_unit`, `repo_bands`, `gravity_unit`, `analytic_unit` and `joint`. No evaluation IMU is used to produce a prediction. Unsupported samples keep the body prediction and feet use the original static convention for the tracked candidates.
- [The analysis](summarize.py) intersects available clips across all eight methods and the worn sensor per feature, then averages within participant. Complexity features have 22–32 paired participants. The reported intervals use 2,000 paired participant resamples with seed 20261211, holding the fitted gains fixed. Changes are method minus comparator. Intervals are exploratory, with no multiplicity correction. These participants have been analyzed before, so independent replication is still needed.
- The rerun checks both historical sets of standing statistics, the published five-outcome lumbar ICCs and the original and corrected rendered errors. [Run metadata and hashes](tables/run.json) identify the code and cohort catalogue.

## Run again

From the repository root on the lab server, run

```bash
bash fix_problems_in_algorithm/run.sh
```

[Environment defaults](environment.sh) use the lab's analysis Python, original paired catalogues, tracking and fusion caches, and the original rendered scenes including `controlled.json`. Override `PYTHON_BIN`, `WORKERS`, `VIRTUAL_IMU_*` or `SWAY_WORK` as needed. The run writes here and replaces this experiment's outputs. Keep `private/` local. It contains the fitted parameters, per-clip scores and 69 compressed virtual IMU files under `private/virtual_imu/`. Each file contains the joint model's native times, validity and tracking support masks, accelerations, angular rates and scalar-first quaternions at all 15 sites.

The seven tests and the aggregate plots also run separately without study recordings in the analysis environment.

```bash
python -B -m unittest discover -s fix_problems_in_algorithm -v
python -B fix_problems_in_algorithm/plot_results.py
```
