# Can ReLift improve the virtual IMUs?

**Keep the current router.** Repairing 3D corrections when cameras lose or regain a body patch helped the tracking branch during movement. The body estimate the router selected still had substantially less error. In standing, a small learned corrector reduced lumbar acceleration error by 0.5% and left sway frequency error essentially unchanged. I would keep the gap treatment as a candidate for future track-fusion work and leave the study defaults unchanged.

## What transfers from the paper

[ReLift, v1](2610.42136v1.pdf) first lifts a 2D track along a camera ray using an estimated depth. It masks missing observations, interpolates, then learns residual corrections from other frames and other points. Its strongest ablation concerns points that were treated as visible but assigned the wrong depth (Table 2). The authors report 3D position accuracy after alignment, with thresholds starting at 10 cm. That metric cannot tell us whether millimetre-scale sway survives or whether differentiating the result produces good acceleration.

The study already has AllTracker, a height-scaled body and camera projections. It retains median 2D frame-to-frame patch displacements. It does not retain the dense depth, ray and point histories expected by the paper's 19.1M-parameter network. I tested two adaptations and did not run the authors' trained corrector.

![Error during movement and changes in standing error](comparison.png)

Top panels show absolute acceleration error across all 15 sites. Bottom panels show changes relative to the existing lumbar signal. Negative changes mean lower error. Lines show paired 95% participant bootstrap intervals.

## Movement — repair the 3D corrections

The [fusion solver](../../sensor_reconstruction/track_fusion/experiments/reconstruction/motion_fusion/fuse_body_and_tracks.py) estimates a 3D translation and a change in the vector to a neighboring sensor. A missing observation can make the correction return to zero. Switching cameras can change which directions are constrained. The accelerometer uses the second derivative of the translation, so a sudden step can dominate a short clip.

[moving.py](moving.py) reuses the original solve, including its 35% coverage rule and separate support for the neighboring pair. It changes only the corrections between `solve` and `reconstruct`. It verifies the unmodified track signals against the archived candidate and the routed signals against the body model at every site.

- **Fill gaps** interpolates unsupported 3D corrections and holds the nearest endpoint, adapting Section 3.2. It treats a measured zero as valid.
- **Mask edges and fill** also removes three 30 Hz samples on each side of any change in contributing cameras. The 100 ms margin is my choice. With fewer than two remaining observations the correction is unchanged.
- **Low-pass filter** applies a fourth-order 4 Hz Butterworth filter forward and backward to the original corrections. This tests whether smoothing alone explains the gain.

All evaluation clips for both tasks were processed. One of 73 Timed Up and Go (TUG) clips lacked the required 2.5 s of valid waveform. The table shows participant-averaged RMSE. Lower is better.

| Task and signal | People / clips | Current body | Tracks | Fill gaps | Mask edges and fill | Low-pass |
|---|---:|---:|---:|---:|---:|---:|
| TUG acceleration (m/s²) | 34 / 72 | 3.611 | 4.729 | 4.610 | 4.164 | 4.254 |
| TUG gyroscope (°/s) | 34 / 72 | 58.07 | 78.62 | 77.93 | 75.74 | 76.83 |
| 360° turn acceleration (m/s²) | 33 / 33 | 1.738 | 2.765 | 2.743 | 2.657 | 2.609 |
| 360° turn gyroscope (°/s) | 33 / 33 | 36.45 | 61.07 | 59.48 | 57.67 | 59.16 |

Masking the edges reduced TUG acceleration error by 0.564 m/s² versus tracks (95% interval 0.354 to 0.800). It helped 33 of 34 people compared with tracks and only 4 of 34 compared with the body model. Among site–clip pairs where support changed, TUG error fell from 6.504 to 4.933 m/s², versus 4.040 for the body model. On turns, the simple filter gave lower acceleration error than masking the edges. Interpolation cannot recover the exact dynamics through long gaps.

## Standing — repair individual tracked points

Both lumbar and sternum acceleration use tracked tilt in every evaluation standing clip. I reran the original AllTracker on the original crops, at the original approximately 10 Hz sampling rate, and captured point motion before the four-point median. Each alternative uses the same original clip clocks, geometry, background correction, fusion algorithm, development calibration and saved routing choices. Fusion recomputes view support and frequency weights from each set of tracks. Only signals originally routed to tilt can change. Static feet are excluded from standing summaries.

1. **Current** uses AllTracker confidence above 0.1, as in [the project tracker](../../sensor_reconstruction/track_fusion/tracking/walking_reconstruction/tracking.py).
2. **Visibility** uses the separate visibility channel above 0.85, as in ReLift Appendix A.1. Both rules retain the reference frame and require four points visible at both endpoints of a step.
3. **Fill gaps** uses visibility, linear interpolation within each point, then a hold after the last sighting. Both remaining methods start with the same initialization. No method creates seeds where fewer than four were available.
4. **Gaussian filter** smooths each interpolated point over time with a one-sample standard deviation.
5. **Learned repair** uses [a small 2D model](repair.py) trained on synthetic motion. It uses four-frame chunks, two blocks with temporal and across-point attention, anchor position, masked displacement, distance to an observation, local changes and a zero-initialized residual head. Each group contains points from the same patch. There is no depth input.

[Training](train.py) used 2,000 CPU steps, 16 patches per step and 12 points per patch. The 60,104-parameter model learned from procedural 10 Hz motion with jitter, drift, temporary wrong tracks and contiguous dropouts. Equation 6 inspired the loss on position and inter-frame displacement, with weights of four for displacement and two for missing observations. I inspected the scale of early video tracks to inform the simulation. No participant trajectories or worn signals were training targets. The synthetic tests use a different seed and 20 points per patch.

On 128 simulated corrupted patches, per-coordinate position RMSE fell from 0.0786 to 0.0339 crop pixels. Median frame-step RMSE fell from 0.00807 to 0.00598 pixels. On 128 clean patches, the model introduced 0.00958 pixels of position error. These controls measure behavior under assumed errors. The worn-IMU comparison determines usefulness.

### Results against worn sensors

All 199 camera views (56,832 sampled frames) exactly reproduced the archived patch displacements and missing-value masks. The unmodified tilt reconstruction matched 1,418 saved non-foot signals within 0.0000001. The 69 standing clips covered 34 evaluation participants. The paired feature comparison used 64 clips from 32 people with both eye conditions.

| Error measure | Current | Visibility | Fill gaps | Learned repair | Gaussian filter |
|---|---:|---:|---:|---:|---:|
| Lumbar acceleration RMSE (m/s²) | 0.05459 | 0.05458 | 0.05456 | 0.05431 | 0.05410 |
| Sternum acceleration RMSE (m/s²) | 0.07090 | 0.07091 | 0.07090 | 0.07081 | 0.07073 |
| All 13 non-foot acceleration signals, RMSE (m/s²) | 0.14048 | 0.13970 | 0.13913 | 0.13874 | 0.13812 |
| All 13 non-foot gyroscope signals, RMSE (°/s) | 2.509 | 2.512 | 2.499 | 2.485 | 2.432 |
| Lumbar horizontal sway magnitude MAE (m/s²) | 0.03525 | 0.03525 | 0.03527 | 0.03510 | 0.03495 |
| Lumbar mean sway frequency MAE (Hz) | 0.19129 | 0.19124 | 0.19123 | 0.19135 | 0.19546 |

- **Little signal was flagged for repair.** ReLift's threshold rejected 1,985 of 1,690,308 non-reference lumbar point observations in usable patches (0.117%). It could not recover the 21 lumbar windows that started with too few points. The number of missing lumbar patch steps remained 930 of 56,633 across all methods. The flags measure model predictions, not actual occlusion rates.
- **Small waveform gains were real in this sample.** The learned model improved lumbar acceleration RMSE for 23 of 34 people. The mean reduction was 0.000279 m/s² (95% interval 0.000074 to 0.000511). Across all 13 sites it lowered acceleration RMSE for 32 of 34 people. Gaussian smoothing after gap filling had the lowest average waveform error, although its lumbar advantage over learned repair was uncertain.
- **The waveform gain did not carry over to sway features.** Learned repair changed frequency error by +0.000064 Hz (95% interval −0.000821 to +0.000960) and magnitude error by −0.000148 m/s² (−0.000879 to +0.000397). Smoothing increased frequency error by 0.00417 Hz and worsened it for 31 of 32 people. This is why I would avoid changing the default based on waveform RMSE alone.

## How to interpret the scores

- Waveform scoring follows [the study benchmark](../../sensor_reconstruction/track_fusion/experiments/reconstruction/study/followup.py). Each comparison uses the same valid times, a 0.1–6 Hz band and a 3D rotation fitted on the opposite half of the clip. Worn IMUs supply the evaluation reference. This is an aligned waveform metric.
- Sway features use the middle 20 s, full shared support and both eye conditions. Horizontal acceleration RMS and planar spectral mean frequency use the repository's feature functions without fitting a rotation to the worn signal.
- Average across sites in a clip, clips within person and, for standing, eye conditions equally within person. The paired intervals use 10,000 participant resamples with seed 42136. They are exploratory and unadjusted for multiple comparisons. Subjects can appear in multiple tasks.
- [Movement results](moving.csv) include the subset with changes in usable views. [Standing results](paired.csv) include all non-foot sensors and the tilt-only subset. Each delta is method minus control. [Point coverage](tracking.csv) counts non-reference point observations in patches with enough seeds. [Verification](verification.json) records checks, simulation results and hashes.

## Reproduce

Run from the repository root in the lab environment with the [authorized study inputs](../../docs/reproduction.md).

```bash
bash GPT/ReLift/run_local.sh
```

The script uses the study's AllTracker environment on the lab GPUs and the analysis environment with CPU PyTorch for training and scoring. Set `DEVICES=cuda:0` for one tracker worker. The lab path defaults can be overridden through the environment variables in [run_local.sh](run_local.sh). The plot requires Times New Roman. Only aggregate outputs are retained by default. For a resumable capture, set `SCRATCH_DIR` to a private directory dedicated to this run. It will retain restricted intermediate tracks.

The seven CPU tests require NumPy, pandas, SciPy and PyTorch, with no archive or tracker checkpoint.

```bash
python -m unittest discover -s GPT/ReLift -v
```
