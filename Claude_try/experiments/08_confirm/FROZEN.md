# Frozen before the confirmation run

Written and committed on 23 Dec 2026, before any confirmation person was predicted or scored by a fitted method.
(Experiment 01a–01c described the unmodified body signal on all 35 evaluation people; nothing was fitted there.)

## People

12 confirmation people, drawn at random with seed 20261223 in `lib/splits.py` before the first model was fitted.
Everything fitted uses the 23 explore and 5 development people only.

## Recommended recipe: `hyb5`

1. **Frame.** One rotation per site and task takes each virtual sensor into the worn sensor's frame
   (`stages.py mount`, fitted on the routed export against worn signals of training people).
2. **Translator.** `tr_v2`: a temporal network reads the body model's 15 virtual sensors, the routed export and the
   gravity direction of each sensor, and predicts the worn accelerometer and gyroscope of all 15 sites.
   Width 96, six dilated blocks, dropout 0.3, left-right mirroring, 15% hidden input channels, 800 steps, seed 0.
3. **Spectrum.** Average power per band (six bands, 0.1–6 Hz) of the routed export and of the translator output is
   matched to the worn average per task, site and signal; gains capped at 3; nothing changed above 6 Hz
   (`stages.py equalise`).
4. **Amount of motion from physics, waveform from the translator.**
   - Accelerometer, moving tasks: translator waveform, power in each band set clip by clip to that of the calibrated
     routed signal.
   - Accelerometer and gyroscope, standing: equalised translator output, total power set to that of the calibrated
     routed signal (the tracked tilt has no trustworthy spectrum above about 1 Hz, so only its size is used).
   - Gyroscope, moving tasks: the calibrated routed (body-model) gyroscope, unchanged by the translator.
5. **Orientation** for the feature extractor: as exported by the study (nominal frame).

## Also scored, for attribution

| Name | What it isolates |
|---|---|
| `body`, `rout` | The report's method 1 and its routed export |
| `r_mount` | Frame only |
| `r_mount_eq2` | Frame and spectrum: calibration only, no learned waveform |
| `tr_v2` | The translator's minimum-error output: no amplitude restoration |
| `hyb2_eq2`, `hyb3`, `hyb4` | The other three hybrids tried on the explore people |

## Why `hyb5`, from explore people only

| | `rout` | `r_mount_eq2` | `hyb2_eq2` | `hyb3` | `hyb4` | `hyb5` |
|---|---:|---:|---:|---:|---:|---:|
| Accelerometer r, walking | 0.34 | 0.33 | 0.49 | 0.47 | 0.49 | 0.46 |
| Accelerometer r, sway | 0.38 | 0.36 | 0.24 | 0.29 | 0.24 | 0.24 |
| Site descriptors, median ICC | 0.34 | 0.50 | 0.46 | 0.49 | 0.48 | 0.50 |
| Site descriptors, median Pearson | 0.59 | 0.58 | 0.55 | 0.58 | 0.57 | 0.58 |
| Clinical features, median ICC | 0.29 | 0.32 | 0.40 | 0.32 | 0.39 | 0.39 |
| Task recognition, virtual → worn | 0.57 | 0.73 | 0.82 | 0.70 | 0.82 | 0.82 |
| Task recognition, worn → virtual | 0.64 | 0.91 | 0.82 | 0.85 | 0.82 | 0.86 |

Rule set before the last two columns were computed: take `hyb5` unless its mean task-recognition transfer is more than
0.03 below `hyb2_eq2` or `hyb4`. It was the highest of the three (0.84, 0.82, 0.82).

These choices were made on the explore people, so the explore numbers favour the chosen recipe. The confirmation run
is the estimate to quote.

## Measures (unchanged from the explore runs)

- Waveform: correlation after the report's cross-half rotation, correlation with no fitting, amplitude ratio, error
  over worn RMS; 0.1–6 Hz and three sub-bands; mean over people of each person's median clip. Scored on the assembled
  full signals.
- Signal descriptors at 15 sites: ICC(A,1) and Pearson across people of eleven descriptors per site, signal and task.
- Clinical features: the report's feature set and extractor; ICC(A,1) and Pearson across people; features with at
  least 10 people; median by family and task, with participant-bootstrap intervals.
- Classification: task recognition from 2.5 s windows and eyes open against closed per standing clip; classifiers
  trained on explore people, tested on confirmation people, in four train/test directions.

## What would count against the recipe

- Accelerometer correlation in walking, turning and TUG not above the routed export (paired interval including zero).
- Worn-trained task recognition on `hyb5` not above the routed export.
- Clinical-feature median ICC below the routed export.
- Any of these reversing sign relative to the explore result will be reported as such.

## Command

```bash
bash Claude_try/experiments/08_confirm/run_confirm.sh
```
