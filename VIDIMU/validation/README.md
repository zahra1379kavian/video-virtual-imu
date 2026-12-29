# Frozen video-to-IMU validation on VIDIMU

This study uses the [revised pipeline](../../Claude_try/new_pipline/12_followup/README.md) with the model selected in the [paper figure code](../../Claude_try/new_pipline/12_followup/paper_figures/labels.py), `htd_quiet_dn`. It compares GVHMR and HTD-Refine plus the quiet-standing correction on the same recordings. No VIDIMU sensor measurements enter reconstruction, model training or parameter selection. Timing alignment and scoring use measured data.

## Results

**Refinement modestly improved angular-velocity agreement. The feature estimates do not show a clear overall improvement.** All 16 participants completed all 13 tasks. We matched 1,040 site–trial pairs over 97.1 minutes of common recording time. These results are for the supplied paired subset. With just 16 people, estimates for individual features have substantial uncertainty.

[Rank agreement](figures/revised/paper/01_feature_rank_agreement.png) · [Trunk by task](figures/revised/paper/02_trunk_angular_velocity_by_task.png) · [Orientation error](figures/revised/paper/03_orientation_mae_by_region.png) · [Angular velocity by region](figures/revised/paper/04_angular_velocity_by_region.png) · [Stride time](figures/revised/paper/05_mid_swing_stride_time.png)

| Measure | GVHMR | Frozen pipeline | Paired change [95% CI] |
| --- | ---: | ---: | ---: |
| Angular velocity r, 0.1–6 Hz | 0.517 | 0.533 | +0.016 [0.012, 0.020] |
| Angular speed r, no axis fit | 0.527 | 0.541 | +0.015 [0.009, 0.022] |
| Angular velocity RMSE (rad/s) | 0.343 | 0.338 | −0.006 [−0.007, −0.004] |
| Mean absolute inclination error (°) | 8.92 | 8.96 | +0.04 [−0.10, 0.18] |
| Mean absolute 0.5 s rotation change error (°) | 5.03 | 4.93 | −0.10 [−0.12, −0.08] |
| [Mean Spearman ρ, 47 entries](figures/revised/paper/table_rho_192_clips_47_entries.png) | 0.708 | 0.715 | +0.007 [−0.041, 0.039] |
| [Mean ICC(A,1), 47 entries](figures/revised/paper/table_icc_192_clips_47_entries.png) | 0.631 | 0.626 | −0.005 [−0.046, 0.031] |
| Mean Spearman ρ, 20 lower-body entries | 0.626 | 0.616 | −0.010 [−0.127, 0.072] |
| Mean ICC(A,1), 20 lower-body entries | 0.532 | 0.507 | −0.025 [−0.124, 0.057] |

Changes use unrounded estimates. Lower error is better. The refined angular-velocity r was 0.703 for A01–A04 and 0.458 for A05–A13. Across lower-body trials, using N-pose axes without fitting a cross-half rotation yielded 0.689.

**Feature coverage.** The main feature tables use 192 trials and 13–16 paired participants per eligible key. They combine 16 [walking](figures/revised/supplement/features_walking.png) and four [chair-rise](figures/revised/supplement/features_chair_rises.png) entries with 27 additional [wrist](figures/revised/supplement/features_arm_tasks.png) entries. These task–feature combinations differ from the original paper plots. The five-rise duration estimate agreed closely with the IMU-derived estimate (mean absolute error 0.26 s, ρ 0.993, ICC 0.996). Some other measures agreed poorly, including double support and peak trunk rate.

The standard detector yielded only 0–5 paired people per key for backward walking. All eight A02 entries fell below the ten-person minimum. All 16 backward walks contributed to waveform analyses and the separate [mid-swing analysis](figures/revised/supplement/features_mid-swing.png). Its refined stride-time ρ was 0.922 for forward walking, 0.881 for backward walking and 0.970 for line walking. This secondary analysis stays outside the 47-entry mean.

**Quality checks.** The quiet-standing gate opened on 43 trials. The tracking branch replaced some lumbar acceleration on 27. The remaining 16 lacked usable displacement support for that correction. All output signals were finite. The verification script recomputed 176 method–key rank and ICC pairs with independent Spearman and two-way ANOVA calculations.

| Timing and data sensitivity, 0.1–6 Hz | Trials | GVHMR r | Frozen r | Change [95% CI] |
| --- | ---: | ---: | ---: | ---: |
| Main analysis | 208 | 0.517 | 0.533 | +0.016 [0.012, 0.020] |
| Omit first 6.5 s of both streams | 208 | 0.511 | 0.528 | +0.017 [0.011, 0.023] |
| Duration difference ≤ 0.5 s | 188 | 0.549 | 0.569 | +0.020 [0.014, 0.025] |
| Both timing checks | 188 | 0.544 | 0.562 | +0.018 [0.011, 0.026] |
| Exclude any worn rotation jump over 30° in 20 ms | 193 | 0.508 | 0.525 | +0.017 [0.012, 0.022] |

The largest absolute duration gap was 10.83 s (S54_A01_T03). About 10.6% of adjacent orientations were unchanged on average across trial–site pairs. The largest single-sample rotation was 152° (S54_A08_T02, right wrist). These sensitivity checks are descriptive. Repeated samples, sensor fusion and timing errors can affect the angular velocity derivative.

## What VIDIMU can test

The [VIDIMU paper](https://arxiv.org/pdf/2303.16150) describes a single fixed RGB camera and five wearable sensors moved between two configurations. The supplied paired subset has 16 people and one selected trial per person for each of 13 activities. The 208 videos comprise 179,076 frames, about 99.5 minutes at the authors' nominal 30 Hz. That is 5.0–7.5 minutes per participant. Individual clips span 10.7–69.6 s with a median of 26.4 s. Trial selection follows the [authors' notebook](../vidimu-tools/synchronize/EstimateFileSynchronization.ipynb) and the original `videoandimus` archive, including S48.

| Activities | Worn sites | Matched virtual sites |
| --- | --- | --- |
| A01–A04, forward, backward and line walking, five chair rises | Lower back, bilateral thighs and shanks | Lumbar, bilateral thighs and shanks |
| A05–A13, move a bottle, drink, build a tower, throw and catch, reach, tear paper | Upper back, bilateral upper arms and wrists | Sternum as an upper-trunk proxy, bilateral upper arms and wrists |

Each `.sto` stores five **orientations at 50 Hz**. The separate first sample is the N-pose. The `.raw` files also contain quaternions. Neither supplies measured accelerometer or gyroscope waveforms. We compare orientation and its angular velocity derivative. All 15 virtual sites include simulated acceleration, but acceleration accuracy and the effect of the sway correction on it cannot be measured here. One view also precludes the original cross-camera noise estimate. There is no matched standing-sway protocol, Timed Up and Go, dedicated 360° turn, foot-mounted reference or frailty score. This limits which of the original 48 entries can be checked.

## Video processing

1. [Stage the recordings](stage.py) from the two original ZIPs, checking member CRCs. For the supplied `dataset.zip`, correct the known 95,975,699-byte offset. [Prepare the reference](reference.py) independently of model outputs.
2. [Estimate 2D poses](pose.py) from full-resolution RGB frames. The single-person adapter runs RTMDet-m at a 640-pixel detector input every fifth frame and on the last frame, interpolates boxes, then runs RTMW-L on each frame. It uses the study's confidence and cleaning code on the original presentation timestamps. BodyTrack CSVs are used only for timing.
3. [Run static-camera GVHMR](body.py) with the cleaned poses and fresh HMR2 image features. Use the 17 COCO keypoints, estimated intrinsics and the single-view data path. Appearance is sampled every frame for walking and every third frame with interpolation otherwise. The activity code controls this input sampling choice. Decoded frames keep their order and count. The body time base is the authors' nominal 30 Hz even when the MP4 playback rate differs.
4. [Run HTD-Refine](refine_body.py) with frozen PVA-Net weights, 120-frame windows, 30-frame overlap and the project's 1,500-step optimization per clip. Per-video body fitting leaves all learned weights frozen. Frame indices, shape consistency and finite-valued outputs are checked.
5. [Simulate each trajectory](simulate.py) using the original project WIMUSim implementation, 6 Hz filtering, nominal anatomical mounts and the 50 Hz reference rate. The [original stance gate](../../Claude_try/new_pipline/12_followup/quiet.py) uses mesh height, a lumbar height threshold of 45% of body height, a speed threshold of 0.05 m/s for the lumbar and both feet, and a 10 s minimum. When open, the original Lucas–Kanade tracker supplies motion to the pendulum model. Only trunk acceleration can change. Differences in the paired scores reflect body refinement.

## What the scores mean

- **Alignment.** The authors' original [joint selection, filtering and shift search](../vidimu-tools/utils/syncUtilities.py) uses precomputed OpenSim and BodyTrack angles. It compares 180 samples at 30 Hz over shifts of up to 14 frames each way. All four [published Figure 5 offsets](../README.md) are checked. For each paired sample, IMU time equals video time plus the signed shift in seconds. The aligned evaluation uses unchanged IMU sample times, spherical interpolation of virtual orientations, cubic interpolation of virtual rates, and a 0.25 s endpoint guard in each stream. There is no time warping or lag search against either prediction.
- **Orientation.** Inclination compares the N-pose calibrated worn vertical with the nominal virtual segment vertical, assuming Z up. The other measure compares the magnitudes of rotations over 0.5 s, invariant to constant mounting and world rotations. The errors are time means of absolute differences in degrees. Neither score measures absolute heading.
- **Angular velocity.** [Evaluation](evaluate.py) takes the central rotation-vector difference over 40 ms in the worn sensor's local frame. Quaternions may repeat or jump, so this is a derived reference. The project applies zero-phase second-order Butterworth bands, then fits a proper sensor-axis rotation on each opposite half of the signal. The resulting r is the normalized three-axis inner product. This is alignment-assisted agreement. The analysis also stores RMSE in rad/s, the virtual-to-worn RMS ratio, speed-magnitude correlations without axis fitting and N-pose frame scores for lower-body tasks. Each participant contributes the site median per task, then the task mean, before averaging across participants.
- **Movement features.** [Movement analysis](movement.py) uses the original phase detector's shank-only option on all sources because VIDIMU has no foot IMUs. For lower-body tasks the N-pose maps sensor axes into a nominal forward, left, up frame. The project temporal extractor scores cadence, step and stride timing, variability and double support. Chair timing and peak sagittal trunk rate use the study's complete transitions. Calling the phase detector directly avoids requiring an unused accelerometer channel. The original full virtual feature extractor also runs separately on A01–A04 with all 15 simulated sites, including feet. Its estimates of spatial gait and acceleration features are predictions only.
- **Additional measures.** Arm tasks use wrist angular speed RMS and 95th percentile in 0.1–6 Hz, and wrist inclination range from the 5th to 95th percentiles. Use the instructed side for unilateral tasks and both wrists for A09, A10 and A13. The [mid-swing detector](../../Claude_try/new_pipline/12_followup/stride_peaks.py) is a separate gait analysis. Use each shank's own peaks and remove intervals over three scaled median absolute deviations from that side's median, requiring 10 retained intervals. Each walking activity stays separate. The scatterplots average matched sides per person.
- **Inference.** [Summaries](summarize.py) use the [project's clinical metrics](../../Claude_try/new_pipline/11_evaluation/clinical.py). An entry is an activity and a feature. Each side or bilateral key needs at least ten people with finite values for the reference and both methods, and defined statistics. Average eligible sides within each entry, then entries equally. The all-entry score therefore depends on the mix of tasks. Spearman ρ measures rank agreement and ICC(A,1) measures absolute agreement. Paired percentile 95% intervals resample participants with all their recordings, 2,000 times for features (seed 94) and 5,000 for waveforms and orientation (seed 5). A dash denotes insufficient support, an undefined estimate or at most 95% usable bootstrap draws. No multiplicity adjustment is applied.

## Reproduce the run

Use the project checkout on the lab Linux host. [env.sh](env.sh) selects the pose, body and analysis environments. [models.json](models.json) identifies the six frozen files, project source hashes, vendor revisions and package versions. Two TITAN RTX GPUs were used. [gpu.sh](gpu.sh) partitions by alternating trial IDs and reuses completed stages. The initial pilot interleaved stages on the first two participants. The repeatable command runs one stage at a time on each card.

```bash
bash VIDIMU/validation/run.sh
bash VIDIMU/validation/monitor.sh
```

The default input directory is `/mnt/TeamShare/Data_Masterfile/H20-00572_All-Dressed/Zahra-Thesis-Data/fall_datasets/VIDIMU`. Set `VIDIMU_DATA` and `VIDIMU_WORK` to use another input and a fresh scratch directory. The GPU scripts expect the project checkpoints and original vendor installations. [finish.sh](finish.sh) resumes after the GPU stages, regenerates the analysis and PNGs, then [verifies](verify.py) coverage and statistics. To redraw only the figures from the existing trusted local analysis files, run in a Bash subshell from the project root.

```bash
(source VIDIMU/validation/env.sh && "$AP" figures.py)
```

## Files

- [Paper figures](figures/revised/paper/) and [feature details](figures/revised/supplement/) are PNGs. The three signal panels use the same two model labels and frequency bands as the project. In the detail tables, **Refined** means HTD-Refine plus the quiet-standing correction and **Paired n** shows the range across eligible sides, or available counts for an omitted row.
- `private/` holds participant-level results outside version control. Read only trusted local pickle files. `trials.pkl` has timing, pose coverage, gating and virtual trunk acceleration RMS. `waveforms.pkl` and `orientation.pkl` contain matched site scores. `measurements.pkl` and `eligibility.pkl` show feature values and missingness. `virtual_only.pkl` contains the separate full-extractor predictions. `signal_summary.pkl`, `feature_summary.pkl` and `by_feature.pkl` contain estimates and intervals. `checks.json` records validation counts.
- The [archive script](archive.py) copies the reconstruction outputs, reference arrays, provenance, code snapshot, analyses and figures to `frozen_validation/` under the TeamShare VIDIMU directory. It checks SHA-256 for every file before publishing and refuses to overwrite a published run. A new run can be archived with `(source VIDIMU/validation/env.sh && "$AP" archive.py --destination "$VIDIMU_DATA/frozen_validation_repeat")`. The optional `--remove-staging` only cleans the original scratch location after verification.
- In the archive, `pose/` contains 2D landmarks, `gvhmr/` contains per-clip inputs and body estimates, `htd/` contains PVA targets and optimized bodies, and `cache/results/tracks/` holds tracks for gated trials. `reference/` contains the measured quaternions and offsets. `signals/{gv,htd_quiet_dn}/<clip>.npz` contains `t` (seconds), `sites`, `ids`, `acc` (specific force in m/s²), `gyr` (rad/s), `quat` (w,x,y,z) and `pos` (m). Array order is site × time × component. `SHA256SUMS` can be checked with `sha256sum -c SHA256SUMS` from the archive. Videos remain in the source ZIP.
