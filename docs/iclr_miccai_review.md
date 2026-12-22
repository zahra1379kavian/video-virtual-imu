# Can video recover the dynamics of quiet standing?

**ICLR reading guide and MICCAI study proposal** · 22 December 2026 · [Paper index and screening results](iclr_screening.csv)

**Recommendation.** Start with the lumbar sensor. Test whether one continuous estimate of trunk position and orientation can recover the **direction, size and frequency** of sway measured by a worn IMU. Keep the 15-site comparison as context. Preserve the existing walking analysis as a positive control. The most informative experiment separates the effects of a sign correction, the choice of scoring interval, and restoration of translational acceleration.

**Read first.** Trace Anything gives a way to estimate acceleration from a fitted trajectory. QuaMo connects orientation to angular velocity. ReLift suggests how to train on simulated tracking errors. DenseWarper and GeoMVT are useful if cross-view inconsistency remains a bottleneck. HiMAE motivates evaluating each endpoint at the time scale it needs. These are design ideas. None establishes that a camera can recover millimetre-scale clinical sway in this cohort.

[Study evidence](#study-evidence) · [Physics check](#physics-check) · [Proposed study](#proposed-study) · [ICLR 2026](#iclr-2026) · [ICLR 2027 listings](#iclr-2027-listings) · [Screening scope](#screening-scope)

## Study evidence

The local [report](../Report.pdf) describes five fixed 30 fps cameras, 15 worn IMUs at 128 Hz and five tasks. GVHMR estimates whole-body motion from one camera, WIMUSim generates inertial signals, and AllTracker supplies local measurements from available views. The original paired cohort included 39 older adults. Five people were reserved for development. Partial recovery of walking and TUG for one additional person brought the expanded evaluation set to 35. Lumbar outcomes below have 34 participants unless stated. The [reproduction guide](reproduction.md) lists separately stored inputs. This review uses the code, report and aggregate results. It does not re-estimate participant outcomes.

| Finding | Interpretation for a new paper |
|---|---|
| Walking cadence absolute-agreement intraclass correlation, ICC(A,1), is 0.982 with either the body model or router. The median across the 35 walking variability and symmetry features is 0.346 for both. [Feature table](../results/tables/icc_router_change_by_feature.csv) | Cadence is a useful positive control. Measuring differences among steps is a harder, separate gait study. |
| Median sway magnitude ICC goes from 0.240 to 0.487 with eyes open and from 0.356 to 0.646 with eyes closed when switching from body-only to calibrated tracked tilt. Paired 95% intervals for the improvements are [0.098, 0.430] and [0.114, 0.605]. [Paired intervals](../results/tables/standing_calibration_intervals.csv) | This is the strongest starting result. The report notes that 65 of the 67 features use the lumbar sensor. Treat participants as the independent units. |
| The movement-only rule and learned router both give 0.516 open and 0.526 closed for median magnitude ICC. The router selects body-only on over 99% of moving-task decisions per signal. [Ablation](../results/tables/reconstruction_selection.csv) · [Route shares](../results/tables/route_shares_by_task.csv) | A more complex learned gate needs to beat the task rule, calibrated tilt and the movement-only rule. Selecting by expected waveform error has not shown clear incremental benefit here. |
| Tracked tilt calibration takes lumbar amplitude error from 51.8% to 30.6%. Aligned waveform correlation stays at 0.423. [Calibration](../results/tables/standing_calibration.csv) | A gain can correct the size of a signal without recovering its time course. |
| On one eyes-closed horizontal RMS outcome, AllTracker, CoTracker3 and Lucas–Kanade give 0.783, 0.792 and 0.776 ICC on 32 people. Both differences from Lucas–Kanade have intervals spanning zero. [Report, C.3](../Report.pdf#page=20) | Keep a cheap tracker baseline. Tracker ranking on one aggregate measure says little about subpixel phase accuracy. |
| Three of 33 evaluable people had recurrent falls in the prior year. Within-source routed AUCs are 0.73 open and 0.43 closed with intervals spanning chance. [Fall history](../results/tables/standing_fall_history.csv) | Treat this as retrospective exploration. It provides no prospective fall-risk validation. |

**Individual lumbar outcomes.** The [lumbar table](../results/tables/lumbar_sway_agreement.csv) shows why averaging across measures obscures the main question. AP means anterior–posterior and ML means medial–lateral. Each entry is ICC(A,1). Eyes-closed mean frequency has 33 participants. RMS is root mean square.

| Outcome | Open, body | Open, tilt | Open, router | Closed, body | Closed, tilt | Closed, router |
|---|---:|---:|---:|---:|---:|---:|
| AP RMS acceleration | 0.247 | 0.675 | 0.671 | 0.349 | 0.794 | 0.642 |
| ML RMS acceleration | 0.208 | 0.467 | 0.462 | 0.356 | 0.542 | 0.519 |
| Sway area | 0.319 | 0.557 | 0.516 | 0.571 | 0.825 | 0.351 |
| Mean frequency | −0.004 | 0.088 | 0.089 | −0.069 | 0.103 | 0.102 |
| Jerk cost | 0.054 | 0.542 | 0.562 | 0.097 | 0.115 | 0.440 |

### Three checks before further training

1. **Direction.** [The standing model](../sensor_reconstruction/track_fusion/tracking/motion.py#L274) rotates about the forward axis by a positive leftward lean. The [rendered reference](../sensor_reconstruction/track_fusion/experiments/reconstruction/sway_analysis/controlled.py#L15) uses a negative rotation for positive anatomical left displacement. Appendix C.6 reports median lateral correlation changing from −0.91 to +0.91 and dynamic force RMSE from 0.094 to 0.035 m/s² after reversal, **only on rendered trials**. Verify both horizontal axes, camera mirroring and mounting conventions independently before applying a change to participants. A proper rotation of 180° about up can reverse both horizontal axes. The [opposite-half rotation](../sensor_reconstruction/track_fusion/experiments/reconstruction/study/standing_calibration.py#L95) permits that. The router’s ridge alignment also permits rescaling.
2. **Windows.** [The calibration code](../sensor_reconstruction/track_fusion/experiments/reconstruction/study/standing_calibration.py#L112) explicitly checks equality of routed and tilt lumbar accelerations on the common interval. [The exporter](../sensor_reconstruction/track_fusion/experiments/reconstruction/study/reconstruct_virtual_imus.py#L575) takes orientation from the gyroscope route. [Standing quality control](../preprocessing/imu/movement_phase/algorithms.py#L230) uses lumbar rate and acceleration for exclusions. With different windows, the same acceleration can yield different sway area. Recompute every method on a prespecified identical time mask, then quantify the effect of automatic segmentation separately.
3. **Bandwidth.** [The standing track path](../sensor_reconstruction/track_fusion/experiments/reconstruction/fusion_workflow.py#L192) defaults to a 2 Hz upper cutoff, [gain calibration](../sensor_reconstruction/track_fusion/experiments/reconstruction/study/reconstruct_virtual_imus.py#L209) uses 0.1–1 Hz, and [sway extraction](../movement_features/main_code/extract_imu_features.py#L203) evaluates content up to 3.5 Hz. Test common bandwidths on both reference and predictions as diagnostics. Retain the original endpoint band as the main comparison. Interpolation to 128 Hz cannot supply unobserved detail.

## Physics check

**A single gain can match the accelerometer near one frequency while exaggerating the gyroscope.** In the controlled ankle-pivot experiment, let positive lateral displacement be x, sensor height h and gravitational magnitude g. For a small lean, the lateral gravity component is approximately −gx/h. The lateral translational acceleration is x″. For sinusoidal x at frequency f, these add in the stated anatomical convention.

> Lateral specific force ≈ x″ − gx/h = −[(2πf)² + g/h]x  
> Force amplitude divided by gravity-only amplitude ≈ 1 + h(2πf)²/g

I checked this against the repository’s nonlinear `truth()` and `standing_values()` functions with the stated 0.986 m lever, ideal displacement, identity neutral orientation, direction corrected, and the rounded lumbar gain 1.95. The rows use the central 8 seconds at 128 Hz and a 5 mm peak. Results at 1 and 20 mm agree to the precision shown. The calculation excludes tracking, filtering and participant data.

| Drive frequency | Force / gravity-only RMS | Corrected tilt / true lateral force RMS | Predicted / true forward-axis gyro RMS |
|---|---:|---:|---:|
| 0.25 Hz | 1.25 | 156% | 195% |
| 0.50 Hz | 1.99 | 98% | 195% |
| 1.00 Hz | 4.97 | 39% | 195% |
| 1.50 Hz | 9.93 | 20% | 195% |

In this model the two force terms are equal at about 0.50 Hz. The 1.95 gain almost compensates for omitted translation there. Applying that gain to orientation also scales the angular rate. Whether this mechanism explains the participant data remains an open question. Real trunk lean and translation can vary independently. [Multijoint coordination during quiet standing](https://journals.physiology.org/doi/abs/10.1152/jn.01142.2006) motivates testing departures from an ankle pivot.

### A counterexample using the project’s feature extractor

A single sinusoid keeps the same frequency even when its amplitude is wrong. To test mean frequency, I constructed a 20 s lateral motion mixing **5 mm at 0.25 Hz** and **1.64 mm at 1 Hz**. I chose the amplitude ratio to make total RMS nearly identical under the first-order full-force and corrected tilt models. I passed both signals through the repository’s 3.5 Hz filter, resampling and [spectral feature 30](../movement_features/main_code/sway_math.py#L148).

| Idealized input | Lateral RMS (m/s²) | Planar mean frequency (Hz) |
|---|---:|---:|
| Translation plus gravity | 0.07218 | 0.723 |
| Corrected tracked tilt with gain 1.95 | 0.07216 | 0.323 |

**The RMS values agree within 0.03% while the mean frequencies differ by 0.40 Hz.** The estimate gives too little relative power to the faster component. This constructed example can test a new method. The prevalence of this error in real trials remains unknown.

<details>
<summary>Reproduce the synthetic example without study data</summary>

From the repository root, use the analysis environment with <code>PYTHONPATH=movement_features/main_code</code>. The example uses the small-angle expressions above. The vertical component is constant because the chosen feature uses the two horizontal axes only.

```python
import numpy as np
from imu_feature_math import sway_signals
from sway_extraction import regular_sway
from sway_math import spectral_features

fs, h, g = 128, 0.986, 9.80665
t = np.arange(20 * fs) / fs
w = 2 * np.pi * np.array([0.25, 1.0])
waves = np.sin(t[:, None] * w) * [0.005, 0.00164]
x = waves.sum(axis=1)
force = -waves @ (g / h + w**2)
tilt = -1.95 * g * x / h

def scores(ml):
    raw = np.column_stack([np.zeros_like(t), ml, g * np.ones_like(t)])
    a = sway_signals(raw, fs)['acceleration']
    grid, y = regular_sway(t, a, prefiltered=True)
    rows = spectral_features(grid, y, 10, ['AP', 'ML'], 'm²/s⁴')
    mean = next(r['value'] for r in rows if r['measure'] == 'spectral_30_planar')
    return np.sqrt(np.mean(a[:, 1]**2)), mean

print(scores(force), scores(tilt))
```

</details>

## Proposed study

**Working title**  
*Recovering Lumbar Sway Dynamics from Video with Joint Estimates of Trunk Tilt and Translation*

**Research question.** Can a camera-only estimator restore signed lumbar specific force and sway frequency while preserving the existing magnitude agreement? The proposed contribution is a constrained estimator that distinguishes a translating trunk from a rotating trunk and quantifies when the two are observable. The sensor equations already exist in the report. The new work would estimate their inputs reliably and test the effect on clinical measurements.

### Method to test

1. **Use the measurements already available.** Retain GVHMR for initialization, scale and facing direction. Work with lumbar, sternum, paired pelvis or shoulder patches, and planted foot references. Background tracks measure camera motion. Confirm camera intrinsics, extrinsics and timing before triangulating. If only approximate projections exist, retain the current metric ground-plane estimates and report this condition explicitly.
2. **Separate translation from tilt.** Fit smooth 3D lumbar position p(t) and trunk orientation R(t) jointly to visible multi-view tracks. Shared patch motion constrains translation. Relative motion between heights constrains lean. For small lateral rotations, the difference between sternum and lumbar lateral motion divided by their vertical separation is a first tilt cue. Allow trunk flexion and check for inconsistent sites. Use soft foot constraints when support is visible. The single-site quantity x/h remains the simple baseline.
3. **Generate both signals from the same motion.** Use local cubic splines for position and a unit-quaternion trajectory for orientation. Compute specific force from Rᵀ(p″ − g) with downward gravity vector g, and angular rate from the relative rotations of R. Fit analytic derivatives with explicit smoothness control. Differentiation still amplifies noise. Set smoothness using development or inner-fold data, and measure the resulting frequency response. Do not use the accelerometer amplitude gain as an angular gain in the joint model.
4. **Only learn the missing correction if warranted.** Start with a regularized fit. Train a small residual model on simulated track errors if needed. Inputs could include track confidence, between-view disagreement, background motion and reprojection residuals. Compare against a fixed regularizer and simple per-band shrinkage. With approximately 34 people contributing sway outcomes, keep the large pretrained models frozen. Train with signed force and rate errors plus spectral power error on training people only. Test whether quality scores predict failure on unseen people. Always report coverage, including the clips that a confidence rule rejects.

### Experiment order and decision criteria

| Stage | Test | How to interpret the result |
|---|---|---|
| 1. Remove scoring confounds | Re-score the reported tilt, sign-corrected tilt and router with identical intervals and predefined anatomical axes. Include an unscaled angle and a separate acceleration-only scale control. Keep fitted alignment as a diagnostic. | If windows explain the route gap, describe it as segmentation sensitivity. If a fixed anatomical mapping cannot be established, restrict directional claims to controlled data. |
| 2. Test identifiability | Extend the [controlled cases](../sensor_reconstruction/track_fusion/experiments/reconstruction/sway_analysis/conditions.py) with AP motion, pure translation, pure tilt, two frequencies, hip and ankle motion out of phase, and a stationary body. Include two motions with the same lumbar path and different trunk angles. Hold out trajectories and corruption settings. | A single-site approximation must give the same answer to those matched paths. A useful multi-site model should recover different gyro and force traces without generating motion in static clips. |
| 3. Compare against simpler methods | Include GVHMR + WIMUSim, corrected calibrated tilt, the movement rule, the current router, fixed-pose tracks, a regularized spline on lumbar tracks only, and the joint estimate. Include a small direct video-feature regressor for the scalar endpoint. Use zero dynamic output as a waveform check. | A superior result over body-only or the generators is insufficient. Show the incremental value over corrected tilt and the single-site spline. If direct scalar prediction wins, justify the waveform by its additional reusable endpoints or narrow the claim. |
| 4. Evaluate people | Prespecify per-participant **absolute error in lumbar mean frequency (Hz)** as the primary endpoint, averaging the two eye-condition errors per participant on complete pairs. Report by condition and give missingness. Use fixed-axis signed AP/ML correlation, AP/ML RMSE, gyro error, AP/ML RMS, ellipse area, jerk, bias and limits of agreement as supporting outcomes. | Require paired improvement over corrected tilt with uncertainty and no clinically important loss of magnitude agreement. Set tolerances with clinical input or independent repeatability data before evaluation. Without those bounds, report estimates and avoid interchangeability claims. |
| 5. Check generalization | Keep all clips per person together, reserve the five development participants, select models inside grouped training folds, and bootstrap paired participant differences with 2,000 resamples. Include raw ICC(A,1) and paired uncertainty without flooring negative ICCs. Compare fixed single, two and five view configurations on matched people. Test camera timing perturbations, blur, dropped views and occlusion. | The existing cohort informed the hypothesis. Treat repeated evaluation here as internal validation. An independent paired visit or cohort provides the strongest confirmation. A video-only external set can test pose or gait transfer only. |

**First experiment with the existing data.** Freeze the central 20 seconds of each fully observed 30 s standing trial as a transparent diagnostic, reporting how many trials remain. Apply the identical time mask and the existing filter to every method and its reference. When the exported lumbar acceleration samples are identical, the resulting sway measures should agree up to numerical precision. Investigate any difference before training. Then compare the sign-corrected reference method with the single-site spline on those windows. Treat the 20 s choice as a proposed sensitivity analysis and keep a full-trial assessment with coverage.

**What makes this medically relevant.** [Yang et al.](https://www.nature.com/articles/s41598-026-68104-6) already study video trunk motion as a proxy for center-of-pressure behavior. The reference here is a specific body-worn instrument, with a different physical quantity. [BioGait-VLM at MICCAI 2026](https://papers.miccai.org/miccai-2026/0110-Paper1613.html) illustrates interest in video-based clinical gait assessment. The distinct question here is which measurements survive reconstruction. An informative secondary test is whether the **within-person eyes-closed minus eyes-open change** agrees with the wearable, including its sign and uncertainty. Eye conditions are different challenges, so the contrast cannot establish test–retest reliability. No acceptance or clinical validity is implied.

## ICLR 2026

Titles in this section follow the [conference proceedings](https://proceedings.iclr.cc/paper_files/paper/2026). The right column contains proposed experiments. The papers have different tasks, populations and reference signals.

### Read first

| Paper | What the authors did | How to use it here |
|---|---|---|
| **Translation** · [Trace Anything: Representing Any Video in 4D via Trajectory Fields](https://proceedings.iclr.cc/paper_files/paper/2026/hash/3f9bbf77fbd858e5b6e39d39fe84ed2e-Abstract-Conference.html) | Trace Anything represents the continuous 3D path of each pixel with control points. The implementation uses cubic B-splines. | Fit a few local splines to existing trunk tracks and take analytic second derivatives. Section F warns that repeated reversals can defeat a limited control-point budget. Test amplitude and phase at each sway frequency before trusting the smoother. |
| **Orientation** · [QuaMo: Quaternion Motions for Vision-based 3D Human Kinematics Capture](https://proceedings.iclr.cc/paper_files/paper/2026/hash/04c956c52bfc1cc5f6dd989c729213b7-Abstract-Conference.html) | QuaMo evolves quaternion orientation and angular velocity together with a learned controller. Its acceleration metric describes joint motion. | Estimate one trunk rotation and angular rate for the gravity and gyroscope calculations. Compare against the current relative-rotation calculation. QuaMo’s Table 4 shows that better position error can coexist with more jitter. Score actual sensor signals. |
| **Multiple cameras** · [From Sparse to Dense: Spatio-Temporal Fusion for Multi-View 3D Human Pose Estimation with DenseWarper](https://proceedings.iclr.cc/paper_files/paper/2026/hash/1bf3dbbd6346f50627e2ab1795f90435-Abstract-Conference.html) | DenseWarper uses epipolar geometry to exchange keypoint heatmaps across cameras and time, including sparse interleaved inputs. | Compare simultaneous geometric fusion against temporal fusion for lumbar and sternum tracks. Use validated camera models. Five simultaneous 30 fps exposures provide five perspectives at one instant. The interleaved sampling argument cannot create five new time samples from those frames. |
| **Time scales** · [HiMAE: Hierarchical Masked Autoencoders Discover Resolution-Specific Structure in Wearable Time Series](https://proceedings.iclr.cc/paper_files/paper/2026/hash/6a3a5b1ad657c46ab99958b138bcd525-Abstract-Conference.html) | HiMAE uses a hierarchical masked autoencoder to measure which temporal resolutions support different wearable outcomes. Its experiments center on photoplethysmography. | First compare fixed bands for displacement, signed force, and angular rate. If a learned residual is needed, use a small encoder trained only within training folds. A PPG checkpoint has no demonstrated validity for lumbar IMUs. |

### Controls and evaluation

| Paper | What the authors did | How to use it here |
|---|---|---|
| **Phase boundaries** · [Curvature-Guided Task Synergy for Skeleton based Temporal Action Segmentation](https://proceedings.iclr.cc/paper_files/paper/2026/hash/78b44e74db9f9b31256135ca1049179e-Abstract-Conference.html) | CurvSeg uses curvature in learned skeleton representations to couple action labels and segment boundaries. | First fix identical scoring intervals. For automatic deployment, test a video-only boundary detector for rising, walking and turning during TUG. Figure 4 flags gradual transitions, a relevant failure mode in slow movements. |
| **Image degradation** · [RobustSpring: Benchmarking Robustness to Image Corruptions for Optical Flow, Scene Flow and Stereo](https://proceedings.iclr.cc/paper_files/paper/2026/hash/5892bfd54d762b9da1d2c513aef3df42-Abstract-Conference.html) | RobustSpring measures how temporally and geometrically consistent image corruptions affect optical flow, scene flow and stereo. | Add blur, compression and exposure shifts to your rendered sway test. Measure false motion on the stationary body and signed gain on 1 mm sway. Benchmarking only average tracking error would miss both. |
| **Contact and drift** · [Joint Optimization for 4D Human-Scene Reconstruction in the Wild](https://proceedings.iclr.cc/paper_files/paper/2026/hash/fc657b7fd7b9aaa462f2ef9f0362b273-Abstract-Conference.html) | JOSH fits scene geometry, camera parameters and human motion jointly using contact constraints. | Use planted feet as a soft reference during standing. For walking, activate a contact penalty only during stance. Check how often it suppresses genuine shuffling or changes step-time variability. |
| **Long tracks** · [TAPTRv3: Spatial and Temporal Context Foster Robust Tracking of Any Point in Long Video](https://proceedings.iclr.cc/paper_files/paper/2026/hash/29906cbd165b78991da2c4dbabc2a04b-Abstract-Conference.html) | TAPTRv3 uses spatial context and visibility-aware attention to earlier frames to reduce drift in long tracks. | Compare against AllTracker and Lucas–Kanade on full 30 s trials, including brief occlusions. Look for drift or phase loss over time. A fourth tracker is worthwhile only if these errors affect the wearable endpoints. |

### Extensions if the question broadens

| Paper | What the authors did | How to use it here |
|---|---|---|
| **Gait** · [GaitSnippet: Gait Recognition Beyond Unordered Sets and Ordered Sequences](https://proceedings.iclr.cc/paper_files/paper/2026/hash/a9f2476534e588ca4f1b238267a7ff54-Abstract-Conference.html) | GaitSnippet learns identity from collections of short silhouette sequences at several time scales. | Adapt the snippet idea to consecutive, ordered strides. Retain side labels and every stride duration. Compare estimated within-person variability and symmetry with the worn IMUs. Identity recognition rewards different information. |
| **Visibility** · [Uncertainty Matters in Dynamic Gaussian Splatting for Monocular 4D Reconstruction](https://proceedings.iclr.cc/paper_files/paper/2026/hash/26300457961c3e056ea61c9d3ebec2a4-Abstract-Conference.html) | USplat4D uses uncertainty over time to propagate reliable motion cues to weakly observed parts of a dynamic reconstruction. | Test whether visible trunk sites can stabilize brief occlusions using a small anatomical graph. Report unfilled coverage as well. Borrowing sternum motion can erase real lumbar–sternum differences. |
| **Signal representation** · [TSPulse: Tiny Pre-Trained Models with Disentangled Representations for Rapid Time-Series Analysis](https://proceedings.iclr.cc/paper_files/paper/2026/hash/6572721b15834cb37599abec23b5784f-Abstract-Conference.html) | TSPulse separates temporal, spectral and semantic representations during masked time-series pretraining. | Use separate time and spectrum readouts to detect cases with good RMS but poor phase. Start with explicit features. Compare learned features only if they add held-out information beyond those features. |
| **Coordination** · [Building Massively Multimodal Foundation Models with Interaction-aware Mixture-of-Experts](https://proceedings.iclr.cc/paper_files/paper/2026/hash/3f7f788b479a26348605a9f97c465d22-Abstract-Conference.html) | This model uses time-delayed interactions between modalities to guide routing. Atlas lists the earlier title “Guiding Mixture-of-Experts with Temporal Multimodal Interactions”. | Try a much smaller version using video-derived relative lags between sternum and lumbar or paired shanks. Check whether lag or coherence error improves over independent routing. Correct clock errors before interpreting physiological lags. |

## ICLR 2027 listings

The supplied links use the 2027 venue. Titles here follow the Atlas records as screened on 22 December 2026. Author pages, preprints or dataset records accompany the venue records when available. Some OpenReview pages required browser verification. For those, the indexed submission abstracts and available public author materials informed the summaries. These are separate from the 2026 proceedings.

### Read first

| Paper | What the authors did | How to use it here |
|---|---|---|
| **Repair noisy tracks** · [ReLift: Dense 3D Tracking as Trajectory Repair](https://relift3d.github.io/) · [Record](https://openreview.net/forum?id=gxlA89KR39) | ReLift trains a geometry-only trajectory corrector on synthetic errors in lifting 2D tracks to 3D. The project page adds “Lifted” before “Trajectory Repair”. | Use your renderer to generate imperfect tracks with drift, missing frames, view bias and patch jumps. Train on synthetic trajectories and compare against a robust spline. Include stationary negatives and unseen waveforms to detect invented motion. |
| **Geometric consistency** · [GeoMVT: Rethinking Multi-View Point Tracking through Geometric Reasoning](https://atlas.scime.ai/paper/188707/geomvt-rethinking-multi-view-point-tracking-through-geometric-reasoning) · [Record](https://openreview.net/forum?id=Duy76BICen) | GeoMVT uses calibrated camera geometry during point matching and iterative trajectory refinement. Its 2D tracks support 3D reconstruction without a depth sensor. | Test geometry during tracking against the current late averaging of ground-plane displacements. Use true corresponding surface points or anatomical landmarks. Independent patch medians from opposite views need not be the same physical point. |

### Controls and evaluation

| Paper | What the authors did | How to use it here |
|---|---|---|
| **Timing** · [SyncTAP: Tracking Any Point from Unsynchronized Multi-View Videos](https://kaist-viclab.github.io/synctap-site/) · [Record](https://openreview.net/forum?id=rB5EnFgmGI) | SyncTAP jointly refines fractional camera offsets and corresponding 2D and 3D tracks. | Estimate camera offsets on a high-motion segment and transfer them to standing. Inject known timing shifts and plot phase error. This tests camera-to-camera timing. It leaves video-to-IMU synchronization as a separate validation problem. |
| **Clinical evaluation** · [Multi-perspective videos and 3D poses capturing multi-task Parkinson’s disease assessments and deep brain stimulation treatment effects](https://zenodo.org/records/22961644) · [Record](https://openreview.net/forum?id=qVSLfPnTVM) | TULIP-Bench compares geometric pose errors with clinically relevant movement-feature errors and includes multiple views, clinical ratings and within-person treatment comparisons. | Use the design to compare view counts and whether a geometric gain improves a clinical endpoint. Dataset files are restricted. With approved research access, test gait kinematics externally. The described pose and rating references cannot validate lumbar IMU waveforms. |
| **Confidence** · [REVAR3R: GAUGE-AWARE PERTURBATION UNCERTAINTY FOR FEED-FORWARD 3D RECONSTRUCTION](https://arxiv.org/abs/2610.07883) · [Record](https://openreview.net/forum?id=mBhT7xduiY) | ReVar3R aligns perturbed 3D reconstructions to a common similarity frame before using their spread to measure uncertainty. | Test leave-one-camera-out spread after one static registration per reconstruction. Fit registration from background or calibration targets only. Per-frame registration to the person could remove the very sway being measured. |

### Extensions if the question broadens

| Paper | What the authors did | How to use it here |
|---|---|---|
| **Limited labels** · [Touch-JEPA: Tactile Representation Learning from Hand-Object Video with Limited Tactile Supervision](https://arxiv.org/abs/2610.28519) · [Record](https://openreview.net/forum?id=HtIEqMh6Co) | Touch-JEPA masks corresponding hand-surface features across time and uses limited tactile supervision to learn physical measurements from video. | Transfer the training design to lumbar and sternum patches. Mask one view or short span and predict its motion from the others. Add worn supervision on training participants only. Compare against the same model without pretraining. |
| **Local evidence** · [SpaTAD: Preserving Spatial Structure in Temporal Action Detection](https://openreview.net/forum?id=sgWkDEomPy) | SpaTAD preserves location-specific temporal states until predictions are made, delaying spatial pooling. | Keep separate tracks for the left and right pelvis and upper trunk until you estimate translation and rotation. Test the difference against the current patch median, especially for lateral sway. |
| **Anatomical mapping** · [One for All: Generalist Foundation Model for Cross-Sensor Skeleton Representation Learning](https://arxiv.org/abs/2609.07078) · [Record](https://openreview.net/forum?id=ZWMESywrna) | SOfA maps skeletons with different joint definitions into a common set of learned slots. | Define an explicit correspondence table for RTMW-L landmarks, SMPL-X segments and the 15 sites first. Learned slots may help transfer to another skeleton. A joint still needs a segment-to-sensor offset and mounting rotation. |
| **Cyclic motion** · [CardiacState: Learning Cyclic Cardiac State through Predictive Video Pretraining](https://openreview.net/forum?id=8Sii4peZI1) | CardiacState learns a circular phase variable from echocardiography videos for cyclic state prediction. | For a gait study, use left and right stride phases to predict event times, retaining irregular cycle durations. Avoid imposing one repeating cycle on quiet sway or turns. |
| **Cross-modal fusion** · [Motion as Common Ground: Aligning Heterogeneous Sensing Modalities for Human Activity Recognition](https://openreview.net/forum?id=NWTA24g36c) | UniMotion aligns heterogeneous sensors in a time-by-joint representation and combines evidence using reliability and disagreement. | Use agreement between camera tracks and the body model as evidence for the quality of a particular site and time interval. Keep the wearable as a training target. Recognition accuracy alone would not establish waveform fidelity. |
| **Body baseline** · [HARMONI: Aligning Human and Scene Priors for Multi-View 4D Reconstruction](https://nstar1125.github.io/harmoni/) · [Record](https://openreview.net/forum?id=seepJ1Y01P) | HARMONI uses scene depth to place people, uses human keypoints to constrain scene scale, and merges views. | Use as a multi-view alternative to the single-view body fit, with the same simulator and feature code. Compare against conventional calibrated triangulation to distinguish the effect of extra views from the model. |
| **Moving tasks** · [PACT: End-to-End Learning of Human Pose, Contacts, and Forces from Video](https://arxiv.org/abs/2610.00451) · [Record](https://openreview.net/forum?id=6zIhJuWxmV) | PACT jointly estimates pose, contact and contact forces from monocular video with physics-based supervision. | For a walking or chair-rise extension, test if contact cues improve foot angular velocity and event times. Your worn IMUs do not directly supply ground reaction force labels. |
| **Sensor uncertainty** · [Modeling Uncertainty Propagation in 3D Morphable Models](https://arxiv.org/abs/2610.24646) · [Record](https://openreview.net/forum?id=YIgT41au2t) | CLUE propagates parameter uncertainty in a 3D morphable model to vertex uncertainty using an approximate closed-form calculation. | Propagate uncertainty to virtual sensor locations and compare it with residuals. Acceleration additionally depends on correlations across time. Compare to empirical camera-dropout estimates before claiming calibrated intervals. |
| **Gait transfer** · [GaitReader: From Large-Scale Healthy Gait Pretraining to Cross-Center Disease Recognition](https://openreview.net/forum?id=X14Hkjb4Ud) | GaitReader learns from healthy knee kinematics organized into cycles and tests disease recognition across centers. | A useful pattern for an external gait study. Compare a cycle representation learned from training participants against direct stride statistics. A model trained on knee kinematics does not validate trunk sway. |
| **Clinical interpretation** · [FoGConcept: Identifying Interpretable Movement Concepts for Freezing-of-Gait Detection from Multi-Scale IMU Signals](https://arxiv.org/abs/2611.28262) · [Record](https://openreview.net/forum?id=zIwd356WGa) | FoGConcept extracts interpretable movement patterns from a multiscale wearable freezing-of-gait model and checks them with experts. | Use the evaluation idea to ask whether virtual and real signals preserve the same starts, steady steps and pivot turns. Your current freezing index is a signal ratio and does not provide episode labels. |
| **Mount mismatch** · [Rethinking Spatial Alignment in UDA for Wearable Multivariate Time Series: A Diagnostic Analysis and a Simple Remedy](https://openreview.net/forum?id=hNnDfhjmQx) | This paper studies changes in sensor-channel correspondence across users, placements and devices, and learns a channel alignment for domain adaptation. | Stress-test fixed anatomical mappings under plausible mount rotations. Keep learned or fitted channel alignment secondary. An unconstrained remapping can hide the sign error that matters here. |

## Screening scope

| Venue index | All areas | Video | Action recognition within Video | 3D vision |
|---|---:|---:|---:|---:|
| [2026](https://atlas.scime.ai/venues/iclr-2026) | 5,358 | [247](https://atlas.scime.ai/venues/iclr-2026/video) | 12 | [208](https://atlas.scime.ai/venues/iclr-2026/3d-vision) |
| [2027](https://atlas.scime.ai/venues/iclr-2027) | 10,876 | [721](https://atlas.scime.ai/venues/iclr-2027/video) | 36 | [494](https://atlas.scime.ai/venues/iclr-2027/3d-vision) |

I matched the Scime Atlas venue records to indexed OpenReview abstracts in [Paper Copilot](https://github.com/papercopilot/paperlists). I ran title and abstract searches across the 20 areas for motion recovery, inertial sensing, clinical gait, tracking, action boundaries, temporal structure and related methods. I inspected likely matches and read selected full papers, including Trace Anything, QuaMo, DenseWarper, CurvSeg, GaitSnippet, JOSH, HiMAE, RobustSpring and TAPTRv3. The counts describe **automated title and abstract screening**. Full-text reading was selective. Venue labels reflect the Atlas snapshot. The 2026 shortlist uses final proceedings records.

The [CSV index](iclr_screening.csv) has one row per Video or 3D vision record across both years, plus nine selected entries from other areas. Filter **Atlas topic** for Action recognition or **Atlas area** for 3D vision. **Start** indicates a core method idea, **Control** an evaluation or comparator, **Extension** an optional direction, and **Screened** a record outside the annotated shortlist. Automatic tags are keyword matches and may be empty or incidental. Titles and record links are included for independent inspection. Do not add the action-recognition count to the video count.

**Scope limits.** This targeted ICLR review leaves the wider novelty search across medical engineering and biomechanics open. The records include methods designed for identity, recognition, forecasting, synthesis and IMU-to-pose estimation. The shortlist favors methods that could recover the observed person’s motion, separate measurement errors, or test a clinically meaningful outcome. I would keep generation and fall classification secondary until the reconstructed signals pass the paired tests above.
