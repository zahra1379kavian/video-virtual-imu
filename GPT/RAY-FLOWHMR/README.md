# Does Ray-Flow HMR improve the virtual accelerometers?

**Keep GVHMR and the current router.** Using the paper's camera rays to smooth depth lowered walking acceleration error by 11%. Ordinary 3D smoothing lowered it by 19%. The most useful finding for the body model was that smoothing just the pelvis translation achieved the same 11% reduction while keeping every sensor attached to its body segment. The camera calculation added no clear benefit.

## What the paper changes

[Ray-Flow HMR, §3.2 and equations 5, 8 and 9](40758_Ray_Flow_HMR_Probabilist.pdf#page=4) samples 2D joints, chooses depths along their camera rays, then uses learned inverse kinematics to reconstruct a body. A point moving along its ray stays at exactly the same image location. A depth error can therefore be invisible in the image and still affect a virtual accelerometer. For example, a 2 mm sinusoidal position error at 5 Hz gives a peak acceleration error of about 1.97 m/s² before filtering.

[Table 3](40758_Ray_Flow_HMR_Probabilist.pdf#page=9) supports using rays for single-image reconstruction. [Table 1](40758_Ray_Flow_HMR_Probabilist.pdf#page=8) includes the best of 100 samples chosen using the true pose. That result does not tell us which sequence to use at inference. Position errors after alignment also leave open whether a method preserves metric displacement, sensor orientation and the timing of a step. The paper has no worn-IMU or video continuity benchmark.

The [study router](../../results/tables/route_shares_by_task.csv) uses the body estimate for every accelerometer during walking, Timed Up and Go (TUG) and 360° turns. I tested the paper's geometry there. I used cached GVHMR, WIMUSim and RTMW-L results. I did not run the authors' flows or inverse kinematics, train a new network or rerun video inference. Quiet standing uses a different reconstruction for most sites and was outside this comparison. Gyroscope readings stayed fixed.

## What I tested

1. [Fit one camera per clip](rays.py) to the source view's 12 shoulder-to-ankle landmarks and the matching simulated joints. Use the [study's approximate intrinsics](../../sensor_reconstruction/track_fusion/tracking/camera_geometry/geometry.py), robust perspective pose fitting and every third frame for a separate reprojection check. Median validation errors were 15–16 pixels. All 898 fits passed. The resulting rays approximate the viewing directions.
2. [Smooth positions](rays.py) with a fourth-order, forward-backward 3 Hz Butterworth filter on the simulator clock. I chose 3 Hz as a test setting inside the study's 0.1–6 Hz scoring band. This extra temporal filter is my adaptation. For each position `x`, unit viewing ray `u` and smoothed position `s`, the depth-only estimate is `x + u * dot(u, s - x)`. This preserves the **body estimate's projected pixels** under the fitted camera. Actual sensor locations are unobserved. The 2D detections enter only the camera fit.
3. [Resimulate acceleration](smoke.py) by differentiating twice before cropping, applying gravity and rotating into the original sensor frame. The unmodified replay matched all archived virtual accelerations within 3 × 10⁻¹¹ m/s². One recovered TUG clip used the epoch-based rate to reproduce the simulation. All routed accelerations equaled the body output exactly. No worn acceleration was used to generate a correction.

The per-sensor version can change distances between sensors. In the pelvis-only version, one translation moves the entire body, preserving all relative positions and orientations. Both versions were compared with identical filters free to operate in all three directions. Two additional controls used the directions perpendicular to the rays and the dominant horizontal direction of pelvis travel.

## Recorded signals

The pilot used 25 clips from five development participants. The evaluation used 897 clips from 35 other people, covering 13,455 sensor–clip pairs. One additional TUG clip was too short for the study's 2.5 s minimum. Values are average three-axis acceleration RMSE in m/s² against worn IMUs. Lower is better.

| Task | People / clips | Current | Each sensor along its ray | Each sensor in 3D | Pelvis along its ray | Pelvis in 3D |
|---|---:|---:|---:|---:|---:|---:|
| Walking | 35 / 792 | 3.702 | 3.294 | 3.015 | 3.403 | 3.294 |
| TUG | 34 / 72 | 3.611 | 3.265 | 3.087 | 3.391 | 3.269 |
| 360° turn | 33 / 33 | 1.738 | 1.606 | 1.495 | 1.652 | 1.600 |

![Paired change in walking error by sensor group](walking.png)

Dots show mean changes across people and bars show paired 95% bootstrap intervals. The middle panel measures absolute error in RMS acceleration. The right panel gives each waveform the original virtual signal's RMS for that sensor and clip. Each panel has its own horizontal scale.

- **Is there a benefit from the ray constraint?** During walking the ray correction moved sensors by only 2.86 mm on average, with less than 2 × 10⁻¹² pixels of reprojection change. RMSE fell for all 35 people. The mean change was −0.408 m/s² (95% interval −0.466 to −0.359). Unconstrained 3D smoothing moved projections by 0.94 pixels on average and had lower RMSE for all 35. Even smoothing along a single camera-free direction of travel scored 3.262, slightly better than rays at 3.294.
- **Did the waveform improve or get smaller?** Once the original virtual amplitude was restored, the walking improvement shrank from 0.408 to 0.028 m/s² for the ray method. Smoothing the pelvis in 3D retained a 0.079 m/s² gain (0.063 to 0.094) and reduced average absolute amplitude error from 1.370 to 1.061 m/s². Thigh amplitude error increased from 1.198 to 1.430 m/s² even with pelvis-only smoothing.
- **Why avoid filtering every site by default?** The feet already had too little acceleration while walking. Mean foot RMS was 6.38 m/s² measured, 5.72 current, 5.07 along rays, 4.25 with per-sensor 3D smoothing and 5.77 with pelvis-only 3D smoothing. A smaller signal can score better even as the estimated impact gets weaker.

## Do gait measures improve?

I kept the study's phase labels, gyroscopes, orientations and [stride extraction settings](../../movement_features/main_code/imu_feature_math.py) fixed. Each comparison uses per-foot, per-clip means of accepted straight strides and gives each person equal weight. Worn estimates provide the reference. They are algorithmic estimates without independent ground truth.

| Foot acceleration used | Paired foot–clip means | Speed MAE (m/s) | Stride length MAE (m) |
|---|---:|---:|---:|
| Current | 548 | 0.166 | 0.175 |
| Along the ray | 546 | 0.157 | 0.160 |
| All three directions | 525 | 0.150 | 0.160 |
| Direction of travel | 550 | 0.156 | 0.157 |
| Pelvis only in 3D | 540 | 0.157 | 0.170 |

**Coverage matters.** The worn IMUs provided 1,032 foot–clip means. Counts show availability for each method. Errors use the same 511 foot–clip means from 33 people available to all six variants including pelvis depth. The current and worn feature calculations matched the stored study values within 10⁻⁸.

**Same stride intervals.** After seeing the changes in coverage, I [repeated integration](fixed_strides.py) on all 548 original paired foot–clip means from 34 people, holding the original virtual stride endpoints and acceptance decisions fixed. Speed error went from 0.168 to 0.158 m/s with either rays or ordinary 3D smoothing. Stride length error went from 17.47 cm to 15.81 cm with rays and 15.55 cm with ordinary smoothing. Ordinary smoothing reduced length error for 30 of 34 people, by 1.92 cm on average (95% interval 1.31 to 2.52 cm). This diagnostic retains the original virtual intervals even when a changed signal would fail a stride quality check.

**Recommendation.** For a body-consistent candidate, test smoothing pelvis translation in 3D before differentiating. For a feature-only candidate, retain the existing foot signal for detecting stationary intervals and test smoothed positions for stride integration. Keep the current defaults pending independent validation of amplitude, contact timing and stride quality. The results are exploratory, including the follow-up and comparisons across many sites.

## Reproduction

Use the [study paths and environment](../../docs/reproduction.md). The runner defaults to the existing lab caches and analysis Python. It reads the stored trials and writes only aggregates. From the repository root, run

```bash
bash GPT/RAY-FLOWHMR/run_local.sh --development --output GPT/RAY-FLOWHMR/work/pilot
bash GPT/RAY-FLOWHMR/run_local.sh --workers 8
bash GPT/RAY-FLOWHMR/run_local.sh --fixed-strides --workers 8
python -B GPT/RAY-FLOWHMR/plot.py
```

The plot requires Times New Roman. The geometric tests run without the study data using `python -B -m unittest discover -s GPT/RAY-FLOWHMR -v`. The [study scorer](../../sensor_reconstruction/track_fusion/experiments/reconstruction/study/followup.py#L107) fits a proper axis rotation on the opposite half of each filtered clip. There is no fitted lag. Waveform results average sites within each clip, clips within person, then people. Intervals use 5,000 paired participant resamples without adjustment for multiple comparisons.

[Signal scores](scores.csv) · [Paired changes](paired.csv) · [Camera and replay checks](coverage.csv) · [Gait](gait.csv) · [Fixed intervals](fixed_strides.csv) · [Versions and hashes](verification.json)
