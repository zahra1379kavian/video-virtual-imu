# Can SyncTAP improve the virtual IMUs?

**Keep the current reconstruction and router.** A small part of SyncTAP was useful for checking camera timing during movement. It made the same feet line up better across cameras. Neither the walking nor the standing accelerations showed a clear improvement against worn IMUs.

## What changed in the experiment

The [paper, sections 3.2–3.3](20150_SyncTAP_Tracking_Any_Poi.pdf#page=4) exploits a simple constraint. Once camera A sees a landmark, camera geometry tells us a line where it should appear in camera B at the same instant. If the landmark moves across that line, its speed and acceleration tell us how far to move B's clock. Motion along the line, or very little movement, gives weak timing evidence.

The [study](../../Report.pdf#page=13) already aligns views using recorder clocks. I tested a small additional shift around each existing offset. I kept the reference camera, video-to-IMU alignment, body pose, tracking results, calibration and routing choices fixed. No worn samples entered the timing fit.

- **EpiInit** implements the paper's pairwise quadratic estimate (Eqs. 1–2), first-order fallback, motion filtering and direction-weighted histogram. With one reference pair, a multi-camera graph solve is unnecessary. I used only accepted direct [camera fits](../../sensor_reconstruction/track_fusion/tracking/camera_geometry/geometry.py). The study estimates these fits from moving joints with approximate intrinsics and recorder timing. The fits may contain errors and already use some of the same recordings.
- **Sampson** evaluates the geometric mismatch in Eq. 4 at nine offsets, then interpolates around the best one. It uses an 8-pixel Huber threshold and a common set of visible points. This is a separate geometry-only comparison. [Table 30](20150_SyncTAP_Tracking_Any_Poi.pdf#page=33) shows why this shortcut can perform differently from the learned EpiRef module.
- **Velocity** is a local control based on the [existing camera timing experiment](../../sensor_reconstruction/track_fusion/experiments/reconstruction/camera_timing/estimate_clock_offsets.py). It compares vertical velocity and speed using median correlation. It shares the joint set, smoothing and local search range with this experiment. The original script uses a broader search and different filtering.
- **Reversed** applies the same EpiInit correction with opposite sign. This checks whether fractional interpolation alone explains better landmark agreement. I added this control and the walking IMU replay after seeing the first landmark and standing results.

I used the cached RTMW-L joint coordinates. The [AllTracker output](../../sensor_reconstruction/track_fusion/tracking/tracker_benchmark/tracker_pilot.py) summarizes motion within anatomical regions. It lacks a shared identity for each individual patch point across views. The [full model](20150_SyncTAP_Tracking_Any_Poi.pdf#page=39) requires multi-view queries, camera parameters and depth. I did not train or run the learned tracker, EpiRef or attention layers. These results apply to the timing adaptations.

## Results on the study data

![Change in landmark mismatch and acceleration error with EpiInit](comparison.png)

Lower is better. The plot shows paired changes divided by the observed baseline mean. Lines show 95% bootstrap intervals for the changes, using the same fixed denominator. Each person has equal weight. The walking acceleration comparison uses the optional track correction branch. The study’s routed walking output uses the body estimate.

| Measurement | Recorder timing | EpiInit | Mean change with 95% interval |
| --- | ---: | ---: | ---: |
| [Held-out foot mismatch](walking.csv), 15 people | 5.072 px | 4.623 px | −0.449 [−0.726, −0.225] px |
| [Walking acceleration RMSE](walking_imu.csv), 186 clips, 17 people | 6.418 | 6.439 | +0.021 [−0.008, +0.069] m/s² |
| [Standing lumbar acceleration RMSE](standing.csv), 69 clips, 34 people | 0.054593 | 0.054581 | −0.000012 [−0.000039, +0.000006] m/s² |
| Standing only where transfer applied, 30 clips, 16 people | 0.066192 | 0.066162 | −0.000030 [−0.000088, +0.000011] m/s² |

**Walking landmarks.** Of the 35 evaluation walkers, 17 had an accepted pair among the available views. I estimated the shift on shoulders through ankles in the first half of each full recording, with a one-second margin on each side of the midpoint. I evaluated heels and toes only in the second half. Two recordings lacked 60 usable foot observations. For the remaining 15, the median absolute correction was 15.51 ms. Mean mismatch fell by **8.85%**, improving for 13 people. Reversing the shift raised it to 5.620 px. The Sampson and velocity controls scored 4.631 and 5.549 px. Mismatch is each person's median square root of Sampson error, then averaged across people. It measures consistency with the rig. It cannot establish true 3D accuracy or heel-strike timing. The signed vertical image velocity correlation was negative on average (−0.792 to −0.797). For this diagnostic the CSV column `improved` simply counts increases in signed correlation. Viewpoint changes make the sign hard to interpret.

**Known delays.** In [102 perturbations](injections.csv) across 17 walks I added ±0.5, ±1 or ±2.5 frames to B's timestamps before resampling. The mean absolute errors in recovering the *added shift* were 0.18, 0.12 and 0.38 ms respectively. This is a sensitivity check. It subtracts the original estimate, so a persistent camera calibration bias cancels too. The corrected times still differed from the original recorder reference by about 15 ms on average. There is no independently verified absolute synchronization error here.

**Walking IMUs.** The [router](../../results/tables/route_shares_by_task.csv) selected the body estimate for every walking accelerometer. To give timing a chance to help, I replayed the [track correction](walking_imu.py) on every eligible clip starting in the second half, shifting the non-reference camera during interpolation before the 3D solve. I held its spatial projection and scale fixed. The original branch matched the archived accelerations exactly. I scored 2,790 sensor–clip pairs, averaging 15 sites per clip, then clips per person. The timing correction helped 11 of 17 people, but larger losses elsewhere raised the mean error slightly. Reversed timing scored 6.404 m/s². The actual routed estimate scored **3.735 m/s²** and was unchanged by this experiment.

**Standing IMUs.** Quiet standing alone supplied enough usable timing evidence to change only [4 of 69 clips](standing_support.csv). I therefore tested transferring the median residual from [movement recordings](motion_support.csv) of the same participant and camera pair. This assumes residual clock error persists across recordings. Each standing recording retained its own original offset. Unmatched views kept their original timestamps. I shifted the available AllTracker paths before [fusion and noise suppression](../../sensor_reconstruction/track_fusion/experiments/reconstruction/study/reconstruct_virtual_imus.py#L136). The unchanged replay matched the saved lumbar waveform within 10⁻⁷ m/s². Transfer helped eight people, hurt eight and left 18 unchanged. Correlation changed from 0.42310 to 0.42300. For scale, a 16 ms shift is under 3 degrees of phase for 0.5 Hz sway. Small changes in slow signals are plausible even when the timing correction is real.

## Reproduction and scope

Run from the repository root. The four numerical tests need NumPy and SciPy. The study replay needs the [lab inputs](../../docs/reproduction.md), including the original HDF5 pose files, videos for frame dimensions, camera rigs, AllTracker cache, stored reconstructions and aligned IMUs. The runner uses the local study paths unless overridden. The plot requires Times New Roman.

```bash
python -B -m unittest discover -s GPT/SYNCTAP -v
bash GPT/SYNCTAP/run_local.sh
MPLBACKEND=Agg ~/fall_project/.venv/bin/python -B GPT/SYNCTAP/plot.py
```

[Timing code](timing.py) · [Study replay](smoke.py) · [Walking replay](walking_imu.py) · [Runner](run_local.sh) · [Numerical tests](test_timing.py)

- I used a 30 Hz grid, a 7-frame quadratic Savitzky–Golay filter and a ±4-frame search around the recorder. The geometric fits require at least 60 joint observations over at least 15 frames, with motion of at least 2 native pixels/frame in view A. EpiInit also requires that speed in B, at least 1 pixel/frame normal to its epipolar line and an absolute cosine of at least 0.25. I used 0.25-frame histogram bins, 0.5-frame Gaussian smoothing, a parabolic peak and up to four iterations. These are experiment choices. An unusable fit falls back to recorder timing.
- The [study scoring](../../sensor_reconstruction/track_fusion/experiments/reconstruction/study/standing_calibration.py#L95) uses a 0.1–6 Hz filter and a rotation fitted on the opposite half of each valid clip. The lumbar tilt gain of 1.95291 comes from five separate development participants. Standing scores average clips within eye condition, then conditions within person. The intervals use 5,000 paired participant resamples with seed 20150. These are exploratory comparisons on the existing cohort. Adjacent frames and clips do not count as independent people.
- The run used Linux x86-64 CPUs, four workers for walking, Python 3.10.12, NumPy 1.24.4, SciPy 1.15.3 and pandas 2.3.3. The main pipeline was at revision `ea1be3e`. Only aggregate outputs are stored here. [Run hashes](run.sha256) identify the input catalogues, camera fits, calibration table, paper, scripts and aggregate tables.
