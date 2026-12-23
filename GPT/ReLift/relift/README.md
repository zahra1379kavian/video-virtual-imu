# Can trajectory repair recover the motion a lumbar IMU measures?

**A four-level assessment of [ReLift, v1, Singer et al.](../../GPT/ReLift/2610.42136v1.pdf) for [From Video to Virtual IMUs for Human Motion Assessment](../../Report.pdf)** · 23 December 2026

**My recommendation is to test which departures from a single ankle pivot can be measured from video.** Keep the current moving-task pipeline and use the sign-corrected, full-force standing model with unit gains as the main research baseline. The strongest idea from ReLift is to specify exactly what a good initial estimate misses and train on realistic examples of that error. For this project, a physically plausible trajectory can still fail to reproduce the two measurements made at the same body site.

I derived a test using the existing paired IMUs. On 66 standing clips from 34 people, the minimum joint error under the single-pivot assumption rose from 1.7% below 0.5 Hz to 33.0% at 1–1.5 Hz, using the coefficient metric defined below. The worn sternum IMU shared some of the lumbar discrepancy. The existing video patches recovered little of it. A small correction improved both waveform fits slightly and left mean sway-frequency error essentially unchanged. **This identifies a research question and a strong negative control. It does not yet establish a better balance measurement.**

| Level | Decision | Decisive comparison |
|---|---|---|
| 1 · Complete method | Low priority. A benchmark for occluded shoes during walking is defensible. | Full pipeline versus its own uncorrected lift and the smoothed body model at equal gait-event coverage |
| 2 · Components | Test a small, body-initialized correction in moving tasks. Keep masks, geometry, clean-input controls and signal-specific supervision. | Additional benefit beyond the same smoothing, gain, support and uncorrected tracks |
| 3 · Principle | Strong transfer. Simulate the errors in the actual camera-to-sensor measurement process. | Transfer to unseen motion, cameras and trackers without changing the model |
| 4 · Extension | Highest scientific value, with a real risk that the necessary information is missing. Separate model error from tracker error. | Predict the part of the paired measurement a pivot cannot express and improve a prespecified balance outcome |

[New standing diagnostic](pivot_results.csv) · [Balance outcomes](endpoint_results.csv) · [Moving-task results](blend_results.csv) · [Figure](pivot.png) · [Reproduction](#reproduction)

## Which claims are already supported?

### What ReLift measured

The [method, pp. 4–6](../../GPT/ReLift/2610.42136v1.pdf#page=4) decomposes monocular tracking into frozen 2D correspondence, frozen geometry, and learned geometric repair.

- **Lift, Eq. 1.** With $q=K_t^{-1}\tilde u$, the unit direction is $d=R_t q/\|q\|$, range is $r=Z_t(u)\|q\|$ and the point is $y=o_t+rd$ in frame-zero coordinates. Optical depth and range differ off axis. The tracker supplies a subpixel ray, while depth is looked up at the nearest pixel. Mask nonpositive range and low visibility. Appendix A.1 uses visibility above 0.85 for AllTracker and 0.65 for CoWTracker. The latter threshold was calibrated on training windows. Visibility and localization confidence are separate channels.
- **Representation, Eqs. 2, 3 and 7.** Divide by median reference depth $s$, interpolate bounded gaps, and hold the final point after its last observation. With anchor $a_i=y_{0i}/s$ and initialized displacement $b=\bar x-a_i$, the 14 inputs are $[b,mb,m,g_{gap},md,o_t/s]$. The implementation caps gap distance at 40 frames and scales it to $[0,1]$. It groups four frames, projects the concatenation and adds sinusoidal time features and an MLP over sinusoidal anchor features. Both the filled value and the indication of what was actually observed are available.
- **Correction, Eq. 4.** Eight temporal and across-track attention blocks, width 384, six heads, 19.1 M parameters. A zero-initialized head returns unrestricted XYZ residuals $\hat x=s(\bar x+\Delta)$. Visibility scores pass through unchanged. Factorization costs $O(PN^2+NP^2)$ per block for $P$ tracks and $N$ chunks. Training uses 512 tracks per sample and 48, 68 or 84 frames. Inference randomly groups 1,024 tracks. Permutation equivariance does not imply independence of the other tracks in the group.
- **Training, Eqs. 5 and 8.** On clean PointOdyssey annotations, $d=Qd^*$ and $r=r^*\exp(\epsilon)$, with clipped log-range error $\epsilon=f_t+b_t^\top\delta_{ti}+\beta_{ti}+\eta_{ti}+j_{ti}$. Terms give shared flicker, spatial tilt, per-track bias, white noise and sparse jumps. There are also moving occluders, dropouts and false-visible observations assigned occluder depth. They keep camera centres fixed under corruption and do not simulate camera-pose errors or persistent identity switches. No images or provider outputs are needed for this training. Appendix A describes 100 training scenes, 6,137 windows, eight validation scenes and 150,000 AdamW steps.
- **Objective, Eq. 6.** For $e=(\hat x-x^*)/[s\max(\|a_i\|,0.3)]$, minimize $\langle\|e\|^2\rangle_w+4\langle\|e_t-e_{t-1}\|^2\rangle_w$. The two weighted means have their own denominators. $w=(1+3\mu_i)(2-m_{ti})$ gives moving tracks four times the weight and missing samples twice the weight. The training motion flag is displacement over 5 cm anywhere in the cached window. The second term matches steps at the sampled stride, without division by elapsed time. It penalizes error in motion, so genuine target changes are allowed.

| Paper evidence | Implication here |
|---|---|
| [Tables 1–2, Figs. 3–5](../../GPT/ReLift/2610.42136v1.pdf#page=7). On 199 WorldTrack clips in four equally weighted datasets, CoWTracker + 4RC gives 89.01 all-point and 86.95 dynamic APD3D. APD3D averages percentages within distance thresholds. The best earlier means were 86.94 and 83.91 from different systems. Against 4RC itself the dynamic difference is 5.35 points. | Those comparisons change the tracker too. The cleaner correction comparison for CoWTracker + VGGT-Ω is 84.9 → 87.5 all, 82.3 → 85.8 dynamic and 71.6 → 80.8 on occluded point-frames. Ground-truth occlusion and the model mask can differ. |
| [Tables 2 and 12](../../GPT/ReLift/2610.42136v1.pdf#page=22). For that pair, removing wrong-surface corruption leaves 85.5 all and 74.0 occluded. Removing correlated noise leaves 87.3 and 80.2. Removing generated gaps leaves 87.5 and 80.6. White noise alone gives 85.5 and 73.3. | The compelling signal is learning to correct plausible but wrong observations. Natural occlusions remain throughout, and deleting synthetic occluders also changes false visibility. There is no clean estimate of the value of missingness alone. |
| Figs. 5–6. On AllTracker + DA3 and AllTracker + VGGT-Ω, mean gains from simulated training are +1.6 and +2.0. Training on DA3-generated lifts gives −0.9 and −1.6, on VGGT-Ω lifts −5.1 and −5.7. Simulated training still wins on the matched 3,890 windows. | Strong argument to compare corruption models. Provider training here uses synthetic scenes and aligned targets. It does not establish that simulation dominates paired human measurements. |
| [Appendices B–D](../../GPT/ReLift/2610.42136v1.pdf#page=17). WorldTrack uses 84 frames, first-frame-visible queries and thresholds of 0.1, 0.3, 0.5 and 1 m after separate per-clip similarity fits for All and Dyn. With scale-only alignment, correction still helps all six lifts. Mean aligned endpoint error for the top configuration is 0.149 m. On 50 dense 24-frame Kubric clips it scores 84.88 all versus 85.33 for 4RC, and 80.66 versus 78.81 dynamic. | Geometry and alignment matter. The scene-level endpoint error cannot establish lumbar precision. Native CoWTracker's 78.75 all-point APD2D exceeds 77.27 for its 4RC-based 3D reprojection. That gap includes the projection cameras. Reprojection through the lifting camera cannot validate range. |
| Tables 13–15 and Fig. 7. Masking rays helps occluded ADT by about 8 points, with mixed sub-point effects elsewhere. Four-frame chunks beat one and are about three times faster for correction. Eight are faster still with a small accuracy loss. Small track groups hurt. AllTracker + VGGT-Ω takes 7.3 s versus 31.8 s for 4RC at nominal 512². The best 4RC-based configuration takes 40.4 s. | A four-frame token spans about 0.4 s at the project's 10 Hz tracking rate. It still predicts every frame. Neither the attention context nor the speed advantage can be assumed for sparse anatomical patches. The visual examples in Figs. 4, 8 and 9 show coherent paths, without measuring acceleration, angular rate or subject-level features. |

**Why Eq. 6 is insufficient for this endpoint.** With constant weights, a sinusoidal position error at digital frequency $\Omega$ has loss multiplier $1+16\sin^2(\Omega/2)$. A second difference instead has squared gain $16\sin^4(\Omega/2)/\Delta t^4$. The moving solver uses two successive centered gradients, whose interior squared gain is $\sin^4(\Omega)/\Delta t^4$. In continuous time, 1 mm of error at 2 Hz produces 0.158 m/s² peak acceleration error before filtering. The same position error at 0.25 Hz produces 0.00247 m/s². A 1° tilt error alone can contribute about 0.17 m/s² through gravity. Both position errors are far inside the paper's tightest threshold. Also, the 5 cm training flag would downweight most quiet sway relative to larger motion.

### What this repository had already tested

Five fixed cameras record at 30 fps and 15 worn sensors at approximately 128 Hz. GVHMR fits one view, WIMUSim simulates mounted sensors and AllTracker measures local image motion across usable views. The [moving solver](../../sensor_reconstruction/track_fusion/experiments/reconstruction/motion_fusion/fuse_body_and_tracks.py) estimates a 3D correction to the body and a separate change to a neighbouring-site vector in four frequency bands. An unsupported correction can jump to zero. Changing camera support can change the rank of the solve. The [router](../../results/tables/route_shares_by_task.csv) selected the body for every TUG and 360° acceleration and gyro decision. The movement rule essentially matched the [learned router](../../results/tables/reconstruction_selection.csv).

The report, the [earlier ReLift pilot](../../GPT/ReLift/README.md) and the latest code represent different stages of the project.

- **Earlier moving pilot.** [Masking the three 30 Hz samples on each side of a camera-support change and filling gaps](../../GPT/ReLift/moving.py) lowered aligned TUG acceleration RMSE from 4.729 to 4.164 m/s², against body 3.611. Filling gaps alone scored 4.610. During turns, a 4 Hz low-pass on corrections scored 2.609, better than masking at 2.657, still behind body at 1.738. This was a deterministic adaptation.
- **Earlier standing pilot.** A [60,104-parameter 2D analogue](../../GPT/ReLift/repair.py) worked before the patch median, using simulated points, two attention blocks and 2,000 steps. [Synthetic position error](../../GPT/ReLift/verification.json) fell from 0.0786 to 0.0339 crop pixels on corrupted inputs, but repair introduced 0.00958 pixels on clean inputs. [Visibility](../../GPT/ReLift/tracking.csv) rejected only 1,985 of 1,690,308 non-reference lumbar observations in usable patches. All 930 missing lumbar steps remained, including the effect of windows with insufficient seeds. These flags leave the actual false-correspondence rate unknown.
- **Earlier standing outcome.** [Archived results](../../GPT/ReLift/paired.csv) show 0.05459 → 0.05431 m/s² aligned lumbar RMSE over 69 clips. Mean-frequency MAE was 0.19129 → 0.19135 Hz in 32 people with paired eye conditions. A Gaussian filter lowered waveform error further but worsened frequency error for 31 of 32. The authors' complete 3D model has not been evaluated here.
- **More recent mechanics.** The [updated standing code](../../sensor_reconstruction/track_fusion/tracking/motion.py#L280) and [analytic rerun](../../fix_problems_in_algorithm/README.md) already address sign, translation and common orientation. In that rerun, unit-gain full force gave mean-frequency MAE of 0.108/0.151 Hz eyes open/closed versus 0.207/0.268 for legacy tilt. The results use the full extractor and its own eligibility. The older pilot's effect cannot be carried over to this model. Another [local analysis](../geomvt/README.md) found that a condition-specific constant was competitive on matched windows, and that bands above the 2 Hz motion taper matter for a 3.5 Hz feature.

## New exploratory checks on the paired recordings

I used the existing study caches. No video model was retrained. The five development participants determined the fitted coefficients. All intervals in this section are paired or single-estimate 95% percentile bootstrap intervals over evaluation participants, 5,000 draws, fitted coefficients held fixed. No multiplicity adjustment. Participants have been studied repeatedly, including during design of this analysis. Independent confirmation requires fresh recordings. Historical clock alignment used worn data during other movements [as described in Appendix A.1](../../Report.pdf#page=13). No new lag was fitted.

### Does a smaller contribution from repaired tracks help movement?

I mixed acceleration signals as $a_\alpha=(1-\alpha)a_{base}+\alpha a_{repair}$. For each task and baseline, the five development clips chose $\alpha$ from 0 to 1 in steps of 0.1 by aligned RMSE. The second baseline uses the [existing 3 Hz filter on each sensor's 3D position](../../GPT/RAY-FLOWHMR/README.md) before simulation. The gain control gives the baseline waveform the mixture's RMS at each site and clip, using video alone. All entries are m/s².

| Task and base | People / clips | Track weight | Base | Gain control | Mixture | Mixture minus gain control |
|---|---:|---:|---:|---:|---:|---:|
| Timed Up and Go (TUG), body | 34 / 72 | 0.3 | 3.611 | 3.536 | 3.553 | +0.0169 [−0.0023, 0.0409] |
| 360° turn, body | 33 / 33 | 0.2 | 1.738 | 1.695 | 1.693 | −0.0018 [−0.0142, 0.0097] |
| TUG, smoothed | 34 / 72 | 0.1 | 3.087 | 3.073 | 3.055 | −0.0185 [−0.0263, −0.0108] |
| 360° turn, smoothed | 33 / 33 | 0.1 | 1.495 | 1.477 | 1.471 | −0.0058 [−0.0108, −0.0008] |

**Interpretation.** A little track information may contribute beyond an amplitude change after smoothing. How much comes from repair itself? Against the same smoothed mixture with **unrepaired** tracks, the differences were −0.0144 [−0.0312, 0.0005] for TUG and −0.0042 [−0.0070, −0.0019] for turns. Both development fits chose 0.1 even with unrepaired tracks. Blending the unfiltered body back into the smoothed body was also worse than adding repaired tracks. These are small differences. Neither this mixture nor per-site smoothing enforces a common rigid-body motion. Clinical timing or peak-speed benefits remain untested.

[Code](blend.py) · [All contrasts](blend_results.csv). I reproduced archived body, smoothed and repaired means within $10^{-7}$ m/s². The score uses the longest common valid interval of at least 2.5 s, a 0.1–6 Hz filter and a proper rotation fitted on the other half of the clip, with no scale fitting. One of 73 TUG clips was too short. Average sites within clip, then clips within person. Fixed-axis changes versus the smoothed base were −0.0268 and −0.0216 m/s² respectively. The gain and unrepaired controls were follow-up analyses.

### What could perfect trajectory repair still miss in standing?

**Derivation for this project.** Consider small horizontal lean $\theta=(\theta_{AP},\theta_{ML})$, horizontal lumbar displacement $x$, and lever height $h$. In the study's forward, left, up convention, let $a$ denote horizontal specific force and $r=(\omega_{left},-\omega_{forward})$ the corresponding angular rates. With negligible yaw coupling and a fixed neutral mount,

$$
a=\ddot x-g\theta,\qquad r=\dot\theta,\qquad d=x-h\theta.
$$

The single-pivot model imposes $d=0$. Even perfect tracking of $x$ cannot change that restriction. To test it without numerically differentiating a worn signal, choose a smooth test function $\psi$ with $\psi,\psi',\psi''$ zero at both ends. Integration by parts gives

$$
A=\int \psi' a\,dt,\qquad
B=\int (g\psi-h\psi'')r\,dt,\qquad
Y=A-B=\int\psi''' d\,dt .
$$

In detail, $\int\psi'\ddot x=\int\psi'''x$, $-g\int\psi'\theta=g\int\psi r$, and $h\int\psi''r=-h\int\psi'''\theta$. Both sides therefore have the same physical units. Constant or linear drift in the motion is invisible to this contrast. Recovering $Y$ alone cannot uniquely recover $x$ and $\theta$.

For each band, stack the complex coefficients over both horizontal axes. A linearized pivot must predict the same coefficients $Z$ for $A$ and $B$. Even allowing **any** common array,

$$
F=\min_Z\frac{\|A-Z\|^2+\|B-Z\|^2}{\|A\|^2+\|B\|^2}
 =\frac{\|A-B\|^2}{2(\|A\|^2+\|B\|^2)},\qquad Z^*=\frac{A+B}{2}.
$$

$F$ is a lower bound for this particular equal-weight coefficient loss under that linear restriction. It includes wearable noise, attachment motion, height error, unmodelled rotations and departures from the pivot. It cannot quantify the fraction of sway that cameras miss, bound raw IMU RMSE, or set a performance ceiling for a clinical feature. Coefficients overlap and the fast-band operator amplifies gyro noise. When one input is small, $F$ can approach 50% without any particular biological mechanism.

**Implementation.** [pivot.py](pivot.py) uses the middle 20 s, simultaneous supported lumbar and sternum tracks, valid lumbar signals, and a positive model height difference. This retained 66 of 69 evaluation clips, 34 participants, and all 10 development clips. I level each IMU separately with its own mean acceleration, applying the same static rotation to both channels. No dynamic registration or fitted heading. For duration $T$ and $\nu_k=2\pi k/T$, I use $\psi_k=\sin^4(\pi t/T)e^{-i\nu_k t}/(T\nu_k)$ with $k=3,\ldots,39$. Starting at 3 avoids a DC term from the taper. Nominal centre frequencies are 0.15 through 1.95 Hz. I average repeats within eye condition, available conditions within person, and then people equally.

![Frequency dependence of the minimum joint coefficient error and signed agreement of two residual estimates with lumbar measurements](pivot.png)

*Each point is a mean across participants with a 95% interval. In A the height sensitivity analysis optimizes the numerator using the worn signals separately per clip and band, within ±20% of the video-derived height, with the original denominator fixed. In B signed agreement is the real complex inner product divided by both norms. The sternum series uses its own worn signals. The video series uses two tracked sites. Neither is a ground-truth estimate of hip motion.*

| Nominal band | Minimum joint error $F$ | Best allowed height | Worn sternum vs lumbar $Y$ | Video vs lumbar $Y$ |
|---|---:|---:|---:|---:|
| 0.15–<0.5 Hz | 1.7% [1.0, 2.8] | 1.5% | 0.207 | −0.038 |
| 0.5–<1 Hz | 12.3% [10.2, 14.7] | 9.4% | 0.380 | 0.106 |
| 1–<1.5 Hz | 33.0% [30.0, 36.0] | 23.4% | 0.438 | 0.152 |
| 1.5–<2 Hz | 47.9% [44.7, 51.3] | 33.4% | 0.483 | 0.112 |
| All together | 14.0% [11.8, 16.4] | 10.0% | 0.441 | 0.115 |

**Checks on interpretation.** The analytic pivot's own simulated channels yield $F<10^{-7}$ on average in every band, as expected by construction. Excluding recordings with any worn gross-motion flag leaves 57 clips from 31 people and pooled $F=12.9\%$. The sternum residual agrees with the lumbar residual at 0.441 [0.367, 0.512], versus −0.062 [−0.106, −0.014] for the mean of two foot comparisons using the lumbar operator. The feet still have about 52% of lumbar residual norm on average. They can move and have different mounts. This comparison suggests shared trunk information, while leaving the sensor noise contribution unresolved. A rigid, instrumented sway rig with two synchronized IMUs is the next control.

### Does the video recover the missing motion?

With lumbar and sternum patch displacements $x_L,x_S$ and heights $h_L,h_S$, a simple rigid trunk approximation gives $\theta_{pair}=(x_S-x_L)/(h_S-h_L)$. The corresponding video estimate is $D=\int\psi'''(x_L-h_L\theta_{pair})\,dt$. It is noisy because the separation is short, the two sites receive separate filtering and clothes can slip. It also ignores depth offsets and yaw.

- Predicting zero residual gives normalized error 1 by definition. The raw two-patch estimate scored **5.207** on $\|Y-D\|^2/\|Y\|^2$. Fitting a single scalar $\alpha$ on development data to minimize the participant mean of $\|Y-\alpha D\|^2/\|Y\|^2$ gave $\alpha=0.04227$ and **0.9899** [0.9833, 0.9969] on evaluation. That is about a 1% reduction in this residual error.
- A free two-input linear fit to the lumbar and sternum displacement coefficients scored 0.9920, versus 1.0036 with lumbar alone. The paired difference was −0.0116 [−0.0243, 0.0018]. Separate band fits favoured two inputs at 1–1.5 Hz by 0.0284, but hurt below 0.5 Hz by 0.0556. The band findings are exploratory. They motivate a prespecified test of the 1–1.5 Hz band, with slow-motion preservation as a constraint.

**Test against the actual outcomes.** [endpoint.py](endpoint.py) keeps the analytic unit model's world translation and uses the lean proxy $(1-\alpha)x_L/h_L+\alpha\theta_{pair}$ to recompute orientation, gravity projection and gyro together. It uses one pooled coefficient from development. The lumbar-only control replaces $\theta_{pair}$ with zero and fits its own coefficient, −0.09394, so tilt increases by 9.4%. The sensor simulation retains the original nonlinear lean mapping and temporal taper. Its output need not attain the coefficient-space fit exactly.

| Central 20 s, 66 clips | Unit pivot | Lumbar gain only | Raw two-patch tilt | Fitted two-patch tilt |
|---|---:|---:|---:|---:|
| Fixed-axis acceleration RMSE, m/s² | 0.04244 | 0.04310 | 0.06282 | 0.04196 |
| Fixed-axis gyro RMSE, rad/s | 0.00940 | 0.00951 | 0.01437 | 0.00930 |
| Acceleration / gyro waveform correlation | 0.481 / 0.317 | 0.483 / 0.317 | 0.302 / 0.189 | 0.492 / 0.334 |
| Horizontal RMS MAE, m/s² | 0.04426 | 0.04201 | 0.04003 | 0.04426 |
| Mean-frequency MAE, Hz | 0.11765 | 0.11917 | 0.14620 | 0.11976 |

The fitted pair changed acceleration RMSE by −0.000477 [−0.000786, −0.000221] m/s², gyro RMSE by −0.000098 [−0.000168, −0.000049] rad/s, and frequency MAE by **+0.00211 [−0.00243, 0.00745] Hz**. Using the raw pair increased frequency MAE by 0.02856 [0.00677, 0.05018] Hz. The simpler lumbar gain had lower magnitude error than the fitted pair. These results rule out a strong claim for this simple correction on this sample.

[Full paired contrasts](endpoint_results.csv). Waveforms use three fixed anatomical axes, 0.1–6 Hz, no rotation fitted to the reference. Magnitude is the root of mean summed horizontal squared acceleration after 3.5 Hz filtering and centring. [Spectral feature 30](../../movement_features/main_code/sway_math.py#L148) uses the 10 Hz grid, a Hann periodogram and 0.1–3.5 Hz. These fixed windows differ from full task segmentation and the earlier 32-person paired-eye analysis. Compare columns within each experiment.

## Four levels of transfer

The following are proposed methods. Only the simplified diagnostics above have been run. The literature comparisons are targeted checks of overlap and cannot establish priority.

### Level 1 · Complete ReLift as a monocular benchmark

**Hypothesis.** A shoe obscured by the opposite leg during walking could benefit from neighbouring tracks and observations on both sides of the occlusion. Foot contact timing is a better first test than millimetre-scale quiet standing.

**Formulation and integration.** Run an intact ReLift provider pair and its frozen corrector on a source video. Use the same query pixels and geometry for an uncorrected-lift control. Register the result once to metric coordinates using independent camera/height calibration, with no reference IMU or per-frame alignment. For a verified rigid constellation of at least three non-collinear shoe locations $q_i$, fit a pose at each time,

$$
(R_t,p_t)=\arg\min_{R\in SO(3),p}\sum_i w_{ti}\,\rho(\|X_{ti}-p-Rq_i\|^2).
$$

Use the same temporal fit, known sensor offset $r_s$ and mount $M_s$ for both branches. Then $p_s=p+Rr_s$, $R_s=RM_s$, $a_s=R_s^\top(\ddot p_s-g_w)$ and $\omega_s=\mathrm{vee}(R_s^\top\dot R_s)$, with $g_w$ downward. Pass these through the existing foot-event and stride analysis before any routing. Flag unsupported poses and include event misses in the score. A single point has no observable twist.

**Mechanism, difference and stop rule.** Completion might preserve the arc of a hidden foot. [OpenCap](https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1011462) already links multi-view video to human movement dynamics. [IMUTube](https://arxiv.org/abs/2006.05675) already generates virtual accelerometry. The incremental question here is whether dense completion preserves *individual stride intervals*, particularly atypical ones. The current patch-step cache lacks dense depths, rays and persistent identities. New inference and a sensor registration step are necessary. Depth-scale drift, shoe flexion and long unobserved contacts can all defeat transfer. Drop this direction if event errors, coverage and stride variability fail to improve over GVHMR, smoothing and the [existing foot-stillness control](../../GPT/HAND%20KINEMATICS/README.md). A comparison of trackers alone offers little novelty.

### Level 2 · Transfer the components that address measured failures

#### A. Repair body-relative motion as camera support changes

**Hypothesis.** Resetting a correction or changing its observable directions creates a false acceleration burst. A temporally continuous, body-initialized estimate can avoid that burst while retaining true foot strikes and turns.

**Formulation.** At site $s$, camera $v$, time $t$, let $e_{vst}=z_{vst}-P_{vt}p^0_{st}$ in the same centred displacement units and band. Use tokens $[\Delta p^0,m e,m,g_{gap},P,\sigma,\Delta m,\Delta t]$, with gap length in seconds. Keep known calibration separate from a missing observation. Start with a robust spline baseline for each correction $u$,

$$
\min_u \sum_{v,t}m_{vt}\rho(\|P_{vt}u_t-e_{vt}\|^2_{W_{vt}})
+\lambda_0\int\|u\|^2dt+\lambda_2\int\|u''\|^2dt .
$$

Shrink unobserved directions toward the body. For the learned alternative, use a zero-initialized residual head on a small temporal and within-segment network. Set $p_b=p_b^0+u_b$ and $R_b=R_b^0\exp([\delta\phi_b]_\times)$ per segment, then simulate all its sites with fixed mounts. Zero initialization returns the body at the start of training. Enforce explicit fallback for long gaps at inference. A zero head alone gives no such guarantee after training.

**Integration and distinction.** Replace the framewise part of [solve](../../sensor_reconstruction/track_fusion/experiments/reconstruction/motion_fusion/fuse_body_and_tracks.py#L316) before differentiation. The current pipeline already has a body prior in its weighted fusion alternative. The new part would be shared physical poses, temporal treatment of changing support and a test of derivative fidelity. [SmoothNet](https://arxiv.org/abs/2112.13715) already refines estimated pose over time, and [HuMoR](https://arxiv.org/abs/2105.04668) supplies a motion prior for ambiguous observations. Compare with both the simple spline and the 10% blend. A benefit confined to the unfiltered track branch would not justify a new model.

#### B. Change the training target to what the sensor measures

**Hypothesis.** A network can improve trajectory error by attenuating the fast components that carry acceleration. Supervise physically coupled sensor predictions at the correct time scale.

**Formulation and integration.** Keep position and elapsed-time velocity losses where clean trajectories exist. Add, for sensor simulation $\mathcal S(p,R)=(a,\omega)$,

$$
L=L_{kin}+\sum_{c\in\{a,\omega\},b}
\lambda_{cb}\frac{\|H_b(\hat c-c^*)\|^2}{s_{cb}^2+\epsilon}
+\lambda_P\sum_b(\hat p_b-p_b^*)^2+\lambda_{id}L_{clean}.
$$

Here $H_b$ is a fixed band filter, $s_{cb}$ is a development or simulation scale with a noise floor, and $p_b$ is horizontal acceleration power in band $b$ divided by total feature-band power. $L_{clean}$ penalizes unnecessary changes on clean and stationary inputs. Use signed waveforms to constrain phase. Power fractions alone permit phase errors and leave absolute amplitude unconstrained. For low signal-to-noise bands, reduce the weight or report that the band is unsupported. Match the actual filter response and clock before calculating targets.

**Mechanism and difference.** Matching target derivatives preserves genuine fast motion where a blanket derivative penalty suppresses it. Relative powers matter because mean frequency is $\sum f_k P_k/\sum P_k$ and a scalar gain cancels. [CROMOSim](https://arxiv.org/abs/2202.10562) already learns IMUs from imperfect SMPL trajectories. [WIMUSim](https://www.frontiersin.org/journals/computer-science/articles/10.3389/fcomp.2025.1514933/full) already models body, dynamics, placement and hardware. A more defensible contribution is to show *which corrections can be learned from images* and how that changes a prespecified subject-level measure. Use Eq. 6, derivative-only, power-only and full supervision under the same training budget. The [existing physics-loss experiment](../../GPT/PHYSICS_EMBEDDED_FLOW_MATCHING/README.md) is a relevant counterexample to selecting by waveform error alone.

### Level 3 · Simulate the actual errors of the measurement process

**Hypothesis.** The useful training examples are intervals where an observation looks plausible but measures the wrong thing. Here that can mean a patch switching to clothing, a drifting view or a change in camera support. Most cached observations have no monocular depth at all.

**Formulation.** Simulate clean sensor poses, segment surfaces and nuisance variables. For view $v$ and patch $i$ on segment $b$, one observation model in pixel increments is

$$
z_{vit}=m_{vit}\left\{\alpha_{vi}\,\mathcal H_{vi}
\Delta\pi_v\!\left[p_b(t+\tau_v)+R_b(t+\tau_v)(q_i+u_{it})\right]
+c_{vt}+\beta_{vit}+\eta_{vit}\right\}.
$$

$\mathcal H$ models tracking gain and phase, $\tau$ the clock error, $u$ surface slip, $c$ shared image motion, $\beta$ correlated drift, and $\eta$ jitter. For a persistent identity switch replace the projected trajectory by a different patch's for a contiguous interval, retaining high visibility in some cases. Keep the mask as a separate input, since a missing step differs from stillness. Simulate body-prior error jointly with tracking errors. Both estimates share the same images and height scale.

**Integration.** Estimate ranges from controlled renders, repeated tracks at 10 and 30 Hz, development videos and background motion. Background patches cannot identify person-tracking noise alone. Generate fixed-pivot and independent-tilt motions, irregular corrections, asymmetric steps and stationary negatives. Run synthetic steps through the same aggregation, calibration and timing code. For point-level simulation, reuse [capture.py](../../GPT/ReLift/capture.py) before the four-point median. Re-seed empty windows explicitly. No amount of temporal inpainting creates measured points where none were seeded.

**Mechanism and distinction.** ReLift randomizes provider-independent corruption parameters. The proposal estimates a range for this rig and deliberately tests when it fails to transfer. Compare broad randomization, calibrated randomization, white noise and real paired training at matched data and compute. Remove one family at a time, separating missing observations from false-visible switches. Test across trackers and a held-out camera. [Leng et al.](https://arxiv.org/abs/2211.01342) already connect motion subtlety to activity recognition. Here the target is individual signed inertial motion and the value of an additional anatomical observation. Simulation-only fitting reduces label use. It cannot undo earlier use of the same participants for method selection.

### Level 4 · Learn when video supports motion beyond a single pivot

**Candidate title** — *Which postural sway dynamics can video recover? Testing virtual IMUs against paired force and angular rate*

**Hypothesis.** A second source of image evidence can reveal the component $d=x-h\theta$ in part of the sway spectrum. A method that corrects only supported components should improve paired force and angular-rate measurements while protecting low-frequency amplitude and between-person differences. The evidence above suggests a small effect at best with the present cache. This is a higher-risk study than improving a single waveform score.

**How this extends ReLift.** ReLift treats an imperfect observed trajectory as the object of repair. It leaves visibility unchanged, depends on input geometry, and omits persistent switches and pose error from its simulator. Here the initial *motion model* can also be wrong. Repair must distinguish a sustained false track from a real change in the relation between position and tilt. A mechanism for doing this, plus a test of whether it worked, would be the contribution.

**Proposed model.** Begin with the analytic unit solution $x^0$, $\theta^0=x^0/h$. For each horizontal direction use a small set of temporal basis functions for corrections $u$ and $d$. Estimate

$$
x=x^0+u,\qquad \theta=(x-d)/h,\qquad
x_s\simeq x+(h_s-h)\theta.
$$

This local two-parameter observation model assumes a shared trunk orientation. Test it with independent reference markers before imposing it on sternum and lumbar. A rotation inferred from two heights is poorly conditioned when their separation is small. A third site, within-patch rotations or independently tracked shoulder–pelvis geometry can supply additional information. Do not tie the head rigidly to the trunk. Keep distinct surface offsets across views. A second camera observing only the same translation cannot by itself distinguish $x$ from $\theta$.

For a first implementation, stack the temporal coefficients of the image increments in a band. Linearize the calibrated camera and tracker response, writing $z=J_u u+J_d d+J_n n+\epsilon$ after subtracting the predicted baseline. $n$ contains bounded view motion, clock and calibration nuisance terms. Estimate a persistent good/bad state for each patch with a two-state Markov model. Use availability and residuals against **other** views and sites for its emissions. Simulate coherent switches to other surfaces during training. A state change should downweight an observation while allowing a true shared motion to continue. Check how often genuine unusual movements trigger rejection.

In whitened coordinates, let $N=[J_u,J_n]$ and $P_\perp=I-NN^+$. For a scalar coefficient,

$$
I_d=J_d^\top P_\perp J_d,\qquad
\hat d=(I_d+\lambda_b)^{-1}J_d^\top P_\perp z .
$$

For several real sine/cosine and axis coefficients use the corresponding matrix and eigenvalues. The weights include the estimated probability of a valid observation and correlated camera noise. For finite nuisance priors use a regularized joint solve and its Schur complement. Measure unregularized information separately so prior precision does not masquerade as image evidence. If $I_d=0$, the minimum-penalty solution is zero and the departure is unmeasured. A pivot prediction can still be issued as an explicitly flagged fallback. For high $I_d$ the second mode responds to image evidence. This diagnostic applies locally under the assumed camera and error model.

Decode the fitted motion through a common mounted-sensor model. Use the small-angle approximation for the test and a consistent 3D pose for final signals. Learn only a small number of band penalties or a bounded correction if that improves on the linear solve. Train using the worn coefficients during development, with

$$
C^*=(A+B)/2,\quad Y^*=A-B,\qquad
L_{pair}=\sum_b\left[
\frac{\|\hat C_b-C_b^*\|^2}{s^2_{C,b}}
+\lambda_D\frac{\|\hat Y_b-Y_b^*\|^2}{s^2_{Y,b}}
\right]+\lambda_0 L_{static}+\lambda_R L_{reprojection}.
$$

The hats denote the same operators applied to the predicted force and gyro. The scales should include sensor repeatability and block covariance estimated on calibration data. The first term protects the component a pivot can fit. The second explicitly tests the departure. A change of basis alone adds no information. With equal scales and $\lambda_D=1/4$ the sum is just half the original two-channel squared error. The evidence-dependent restriction, fault model and separate evaluation of $Y$ are what must earn their place. Never supply the worn residual or worn quality flags to the inference network.

**What is distinctive and what is already known?**

- [Creath et al.](https://pubmed.ncbi.nlm.nih.gov/15740840/) already reported frequency-dependent trunk–leg coordination during quiet standing. [Multi-IMU work](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0315851) found that a single back sensor could be inadequate for whole-body centre-of-mass sway. These findings motivate testing a second mode. They neither identify the origin of this cohort's residual nor set a universal 1 Hz cutoff.
- [Amelard et al.](https://arxiv.org/abs/1907.05376) tracked lumbar and shoulder targets of known geometry. [Yang et al.](https://www.nature.com/articles/s41598-026-68104-6) assessed markerless trunk tracking against centre-of-pressure dynamics. A centre of pressure, whole-body centre of mass and mounted lumbar specific force are different targets. The proposed study would recover paired inertial quantities from unmarked video.
- [Accelerometer–gyro pendulum comparisons](https://www.extrica.com/article/14925) and [weak-form estimation](https://arxiv.org/abs/2005.04339) are established. The [local GeoMVT study](../geomvt/README.md) already proposes independent tilt and feature uncertainty. The increment here is an explicit, wearable-measurable target for motion excluded by a pivot, prediction of that target from video under persistent tracking errors, and an ablation linking its recovery to a balance measure. This is a candidate novelty claim, subject to a fuller review.

## What would make this a competitive submission?

**The first experiment I would fund is a measurement test.** Use a synchronized reference for independent lumbar translation and orientation. First use a rigid rig carrying two IMUs and independently driven translation and tilt. Then use repeat human recordings with marker clusters or another independently validated kinematic reference. Include low-amplitude mixed frequencies and a still trial. This distinguishes a real departure from sensor noise, clock error, non-rigid clothing and imperfect sensor mounts. The [existing single-pivot renders](../../fix_problems_in_algorithm/tables/rendered_trials.csv) provide a valuable negative control but cannot demonstrate recovery of a second mode.

**A concrete challenge pair.** Keep the same horizontal trajectory at the lumbar sensor in both trials. In the second add a 0.1° sinusoidal trunk rotation at 1.25 Hz about that sensor. With a 20 cm vertical separation, the extra sternum displacement is only 0.35 mm peak. The change in lumbar gravity projection is about 0.0171 m/s² peak and the change in gyro is 0.785°/s peak. These are small-angle predictions for a designed stimulus. At the [illustrative image scale](../../limitations.md) of 0.35 px/mm, the extra displacement is about 0.12 px before projection foreshortening. Vary the rotation amplitude and available viewpoints. A method using lumbar translation alone receives identical inputs in the two trials. A method using independent orientation evidence should predict the difference with the correct sign and timing. Include matched trials where only the garment patch moves.

| Decision | Comparison and failure condition |
|---|---|
| Is the extra mode measurable? | Compare known $d=0$ with controlled nonzero $d$, including equal lumbar displacement and different tilt. If apparent departures on the rigid rig approach those in people, identify the instrument and calibration errors before attributing the mismatch to movement. |
| Is there additional image information? | Compare 10 Hz and native 30 Hz tracking on identical windows and crops. Vary site spacing, one versus multiple views, timing, drift and persistent patch swaps. Include a time-shifted or participant-shuffled sternum control and an amplitude-matched lumbar-only model. If the true second site cannot beat these on unseen recordings, stop adding model capacity. |
| Is the repair necessary? | Hold tracks, masks, motion basis and parameter budget fixed. Compare unit pivot, free two-site tilt, development-fitted scalar, robust spline, information weighting alone, fault model alone and both. Compare Eq. 6 with sensor losses, and simulated with paired training. Report the added value of each on phase, gain, $Y$ and the clinical feature. |
| Does it preserve a person's balance measurement? | Prespecify one primary outcome, for example absolute error of the within-person eyes-closed minus eyes-open change in planar mean frequency, on identical complete windows. Compare with a condition median, zero change, legacy tilt, analytic unit and magnitude-matched controls. Also report frequency bias, ICC(A,1), AP/ML amplitude, signed waveform agreement, agreement limits and usable-pair coverage. Retain full-band 0.1–3.5 Hz scoring. A narrower supported-band endpoint must be named and validated separately. |
| Does it generalize? | Group by participant across all tasks and eye conditions. Keep calibration, training, coefficient selection and quality cutoffs inside training folds. Use nested grouped validation for development and a locked new cohort or independent site for confirmation. Estimate task repeatability and choose a meaningful difference and sample size from repeated measurements. Report selective error versus coverage and check whether rejection disproportionately removes high-sway participants. |

**Decision rule.** Advance a reconstruction claim only if the method improves measured residual recovery and the locked balance outcome over the strongest simple comparator at matched coverage, with no material loss in amplitude or reliability. Define acceptable losses from repeat measurements before testing. If only waveform error changes, limit the claim accordingly. If higher-frequency departures prove measurable on the rig but unrecoverable from the images, a study of acquisition requirements and measurement limits may be defensible with independent validation. None of these results demonstrates fall prediction or clinical interchangeability.

## Reproduction

The new analyses read existing local study inputs under the [lab environment](../../fix_problems_in_algorithm/environment.sh) and [study paths](../../docs/reproduction.md). They leave the reconstruction defaults and previous experiments unchanged. The aggregate tables contain no participant rows. Run from the repository root.

```bash
source fix_problems_in_algorithm/environment.sh
"$py" -B -m unittest discover -s research/relift -v
"$py" -B research/relift/pivot.py
"$py" -B research/relift/endpoint.py
"$py" -B research/relift/blend.py
"$py" -B research/relift/plot.py
```

The [five numerical tests](test_pivot.py) require NumPy, SciPy and pandas only. They check the tapered functions, known independent motion, projection identity, mounted axes, world-force preservation and development-only fitting. The [plot](plot.py) reads only the aggregate standing table and checks Times New Roman. The study replays used the lab Linux CPU, Python 3.10, NumPy 1.24.4, SciPy 1.15.3 and pandas 2.3.3 with project base revision `a231032`. The original paper's weights, new 30 Hz tracking, the proposed fault model and independent motion reference were outside these checks.
