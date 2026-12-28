# Which components improve video-derived IMUs?

**Results from 35 participants and 969 clips** · 28 December 2026

The [reviewer checks for items 3–8](reviewer_checks/README.md) cover limits of agreement, subgroup errors, timing and sensor placement, clinical correlations after multiple testing, failure cases and the limits of retest coverage.

The clearest benefit of **HTD-Refine** was better reconstruction of the acceleration waveform during movement. The **Lucas–Kanade stance correction** accounted for most of the gain in average feature rank agreement. The correction combines tracking, several views and a physical model of sway. A separate tracker comparison tested which part of that benefit depended on Lucas–Kanade.

The full pipeline had the highest **1–3 Hz trunk/head acceleration correlation** of the six pipelines tested, r = 0.649. IMUSim was the closest replacement at 0.619. The difference was +0.030 [0.017, 0.042]. Mean feature rank agreement did not reliably distinguish these two simulators. Several alternatives lost many walking observations at the feature extraction stage. This matters for interpreting their scores.

## Reproducing the paper

The reference in the [revised paper figures](../figures/revised/paper/) combines GVHMR, HTD-Refine, WIMUSim and a denoised multi-camera stance correction. The correction replaces trunk and head acceleration during prolonged upright stillness. The corrected signal includes both translation and the changing projection of gravity as the person leans.

The [reference rerun](tables/anchor/) reproduced the original feature averages, per-entry estimates, waveform summaries and paired intervals. Regenerating the stance correction reproduced the saved acceleration arrays exactly on all 65 activated clips. Re-extracting features from all 969 clips for the full pipeline, HTD-Refine alone after GVHMR, and plain GVHMR reproduced every stored feature value.

| Original comparison | Full pipeline | GVHMR alone | Paired change in ρ [95% CI] |
|---|---:|---:|---:|
| All 48 entries | 0.696 | 0.566 | +0.130 [0.066, 0.191] |
| 28 moving entries | 0.735 | 0.731 | +0.005 [−0.034, 0.044] |
| 20 standing entries | 0.640 | 0.336 | +0.304 [0.163, 0.442] |

**How to read the comparisons.** Mean Spearman ρ measures how well the virtual features rank participants relative to the worn sensors. ICC(A,1) also penalizes differences in absolute values. Each feature entry has equal weight. Waveform r measures the timing and direction of three-axis acceleration after cross-half orientation alignment. The main signal result averages the lumbar, sternum and forehead region in the 1–3 Hz band using the paper's participant and task aggregation. The virtual-to-worn RMS ratio should be close to 1.

Clips are repeated measurements. All intervals resample **participants**, preserving paired data. The two main effect plots show approximate simultaneous 95% intervals for both principal outcomes across all planned comparisons within each experiment. Other intervals are paired, pointwise 95% intervals unless they describe a single method. A difference whose interval spans zero is inconclusive. The [analysis plan](PROTOCOL.md) and [methods](METHODS.md) document the decisions and the limits of this retrospective study.

## Experiment 1. Replacing existing stages

Every method was run on the same 969 clips using the same timeline, detector inputs, sensor geometry and scoring procedure. The reference used the original archived body estimates. Only the designated stages changed. Each method applied the same quiet-stance rule to its own motion. All five alternatives activated the rule on 65 of 66 standing clips and no moving clips.

* **WHAM** is a second world-coordinate motion model with contact-aware trajectory refinement. It replaces the upstream pair. Two additional comparisons isolate the choice of body estimator by keeping subsequent processing the same.
* **SmoothNet** tests whether a pretrained temporal pose filter can deliver the benefits of the image-conditioned HTD-Refine optimizer. Both body models use the same checkpoint and window length.
* **IMUSim** uses splines and ideal sensor dynamics. It tests whether the same motion, filtering and mounts lead to similar agreement under another simulator. The final row changes all three stages to test their combined effect.

### Matched results

**The reference score depends on which observations qualify.** On the full paper sample it was 0.696. Requiring finite observations across the replacement experiment left 45 entries and raised the matched reference to 0.708. All comparisons in Table 1a use this same subset. Table 2b shows what changes when each alternative is paired separately with the paper data.

![Direct comparison with five replacement pipelines](../figures/revised/comparisons/01_replacements.png)

Table 1a. The shaded row is the original pipeline rescored on the matched observations. The feature columns cover 25 moving and 20 standing entries. Native means WHAM's own temporal processing. All models retained the 968 eligible waveform clips, including the same 57,544 acceleration and 57,548 angular velocity observations counted over clip, site and band.

![Full pipeline minus each alternative for the two principal outcomes](../figures/revised/comparisons/02_replacement_effects.png)

Figure 1. Positive changes favor the full pipeline. The [simultaneous intervals](tables/external/principal.csv) cover the family of ten planned outcomes and comparisons. Of 2,000 bootstrap draws, 1,997 gave defined values for the entire family. The right panel uses 1–3 Hz. The two panels have different horizontal scales.

**Simulator.** With GVHMR and HTD-Refine fixed, the mean feature ρ difference between WIMUSim and IMUSim was −0.004 [−0.035, 0.027]. The corresponding ICCs were 0.566 and 0.571. Both methods were competitive on features. WIMUSim had higher 1–3 Hz acceleration r, lower RMSE (0.383 versus 0.397 m/s²) and a closer RMS ratio (0.90 versus 0.85). At 3–6 Hz the difference in r was larger at +0.170 [0.144, 0.197], although the full model still reproduced only half the worn RMS amplitude. The simulator contrast includes each library's differentiation and interpolation.

**Refiner.** Compared with SmoothNet on GVHMR, HTD-Refine gained 0.249 [0.207, 0.292] in acceleration r and 0.013 [−0.049, 0.075] in feature ρ. SmoothNet's acceleration RMS ratio of 1.02 was close to ideal despite r = 0.399. Accurate average amplitude alone does not establish waveform fidelity. The jerk-matched smoothing control with stance correction also produced a lower r of 0.381.

**Body estimate.** Relative to the three WHAM combinations, the full model gained 0.196–0.213 in mean feature ρ and 0.339–0.382 in acceleration r. All six simultaneous intervals were above zero. Holding SmoothNet and WIMUSim fixed, GVHMR had higher feature ρ by 0.201 [0.102, 0.287] and acceleration r by 0.096 [0.071, 0.122]. Without added refinement the corresponding advantages were 0.187 and 0.094. These comparisons include differences in skeleton representation and the use of the shared image front end. They do not test WHAM initialized into HTD-Refine.

![Secondary controlled model comparisons](../figures/revised/comparisons/supplement/external_controls.png)

Table 1b. The first two rows hold downstream processing fixed. The next two test an added filter within each body model. The last row holds WHAM and SmoothNet fixed. The estimated waveform advantage of WIMUSim under GVHMR and HTD-Refine did not carry over to this combination. Intervals here are pointwise.

### How much data survived feature extraction?

![Retention and foot gyroscope amplitude by pipeline](../figures/revised/comparisons/09_feature_retention.png)

Table 2a. Denominators are the paper's complete observations before adding any alternative. Each observation pairs one clip with a precisely defined feature key. The last row requires every method to return a finite value. The two right columns show the walking foot gyroscope RMS ratio on the common waveform windows. TUG denotes Timed Up and Go.

All five methods produced signals for every clip. The fixed clinical extractor returned fewer finite observations on several alternatives, particularly for walking. With SmoothNet, the walking foot gyroscope retained only 7–8% of the worn 3–6 Hz amplitude. Loss of information used by the gait extractor is a plausible explanation for the low coverage. The study did not isolate the cause of each failed extraction.

The [shared sample](tables/external/support_summary.csv) contained **2,865 of the original 7,955** observations. Only 1,705 of 6,723 walking observations survived. After applying the original eligibility criteria, 2,564 observations from 563 clips contributed to 56 keys and 45 entries. All 35 participants contributed, with 10–34 per key. Double support, harmonic ratio and TUG return walk duration lost all their qualifying keys. Restricting only the paper's feature definitions to these 56 keys yielded reference ρ/ICC of 0.711/0.604. Restricting the clips as well yielded 0.708/0.566. The missing data affect absolute agreement in particular.

![One-at-a-time sensitivity to the feature matching rule](../figures/revised/comparisons/07_paired_support.png)

Table 2b. Each row adds one alternative to the original nine-method intersection, then recomputes both estimates. Counts precede the minimum participant criterion. Read comparisons within rows because the denominators vary. The final four rows are controls. The jerk-matched filter uses information from HTD-Refine, so it is a diagnostic control.

Pairing only IMUSim with the original sample retained 7,902 observations and all 48 entries. The feature ρ difference reversed direction to +0.012 [−0.003, 0.028]. The SmoothNet comparison retained 47 entries, with Δρ = +0.034 [−0.003, 0.070]. Neither comparison supports a firm ranking by feature ρ. The advantages over the WHAM combinations persisted at +0.188 to +0.200. Against the earlier per-sensor selector, the full model gained 0.019 [−0.032, 0.071] in feature ρ and 0.326 [0.288, 0.359] in acceleration r. These sensitivity results favor the full pipeline for waveform fidelity and emphasize the uncertainty around feature rankings.

## Experiment 2. Which components account for the gains?

### Removing HTD-Refine and the stance branch

The four combinations share GVHMR, WIMUSim and identical nominal sensor mounts. The no-HTD arm uses the original, uncalibrated body model with the same stance rule. All four cells retain the paper's 7,955 matched clip–feature observations from 929 clips, all 71 keys and all 48 estimable entries. All 968 eligible waveform clips remain.

![Factorial ablation results](../figures/revised/comparisons/03_factorial_ablation.png)

Table 3. The full model is shaded. The second and third rows remove one component at a time. Switching both components off recovers the original GVHMR result. The RMS ratio refers to acceleration.

![Full minus reduced model, with simultaneous intervals](../figures/revised/comparisons/04_ablation_effects.png)

Figure 2. Each interval accounts for the six primary contrasts in this experiment. The two horizontal scales differ. [Numerical estimates](tables/ablation/principal.csv) use 2,000 joint participant draws.

**HTD-Refine improves waveform fidelity.** With stance correction active, HTD-Refine increased acceleration r by **0.288 [0.241, 0.334]**. The RMS ratio moved from 1.76 to 0.90 and RMSE fell from 0.911 to 0.383 m/s². Fixed-axis r increased from 0.386 to 0.629, so the improvement also appears without fitting the orientation. The estimated change in mean feature ρ was smaller, **+0.024 [−0.015, 0.063]**.

**The stance branch improves feature ranks.** Adding the correction after HTD-Refine increased overall ρ by **0.101 [0.025, 0.177]** and acceleration r by **0.082 [0.061, 0.104]**. On standing alone, ρ increased by 0.243 [0.104, 0.379]. Rank agreement rose for 18 of 20 standing entries. ICC rose for only 11 of 20, and the mean standing ICC change of +0.089 [−0.013, 0.299] was uncertain. For example, the eyes-closed horizontal RMS acceleration reached ρ = 0.853 and ICC = 0.567. High rank agreement can coexist with substantial amplitude error.

**Interaction.** Without HTD-Refine, adding the stance branch increased overall ρ by 0.106. With HTD-Refine the gain was 0.101. The paired difference in gains was −0.004 [−0.029, 0.021] for ρ and +0.010 [−0.002, 0.021] for r. These data give little evidence of a large interaction on those scales. The secondary ICC interaction was negative, −0.033 [−0.067, −0.012], suggesting some overlap in the absolute-agreement gains.

![Effects of adding each component by task](../figures/revised/comparisons/08_effects_by_task.png)

Figure 3. Each point adds one component while keeping the other active. Intervals are descriptive. The squares at zero on moving tasks follow from the gate remaining closed. The [task feature estimates](tables/ablation/tasks.csv) use 4–20 entries per task. The [waveform comparisons](tables/ablation/trunk_task_contrasts.csv) use 35 people for walking, 34 for Timed Up and Go, 31 for turns, 28 for chair rises and 34 for standing.

**Task weighting matters.** Adding HTD-Refine increased walking acceleration r by 0.431 [0.379, 0.482], while the walking feature ρ changed by −0.009 [−0.068, 0.051]. The benefit in feature ranks comes mainly from standing, which accounts for 20 of 48 entries. Giving each of the five tasks one fifth of the weight reduced the full model's advantage over GVHMR from +0.130 to +0.066 [0.027, 0.106]. The equally weighted means were 0.743 and 0.677, respectively.

### What the stance correction needs

![Standing tracker and signal model comparison](../figures/revised/comparisons/05_standing_mechanisms.png)

Table 4. All rows cover the same standing features and trunk/head accelerometer windows. Each frequency band reports waveform correlation and RMS ratio. The main-view row disables attenuation, so the appropriate multi-view comparison is the row directly above it.

![Paired standing comparisons with confidence intervals](../figures/revised/comparisons/supplement/ablation_controls.png)

Table 5. Controlled differences on standing. The feature column uses 20 entries and the signal column uses 34 participants. The 1–3 Hz scoring band extends beyond the 2 Hz input cutoff of the last row. The 0.1–1 Hz analysis below checks the tracker comparison entirely within the shared input passband.

* **Both physical terms matter.** Keeping gravity alone gave standing ρ = 0.560. Keeping translational acceleration with constant gravity gave 0.546. Combining the two gave 0.640. Translation carried most of the 1–3 Hz waveform information. Adding the lean term improved 0.1–1 Hz r from 0.261 to 0.466.
* **Additional views help recover the signal.** With attenuation disabled on both sides, using all views increased standing acceleration r by 0.236 [0.180, 0.295] and ICC by 0.152 [0.031, 0.257]. The change in ρ was uncertain. The full model used a median of three views during standing.
* **Attenuation has a cost.** It brought the 1–3 Hz RMS ratio from 1.09 to 0.92, but reduced the 3–6 Hz ratio from 1.06 to 0.59 and r from 0.202 to 0.180. Its estimated gain in standing ρ was +0.047 [−0.089, 0.236]. These results do not establish a consistent denoising benefit.
* **The tracker choice depends on the endpoint.** At a shared 0.1–2 Hz input band, Lucas–Kanade and AllTracker gave standing ρ of 0.644 and 0.659. Their paired difference was −0.015 [−0.082, 0.050]. Lucas–Kanade preserved the waveform better even at 0.1–1 Hz, with Δr = +0.082 [0.054, 0.113]. Both use Lucas–Kanade for background registration. Tracking cadence and crop size also differ, which limits attribution to the tracking algorithm.
* **Broader correction has mixed effects.** Adding patch tracking during general movement reduced overall trunk/head acceleration r by 0.027 [0.019, 0.036]. Its change in mean feature ρ was −0.015 [−0.055, 0.012]. The original broad correction also changes the positions used to detect stance.

### Sensitivity of the stance rule

![Changing the gate one parameter at a time](../figures/revised/comparisons/06_gate_sensitivity.png)

Table 6. The default speed limit is 0.05 m/s, duration is 10 s and lumbar height must exceed 0.45 of body height H. [Activation counts](tables/ablation/activation.csv) distinguish 66 standing clips from 903 moving clips. A clip counts if the rule opened at least once.

The default activated on 65 standing clips and no moving clips. The 5 s rule also activated during one walk and one turn. The continuous rule activated on all 66 standing clips and ten moving clips. A moving clip can include genuine pauses. These counts therefore measure reach, without labeling every additional activation an error. Standing ρ varied from 0.635 to 0.642 across the rules. The 15 s hold increased observed standing ICC to 0.500 but reached one fewer standing clip. The results support keeping the original rule for this comparison. They do not identify an optimal threshold.

## Scope of the conclusions

The strongest evidence concerns waveform reconstruction during movement and rank agreement in standing. Absolute agreement remains limited, especially for sway, and high-frequency motion is difficult. With the full model, trunk/head r at 3–6 Hz was 0.249 for acceleration and 0.088 for angular velocity. The [mean absolute error in correlations with the Clinical Frailty Scale](tables/ablation/frailty.csv) was 0.123 for the full method and 0.110 for GVHMR, a paired difference of +0.013 [−0.061, 0.047]. These data do not establish improved frailty assessment or interchangeability with worn IMUs.

The 35 people were separated from the five development participants for scoring, but all 40 had contributed to earlier analyses. The published pipeline had already been selected using these data. Missing features, camera geometry, cross-half alignment to worn sensors and the shared height estimate for two people all constrain generalization. An independent cohort with a frozen pipeline is needed to test predictive performance.

## Reading the supporting results

The [supplementary tables](../figures/revised/comparisons/supplement/) break down Spearman ρ and ICC by entry and eye condition. The participant range in a row covers its underlying keys. A dash marks an unavailable estimate. AP and ML mean anteroposterior and mediolateral. In the frequency tables, region rows pool tasks and task rows show the trunk and head. Darker teal indicates larger positive agreement and orange indicates negative agreement.

The [aggregate tables](tables/) include the original reproduction, matched replacement and ablation analyses, both sets of paired intervals, coverage and task-level results. The [methods and references](METHODS.md) explain the implementation and reproduction commands. The [analysis plan](PROTOCOL.md) distinguishes the planned families from exploratory checks.
