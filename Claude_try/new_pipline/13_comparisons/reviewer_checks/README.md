# Reviewer checks 3–8

**28 December 2026 · 35 evaluation participants · 969 clips**

For left-side gait speed, the revised model's limits of agreement were −0.144 to +0.349 m/s. A timing shift of roughly one video frame changed trunk/head waveform agreement more than moving all sensors by 3 cm. After multiple testing, 47 of 392 clinical associations remained in the revised model. None involved total or injurious falls.

These analyses follow the [reviewer checklist](../../figures/revised/reviewer_checks/README.md). The five development participants were excluded from scoring. All 40 people had contributed to earlier work, so the results are exploratory. The revised model is `htd_quiet_dn` (HTD-Refine, WIMUSim and the denoised quiet-stance correction). The baseline is `gv` (GVHMR and WIMUSim).

## 3. How large can an individual error be?

The revised model overestimated left-side gait speed by **0.103 m/s on average**. The estimated limits ranged from **−0.144 to +0.349 m/s**. Right-side gait speed had wider limits on fewer participants. Cadence had a small average bias, yet four of 35 differences fell outside the estimated limits.

| Revised feature | People | Mean difference | Lower limit | Upper limit |
|---|---:|---:|---:|---:|
| Left gait speed (m/s) | 29 | +0.103 | −0.144 | +0.349 |
| Right gait speed (m/s) | 19 | +0.073 | −0.305 | +0.451 |
| Cadence (steps/min) | 35 | −0.333 | −4.807 | +4.141 |
| Timed Up and Go 180° turn (s) | 30 | +0.033 | −0.672 | +0.738 |
| Five chair rises (s) | 20 | −0.098 | −0.964 | +0.768 |
| Horizontal RMS, eyes open (m/s²) | 34 | −0.032 | −0.097 | +0.033 |
| Horizontal RMS, eyes closed (m/s²) | 32 | −0.030 | −0.171 | +0.110 |

![Bland–Altman plots for six revised features](plots/03_agreement.png)

Each point represents one person. For each exact feature definition, [score.pair](../../12_followup/score.py) takes separate participant medians after matching finite worn, GVHMR and revised values on the same clips. Bias is the mean of virtual minus worn. The Bland–Altman limits are bias ± 1.96 times the sample SD of those differences. They describe the spread of individual errors. Small samples, outliers and changes in spread with magnitude make nominal 95% coverage uncertain, especially for sway.

The [limits table](tables/03_limits.csv) includes both models and all 81 paired definitions. Filtering `paper_key=True` selects the 71 definitions in the paper's 48 feature entries, with 15–35 people each. Ten additional definitions describe turns during walking or Timed Up and Go. Sides, axes, units and eye conditions stay separate. The paper definitions contributed 8,277 matched clip–feature observations from 931 clips, yielding 1,868 person–feature pairs. Item 5 uses the paper's stricter nine-method intersection.

### Walking repeatability

[Walking MDC95 estimates](tables/03_walking_mdc.csv) cover 28 paper definitions and eight additional turning definitions for worn, GVHMR and revised signals. They measure **within-session repeatability**. There were no repeat visits from which to estimate between-visit minimal detectable change.

| Feature | Repeat contributors | Worn MDC95 | GVHMR MDC95 | Revised MDC95 |
|---|---:|---:|---:|---:|
| Left gait speed (m/s) | 23 | 0.155 | 0.158 | 0.194 |
| Right gait speed (m/s) | 17 | 0.245 | 0.576 | 0.555 |
| Cadence (steps/min) | 35 | 6.08 | 4.01 | 3.91 |

The table above uses medians of two random halves of each person's walking clips, following [retest.py](../../12_followup/retest.py). Each source is compared with itself. For each of 200 splits, we calculated the sample variance across people of the difference between half medians. The square root of the mean variance gives the repeat-difference SD. Multiplying by 1.96 gives `split_mdc95`. The CSV also gives a single-clip estimate, 1.96 × √2 times the square root of the mean within-person clip variance. Both require at least two matched clips per person. The 200 splits reuse people. A smoother output can vary less while still having substantial error against the worn sensor.

## 4. Do errors increase in particular subgroups?

There was **no consistent increase across features**. For the revised model, mean absolute error was higher for CFS ≥4 in 40 of 68 comparable paper definitions and higher for slow walkers in 28 of 71. These counts describe related feature definitions. Several definitions share the same observations.

| Revised feature | CFS 1–3 | CFS 4–5 | Gait speed ≥0.8 m/s | Gait speed <0.8 m/s |
|---|---:|---:|---:|---:|
| Left gait speed (m/s) | 0.138 (23) | 0.102 (6) | 0.135 (20) | 0.120 (9) |
| Right gait speed (m/s) | 0.176 (13) | 0.153 (6) | 0.155 (10) | 0.185 (9) |
| Cadence (steps/min) | 1.56 (29) | 0.56 (6) | 1.66 (26) | 0.63 (9) |
| Horizontal RMS, eyes open (m/s²) | 0.039 (29) | 0.030 (5) | 0.040 (26) | 0.029 (8) |
| Horizontal RMS, eyes closed (m/s²) | 0.041 (27) | 0.097 (5) | 0.052 (25) | 0.042 (7) |

Cells give mean absolute error and the number of people in parentheses. The Clinical Frailty Scale (CFS) split follows the [earlier project definition](../../../experiments/22_clinical_information/b_clinical.py). Six of 35 scored ≥4. Nine were marked `slow_gait_0_8`. The higher-CFS group's eyes-closed horizontal RMS error exceeded the lower group's by 0.055 m/s², with a wide pointwise 95% interval of −0.017 to +0.168.

**Camera.** We grouped matched clips by the catalogue camera before taking each person's medians. Walking cadence error was 3.49 steps/min on ch1 (8 people), 1.18 on ch3 (3) and 1.53 on ch5 (33). Seven people contributed to both ch1 and ch5. The ch5 minus ch1 difference was −1.95 steps/min [−8.25, +1.70]. Camera, participant and motion coverage differ, so this comparison cannot isolate camera geometry.

[Feature errors](tables/04_feature_errors.csv) and [differences in mean absolute error](tables/04_mae_differences.csv) cover both models. [Lumbar RMSE](tables/04_lumbar_rmse.csv) and [RMSE differences](tables/04_rmse_differences.csv) use participant medians of full-band clip errors in m/s², including clips without a detected feature. Raw RMSE can be lower when movements are smaller. Differences are B minus A. Groups below three people retain counts only. Pointwise intervals use 5,000 participant bootstrap draws when each group has at least five people. Disjoint groups are resampled separately and overlapping cameras share participant draws. No subgroup significance claims are made.

**Walking aids.** Verified yes/no labels were unavailable. The analysis leaves the split unestimated. Missing documentation never implies no walking aid.

## 5. Sensitivity to fixed choices

**Timing.** The frozen recording lag gave the highest 1–3 Hz trunk/head acceleration correlation among the tested offsets. Shifting the virtual signal by about one video frame changed the result by 0.032–0.040. A two-frame shift reduced it by about 0.13.

| Extra delay (approx. ms) | −62.5 | −31.25 | −15.63 | 0 | +15.63 | +31.25 | +62.5 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Trunk/head r, 1–3 Hz | 0.507 | 0.605 | 0.634 | 0.645 | 0.638 | 0.613 | 0.517 |

We shifted both accelerometers and gyroscopes by 0, ±2, ±4 or ±8 samples near 128 Hz. Positive shifts delay the virtual signal. We excluded wrapped edges and used the longest common valid stretch of at least 2.5 s per site across all seven shifts. The pooled timing comparison retained 966 clips and 114,852 of 115,092 paper clip–site–signal–band observations. Shorter common windows explain why its zero-shift reference differs from the full reference. No clip-specific lag was optimized.

**Placement.** WIMUSim ran at the original positions and at ±3 cm for all 15 sensors on all 969 clips. All nominal signals reproduced the archived HTD signals within 10⁻⁹. At every sample the displacement magnitude was checked and the orientations and gyroscopes were identical. We kept the saved body motion, timestamps, mount rotations and tracking inputs fixed, then reapplied the original stance rule and extractor. All three settings activated on 65 of 66 standing clips and no moving clips. All 7,955 paper feature observations and all 968 eligible waveform clips remained.

| Shift | Feature ρ | ICC(A,1) | Trunk/head r at 1–3 Hz | Change in r [95% interval] |
|---|---:|---:|---:|---:|
| −3 cm | 0.6962 | 0.5845 | 0.6450 | −0.0037 [−0.0065, −0.0013] |
| Original | 0.6957 | 0.5836 | 0.6487 | Reference |
| +3 cm | 0.6959 | 0.5838 | 0.6489 | +0.0002 [−0.0021, +0.0022] |

![Timing and placement sensitivity in acceleration correlation](plots/05_sensitivity.png)

Bands and bars show pointwise 95% intervals from 5,000 paired participant draws. The left and right panels use different reference windows. The revised model's mean feature ρ changed by less than 0.001, yet the left shank's 1–3 Hz r changed from 0.384 to 0.422 toward the knee and 0.349 toward the ankle. Positive shifts point along the limb toward the extremity, along the foot toward the toes, and upward for lumbar, sternum and forehead. The hand axis extends the forearm. Both perturbations move every site together. They do not quantify strap rotation or random placement errors.

**Stance thresholds.** The [existing one-at-a-time checks](tables/05_stance.csv) gave standing ρ from 0.6347 to 0.6412 for the default and six variations. The 5 s hold also activated on one walk and one turn. The checklist's rounded upper value of 0.642 includes the separate continuous rule (ρ = 0.6419) in the [original ablation results](../tables/ablation/groups.csv).

[Timing waveforms](tables/05_offset_waves.csv) and [placement waveforms](tables/05_mount_waves.csv) include both signals, four bands and every site, region and task combination available in the paper. The paper's matched windows exclude both feet during standing. The [paper scorer](../../03b_uncertainty/test.py) fits a rotation on the other half of the window. It takes medians within participant, task and region, averages available tasks within participant and weights people equally. The time-shift calculation was cross-checked with `vimu.waveform_rows` on one clip per task. The [placement scores](tables/05_mount_groups.csv), [paired changes](tables/05_mount_contrasts.csv), [feature entries](tables/05_mount_entries.csv), [exact keys](tables/05_mount_entries_keys.csv), [coverage](tables/05_mount_support.csv) and [activation counts](tables/05_mount_stance.csv) follow the [comparison methods](../METHODS.md). Feature intervals use 2,000 participant draws.

## 6. Which clinical associations survive multiple testing?

The [clinical heatmap code](../../12_followup/clinical_heatmap.py) has 49 rows, including the pooled stride-time SD, and eight clinical columns. All **392 cells per model** were estimable. Under a complete null, a nominal 5% cutoff would give about 20 hits per map on average. The revised model had 114 nominal hits and **47 after Benjamini–Hochberg correction** at q ≤0.05. The baseline had 101 and 48, respectively.

| Clinical measure | Revised p <0.05 | Revised q ≤0.05 | GVHMR p <0.05 | GVHMR q ≤0.05 |
|---|---:|---:|---:|---:|
| Clinical Frailty Scale | 32 | 17 | 33 | 15 |
| Fried score | 23 | 9 | 21 | 12 |
| Clinic gait speed | 26 | 18 | 22 | 19 |
| Grip strength | 16 | 3 | 10 | 2 |
| Muscle thickness | 2 | 0 | 2 | 0 |
| Medication count | 10 | 0 | 9 | 0 |
| Total falls | 4 | 0 | 2 | 0 |
| Injurious falls | 1 | 0 | 2 | 0 |

![Revised model clinical correlations with surviving cells marked](plots/06_revised.png)

Stars indicate discoveries within each map. The [GVHMR heatmap](plots/06_gv.png) uses the same rule. A second correction over **all 784 cells together** retained 47 per model. Only one decision changed. GVHMR stride time against CFS moved from q = 0.0496 to 0.0502, close enough to the cutoff to be sensitive to Monte Carlo variation. Counts of surviving associations do not establish model superiority or predictive accuracy.

We kept the original heatmap's virtual-only eligibility, participant medians, pooled-stride definition, tied ranks and equal mean of key-specific Spearman coefficients. The largest absolute revised association was mean turning speed in Timed Up and Go against CFS (ρ = −0.846). It combined two estimates with 17 people each and 30 distinct people overall. Participants with a valid virtual value can contribute even when a worn feature is missing.

For each feature row, 999,999 shuffles reassigned clinical records among people with any contributing key. The same permutation applied to all sides and axes, with ranks recalculated on the people contributing to each key. A two-sided test counted shuffled absolute statistics at least as large as the observed value. Both numerator and denominator received a plus-one correction. Shuffles with a constant clinical score on any contributing key had undefined correlations and were excluded from that cell's denominator. This affected only injurious falls. [All coefficients, counts, p-values, q-values and flags](tables/06_clinical.csv) and [totals by measure](tables/06_counts.csv) are available.

## 7. What do the worst clips share?

We ranked the 968 clips with a finite **revised lumbar acceleration r at 0.1–6 Hz** within each task, breaking ties by clip ID. The three lowest clips per task came from ten distinct people in total. Four people appeared in more than one task. Three of the ten had CFS ≥4. The 15 clips spanned four cameras and showed no common duration cutoff.

| Task | Scored clips | Lowest r | Median r of worst three | Cameras among worst three | Median CFS | Median length in seconds, worst three / others |
|---|---:|---:|---:|---|---:|---:|
| Walking | 774 | −0.370 | −0.312 | ch1 ×1, ch5 ×2 | 3 | 6.18 / 6.17 |
| Timed Up and Go | 69 | −0.250 | −0.216 | ch5 ×3 | 2 | 4.41 / 4.68 |
| 360° turn | 31 | −0.001 | 0.243 | ch1 ×3 | 3 | 9.74 / 9.62 |
| Chair rise | 28 | 0.167 | 0.322 | ch1 ×1, ch2 ×2 | 2 | 12.81 / 16.82 |
| Standing | 66 | −0.226 | −0.201 | ch1 ×2, ch3 ×1 | 2 | 28.90 / 29.11 |

The most frequent cameras also dominate the [remaining clips](tables/07_failure_summary.csv). For example, ch5 captured 56 of the other 66 Timed Up and Go clips, and ch1 captured 26 of the other 28 turns. The worst three chair rises had a shorter median duration. The pattern does not hold across tasks. Each task's worst three came from three different people by observation, without enforcing distinct participants.

![Lowest-scoring revised clip for each of four tasks](plots/07_worst_signals.png)

The plot uses the lowest revised score in each displayed task. Gray shows the worn signal. Both rows use the same clip. Following [example_signals.py](../../12_followup/paper_figures/example_signals.py), the trace follows the worn signal's principal axis and r uses all three axes over the full valid stretch. Both methods' scores were recomputed and verified for all 15 clips. The [local clip list](../private/reviewer_checks/07_worst_clips.csv) includes IDs, camera, task, CFS, catalogue duration and valid signal duration. Keep this participant-level file private.

**Pauses remain a limitation.** We checked the [existing pause summary](tables/07_pauses.csv) against the saved observations. In ten pauses from eight participants, the continuous sway correction improved agreement in only three. Mean trunk/head r was **0.238 with correction and 0.318 with the refined body alone**. The correction's benefit during sustained standing did not extend reliably to short pauses within moving tasks.

## 8. Can we estimate a retest ceiling outside walking?

**No independent retest ceiling is available.** [The recording audit](tables/08_retest_coverage.csv) found one worn recording per participant and task condition. Chair rises, 360° turns and each eye condition had one clip per contributing person. The two eye conditions represent different tests. For Timed Up and Go, 28 of 35 people had multiple clips from the same recording. At most seven people had a repeated paired value for a given feature definition, below the ten-person threshold in the walking analysis.

Walking alone supported a within-session split-half estimate for every paper definition. Across 12 walking entries the [existing worn split-half result](../../12_followup/all_retest.csv) was approximately 0.74. Independent repeated trials would be needed to measure between-visit reliability for any task.

## Reproduction and file locations

From the repository root with the study data and environments available, run

```bash
bash Claude_try/new_pipline/13_comparisons/reviewer_checks/run.sh all
```

Pass a single item number from 3 to 8 to rerun it, or `check` to validate the existing results. The scripts use the lab CPUs with one numerical thread per worker. Set `WORKERS` to adjust parallelism. The runner resumes saved per-clip work for item 5. Use `FRESH=1` to regenerate that work after changing inputs or simulator code.

The [tables](tables/) contain aggregate results. The [PNG figures](plots/) and private data follow the project's Git exclusions. Participant-level caches and logs stay in `13_comparisons/private/reviewer_checks/`. [Verification](verify.py) checks the matched inputs, zero-shift and nominal references, permutation results, ranks and coverage. It writes the runtime versions and input, code and output checksums to `private/reviewer_checks/verified.json` under `13_comparisons`.
