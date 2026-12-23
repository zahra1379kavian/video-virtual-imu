# Frozen-Probe Fusion (FPF): fall-history classification by test, used three ways

**Protocol, frozen on 22 December 2026 before the first fit on the real fall labels.** Approved by the thesis author on that day. The pipeline is run once with these settings. Nothing below is changed after the results are seen; a later change is a new, exploratory analysis and is labelled so.

Checks done before the run, with no real fall label: [SMOKE.md](../../analysis/Claude_suggestion_FPF/SMOKE.md). Results: [results/Claude_suggestion_FPF](../../results/Claude_suggestion_FPF/README.md).

![Pipeline](../../results/Claude_suggestion_FPF/figures/pipeline.png)

## The name

- **Frozen:** both encoders are used as released; nothing in them is trained on the participants.
- **Probe:** a small ridge model reads each block: the encoder output, and the movement features picked in the training set.
- **Fusion:** the probes are joined by averaging their probabilities (encoder with features; IMU with video).

Every step is a published one. FPF is a label for the combination, not a new algorithm.

## What it does

One pipeline, used three times for every movement test: **IMU only, video only, IMU + video**.

- IMU = the real worn sensors. Video = the 2D body keypoints of the video. No virtual or camera-generated IMU.
- Each source gives two inputs for the test: the embedding of a published frozen encoder, and the movement features already extracted for that test.

## Rules

1. **One model = one test and one source.** Nothing from another test or the other source enters a model.
2. **The two sources meet only at the end:** IMU + video is the mean of the finished probabilities of the same person (late fusion).
3. **The encoders are never trained here.** No principal components.
4. **Nothing is tuned on the participants.**
5. **Held-out people are never used** for scaling, feature choice or fitting.

## Models

| | Model | What it is |
|---|---|---|
| 1 | **Encoder probe** | Ridge logistic regression on all 512 embedding values |
| 2 | **FPF (encoder + features)** | Mean of two probabilities: model 1, and a ridge model on 20 movement features |
| Reference | Features | The ridge model on the 20 features alone |

- **The pipeline picks the 20 features itself.** There is no fixed list. In every fit, with the training people only:
  1. take all movement measures of the test and source;
  2. drop a measure that more than a quarter of the people lack, fill the remaining gaps with the median, standardise;
  3. score each measure by the ANOVA F statistic: the distance between the mean of the cases and the mean of the others, relative to the spread inside the two groups;
  4. keep the 20 highest scores.
- This is the rule of the earlier pipeline (`ssl_tug_transfer/evaluate.py`), with one correction: a measure that separates the groups perfectly is now ranked first, not last.
- **Twenty is fixed before the run.** On made-up labels, 12, 15, 20, 30, 50 and "all" give the same result within 0.003 AUC ([SMOKE.md](../../analysis/Claude_suggestion_FPF/SMOKE.md), section 5).
- The run stores which features were picked and in how many training sets (`selected_features.csv`).
- A video measure exists once per camera; the copy most training people have is kept (the rule of the earlier pipeline).
- Inputs are standardised with the training people. Each block is scaled to unit total variance.
- Penalty fixed at C = 1. The same analysis with C = 0.01 and C = 100 is shown beside it and never used to choose.
- **Headline: model 2 (FPF).** In the smoke run it found a planted signal more often than model 1 (IMU 84 % against 66 %, video 46 % against 22 %). Model 1 is reported beside it.

## IMU source

- **Encoder:** UniMTS (Zhang et al., NeurIPS 2024), released checkpoint (SHA-256 `a9858c00…e93b220`), graph encoder, 5.19 million weights, frozen. Pre-trained on movement signals simulated from motion-capture skeletons. No clinical data.
- **Sensors:** lumbar, sternum, left foot, right foot. Pre-training used one to five sensors at a time, so four are fed. Each goes to its nearest body-model joint (7 to 10 cm).
- **Signal:** acceleration in m/s², resampled from 128 to 20 Hz, 10-second windows. A tail gets one window that ends with the recording. Recordings under 10 s are repeated to 10 s (the rule of the UniMTS release).
- **Per person:** mean of the window embeddings of the test.
- **Features:** all IMU movement measures of the test (22 to 197 usable).

## Video source

- **Encoder:** MotionBERT (Zhu et al., ICCV 2023), released weights (SHA-256 `02a9ee01…08eaf8`), 42 million weights, frozen. Pre-trained on motion capture and video keypoints by lifting 2D pose to 3D. No sensor data.
- **Input:** the stored 2D keypoints (17 body joints, 30 frames per second), converted and scaled with the release's own functions.
- **Windows:** inside the stretches where the person is seen (15 of 17 joints usable; gaps under half a second kept; stretches under 3 s not used). At most 243 frames (8.1 s, the pre-training length).
- **Cameras:** a camera is used for a test when it gives a usable window for at least 90 % of the people. This rule reads no label.
- **Per person:** mean over frames, joints and windows, then mean over the cameras (512 values).
- **Features:** all video movement measures of the test (19 to 220 usable).

| Test | People | Cameras | Windows per person (median) | People with every camera |
|---|---|---|---|---|
| Six-minute walk | 40 | 1, 2, 5 | 102 | 36 |
| 360° turn | 38 | 1, 2, 3, 5 | 8 | 37 |
| Five sit-to-stands | 38 | 1, 2, 3 | 9 | 38 |
| Timed Up and Go | 40 | 5 | 2 | 40 |
| Standing, eyes open | 39 | 1, 2, 3, 5 | 20 | 36 |
| Standing, eyes closed | 39 | 1, 2, 3, 5 | 20 | 37 |

## Validation

- **Discrimination:** leave-pair-out AUC. One case and one control are held out together, every step is redone on everyone else, and the pair counts as correct when the case scores higher.
- **Chance level:** 500 shuffles of the labels through the whole procedure, per result and for the best of all main results.
- **Interval:** people resampled 2,000 times on the fixed pair results (approximate), plus the range when one case is removed.
- **Flag counts:** leave-one-out, flagged when the held-out probability is at or above the share of cases among the training people. Descriptive only.
- The in-sample AUC is stored but is not a result: on random labels it is 0.85 to 0.97 while the held-out AUC is 0.49.

## Analyses

| | Outcome | People | Results |
|---|---|---|---|
| **Main** | ≥2 falls in the previous year | People with both sources: 40, 38, 38, 40, 37, 39 | 6 tests × 3 uses × 2 models |
| Second outcome | ≥2 falls over the previous and following year | Same, with a known following year | Same |
| IMU on everyone | Both outcomes | 40 (38 for eyes-open standing) | 6 tests × 2 models |
| Walking, external model | Both outcomes | 40 | A classifier trained on the LTMM cohort applied unchanged to the local lumbar embedding |

A test is not evaluated when it has fewer than four cases.

The external walking model is scored with the LTMM scaling (main). The same model with each cohort scaled by itself is shown beside it as a check.

## What is reported (fixed before the run)

- **Headline:** model 2 (FPF), main outcome (≥2 falls in the previous year), people with both sources, for each test and each use: IMU only, video only, IMU + video. That is 18 results.
- **Beside it:** model 1 (encoder probe) and the features-only reference, the second outcome, and IMU on everyone.
- **A result counts as above chance** when its shuffled-label p-value is below 0.05. With 36 main results (18 × two models), about two are expected below 0.05 by chance alone, so the p-value of the best of the 36 is reported as well.
- **Per result:** leave-pair-out AUC with its interval, the mean AUC of the shuffled labels, the p-value, and from leave-one-out: recall, precision and the four counts.
- **Figures:** (1) table of AUC, precision and recall by test and use; (2) AUC by test and use against the shuffled-label range; (3) the three models side by side. A table of the picked features.
- All results are reported, also those at or below chance.

## Smoke run (no real label), summary

| Question | Result |
|---|---|
| Over-fitting | Random labels give 0.47 to 0.52 held out in all 54 results |
| Under-fitting, IMU | A planted strong signal is recovered at 0.91 to 0.99 |
| Under-fitting, video | 0.54 to 0.93; Timed Up and Go is the weak spot |
| Encoders alone | Reproduce 14 to 51 % (IMU) and 0 to 29 % (video) of the hand-made measures |
| Real fall labels, other cohort (LTMM) | 0.71 with 73 people (p = 0.015); 0.65 ± 0.16 when cut to 6 fallers + 34 others |

## Known limits, fixed before the run

- **Six cases.** A true AUC near 0.7 to 0.8 is detected in one run of three to four. Under chance one result reaches 0.70 in 12.5 % of runs, and the best of 36 results is above 0.90 in one run of twenty. Only the shuffled-label p-values say whether a result is more than chance.
- **Video, Timed Up and Go:** one camera, two windows, 19 measures. A chance-level result there is not evidence of no difference.
- **IMU:** four of 15 sensors, acceleration only, 20 Hz. Quiet standing is what the encoder sees least.
- **Two encoders:** a difference between the IMU and video results mixes sensor and encoder.
- **Linear read-out:** a recent benchmark advises a non-linear head on frozen movement embeddings (Bräuer et al. 2026). Six cases cannot support one.
- The cohort has been analysed many times before. This is internal validation, not confirmation.
- LTMM contains walking only, so its fall labels are used for walking only.

## Published basis (each read, quotes kept in the session notes)

| Design choice | Source | What it says |
|---|---|---|
| Frozen encoder, linear read-out, tiny clinical cohort | Stefanova et al., arXiv:2608.13283 (2026) | 13 people with Parkinson's, leave-one-subject-out, frozen UniMTS with a linear probe: "efficient in a small-data regime and avoids overfitting" |
| UniMTS as the frozen IMU encoder | Bräuer, Cauchi, Strodthoff, arXiv:2608.13316 (2026) | "UniMTS is the best frozen feature extractor overall"; also advises a non-linear head |
| Mean embedding per person, logistic probe, fall risk | Delaney et al. (Sonata), arXiv:2604.18058 (2026) | Frozen encoder, mean-pooled embedding, logistic regression; LTMM fall risk AUC 0.670 |
| Frozen pose encoder with a linear classifier | Adeli et al. (Care-PD), arXiv:2510.04312 (2025) | Seven frozen motion encoders, MotionBERT included, for clinical gait scores |
| Keep hand-made features beside the encoder | Adeli et al., arXiv:2405.17817 (2024) | 23 people, leave-one-subject-out: hand-made features F1 0.66, MotionBERT 0.47; encoders "are not superior to traditional feature-based methods" |
| IMU + video by averaging probabilities | Huang et al., npj Digit Med 2020;3:136 | Late fusion: separate models per source, predictions aggregated; preferred with few samples |
| Leave-pair-out AUC | Geroldinger et al., Diagn Progn Res 2023;7:9 | Recommends leave-pair-out; pooled leave-one-out AUC is biased, most for ridge |
| Fixed penalty | Šinkovec et al., BMC Med Res Methodol 2021;21:199 | Tuned ridge is unstable in small or sparse data |

No published study uses this recipe for fall risk in a cohort near 40 people with fewer than 10 cases. That gap is why the smoke run was needed.

## Changes from the previous pipeline (`ssl_tug_transfer`)

| Previous | Now |
|---|---|
| Two encoders trained on walking of LTMM and GSTRIDE | Two published encoders trained on general movement, frozen |
| Local embedding from the six-minute walk only | Embedding from the recording of the test being classified |
| Walking embedding inside every test and every video model | One test and one source per model; video uses a video encoder |
| Two principal components per encoder | All 512 values, ridge |
| Twenty features from a fixed earlier selection | Twenty features picked inside every training set |
| Three-fold cross-validation with pooled AUC | Leave-pair-out AUC |
| Penalty and cutoff tuned in two inner folds | Fixed penalty, fixed flag rule |

## Where things are

| | Folder |
|---|---|
| Pipeline (this folder) | `algorithms/Claude_suggestion_FPF`: `embed.py`, `embed_video.py`, `pose.py` (frozen encoders), `evaluate.py` (models, validation), `external_walk.py`, `test_fpf.py` |
| Checks and figures | `analysis/Claude_suggestion_FPF`: `smoke.py`, `smoke_features.py`, `plot_*.py` |
| Outputs | `results/Claude_suggestion_FPF`: `main_run/`, `figures/`, `smoke/` |
| Large files (weights, LTMM, video parts) | `/Data/zkavian/unimts_task_probe` (outside the repository) |

```bash
P=classification_predictio_task.algorithms.Claude_suggestion_FPF
R=classification_predictio_task/results/Claude_suggestion_FPF
.venv/bin/python -B -m unittest $P.test_fpf
.venv/bin/python -B -m $P.evaluate --output $R/main_run --permutations 500 --workers 28
.venv/bin/python -B -m $P.external_walk apply --output $R/main_run
.venv/bin/python -B -m classification_predictio_task.analysis.Claude_suggestion_FPF.plot_results
```

## Sources

- Zhang X, et al. UniMTS: Unified Pre-training for Motion Time Series. NeurIPS 2024. arXiv:2410.19818. Weights: huggingface.co/xiyuanz/UniMTS (Apache-2.0).
- Zhu W, Ma X, Liu Z, Liu L, Wu W, Wang Y. MotionBERT: A Unified Perspective on Learning Human Motion Representations. ICCV 2023. arXiv:2210.06551. Weights: huggingface.co/walterzhu/MotionBERT (Apache-2.0).
- Stefanova V, Lamsal D, Genbrugge M, et al. Towards Context-Aware Clinical Motion Understanding in Daily Living at Home: Freezing of Gait Detection with Egocentric Vision. arXiv:2608.13283, 2026.
- Bräuer A, Cauchi B, Strodthoff N. Foundation models for movement data: Are they ready for prime-time? arXiv:2608.13316, 2026.
- Delaney B, Patel S, Xing Y, Dootson D, Sevegnani K, Antoniades C. Sonata: A Hybrid World Model for Inertial Kinematics under Clinical Data Scarcity. arXiv:2604.18058, 2026.
- Adeli V, Mehraban S, Ballester I, Zarghami Y, Sabo A, Iaboni A, Taati B. Benchmarking Skeleton-based Motion Encoder Models for Clinical Applications. arXiv:2405.17817, 2024.
- Adeli V, Klabučar I, Rajabi J, et al. Care-PD. arXiv:2510.04312, 2025.
- Huang SC, Pareek A, Seyyedi S, Banerjee I, Lungren MP. Fusion of medical imaging and electronic health records using deep learning. npj Digit Med 2020;3:136.
- Geroldinger A, Lusa L, Nold M, Heinze G. Leave-one-out cross-validation, penalization, and differential bias of some prediction model performance measures. Diagn Progn Res 2023;7:9.
- Šinkovec H, Heinze G, Blagus R, Geroldinger A. To tune or not to tune, a case study of ridge logistic regression in small or sparse datasets. BMC Med Res Methodol 2021;21:199.
- Ojala M, Garriga GC. Permutation tests for studying classifier performance. J Mach Learn Res 2010;11:1833–1863 (cited from memory, not re-read).
- Long Term Movement Monitoring Database (LTMM), version 1.0.0. PhysioNet. physionet.org/content/ltmm/1.0.0
