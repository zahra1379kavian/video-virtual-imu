# Smoke run: does the pipeline over-fit or under-fit?

22 December 2026. **No real fall label was used.** The real evaluation code ran on the real recordings of the 40 participants, with labels that were made for this test. Code: `smoke.py`, `smoke_features.py` (this folder), `external_walk.py small` (`algorithms/Claude_suggestion_FPF`). Numbers: `results/Claude_suggestion_FPF/smoke/`.

![Smoke run](../../results/Claude_suggestion_FPF/figures/smoke.png)

## Answers

| Question | Answer | Evidence |
|---|---|---|
| Does it over-fit (report a signal that is not there)? | **No.** | Random labels: held-out AUC 0.47 to 0.52 in all 54 results |
| Does it under-fit (miss a signal that is there)? | **No for the IMU. Partly for video.** | A planted strong signal is recovered at 0.91 to 0.99 with the IMU, 0.54 to 0.93 with video |
| Are the two frozen encoders enough alone? | **No.** | They reproduce at most half of the hand-made movement measures; adding the features raises detection from 66 % to 84 % (IMU) and from 22 % to 46 % (video) |
| What is the real limit? | **Six cases.** | A true AUC near 0.7 to 0.8 is detected in only one run in three to four |

## 1. Random labels (over-fitting)

Six random people were called "cases". 300 runs for each of the 6 tests, 3 uses and 3 models.

| | Fitted people (in-sample) | Held-out people |
|---|---|---|
| Mean AUC | 0.85 to 0.97 | **0.47 to 0.52** (overall 0.494) |

- The in-sample AUC looks excellent on pure noise. It says nothing, and it is not reported as a result.
- The held-out AUC stays at chance for every test, source and model.
- Spread of one held-out result under chance: SD 0.18. One result reaches 0.70 in 12.5 % of runs and 0.80 in 2.7 %. The 95th percentile is 0.77.
- The best of the 36 main results of a random run is typically 0.79 and above 0.90 in one run of twenty. (Approximate: here each test had its own random labels.)

## 2. Planted signal (under-fitting)

The six cases were chosen by one real movement measure of the test, plus noise of known size. The "planted strength" is the AUC of that measure itself for the planted labels.

| Test | Planted measure (worn sensors) |
|---|---|
| Walk | gait speed (slowest) |
| 360° turn | turn duration (longest) |
| Sit-to-stand | rising duration (longest) |
| Timed Up and Go | outward walk duration (longest) |
| Standing, eyes open and closed | horizontal sway acceleration (largest) |

Held-out AUC, mean over the six tests (40 runs per noise level):

| Planted strength | IMU: encoder | IMU: encoder + features | Video: encoder | Video: encoder + features | IMU + video: encoder + features |
|---|---|---|---|---|---|
| 1.00 | 0.91 | 0.95 | 0.71 | 0.83 | 0.95 |
| 0.90 | 0.81 | 0.85 | 0.64 | 0.73 | 0.83 |
| 0.78 | 0.65 | 0.68 | 0.56 | 0.61 | 0.67 |

Share of runs in which the result is above 95 % of the random-label results ("detected"):

| Planted strength | IMU: encoder | IMU: encoder + features | Video: encoder | Video: encoder + features | IMU + video: encoder + features |
|---|---|---|---|---|---|
| 0.90 | 66 % | **84 %** | 22 % | 46 % | 78 % |
| 0.78 | 28 % | 35 % | 13 % | 20 % | 33 % |

- **IMU:** a strong signal is recovered almost fully. With features the result is better on average (0.95 against 0.91); in three tests it is 0.01 to 0.03 lower.
- **Where each part helps (strength 1.00, IMU):** Timed Up and Go: encoder 0.94, features 0.76, both 0.93. Standing: encoder 0.90 to 0.92, features 0.99, both 0.99. Turn: encoder 0.79, features 0.90, both 0.91.
- **Video:** the encoder alone is weak for standing (0.59 to 0.66) and turning (0.65). The planted measures come from the worn sensors, so video has the harder job here.
- **Video, Timed Up and Go is the weak spot:** encoder 0.71, with features 0.54. One camera, two windows per person, 19 video measures. A chance-level result there will not mean "no difference".
- **Penalty:** the same test with a 100 times stronger and a 100 times weaker penalty gives 0.86 and 0.80 against 0.85 (IMU, encoder + features). The fixed value is not the weak point.

## 3. What the frozen encoders see

Share of the hand-made movement measures that a ridge read-out of the frozen embedding reproduces in held-out people (rank agreement of 0.5 or more):

| Test | IMU encoder, IMU measures | Video encoder, video measures |
|---|---|---|
| Walk | 51 % of 80 | 28 % of 81 |
| 360° turn | 33 % of 24 | 29 % of 21 |
| Sit-to-stand | 33 % of 21 | 26 % of 19 |
| Timed Up and Go | 18 % of 28 | 0 % of 19 |
| Standing, eyes open | 24 % of 197 | 13 % of 159 |
| Standing, eyes closed | 14 % of 189 | 0 % of 124 |

The encoders were trained on general movement. They see walking best and quiet standing least. The movement features carry information the encoders do not.

## 4. Real fall labels of another cohort (LTMM, public)

The IMU model (frozen UniMTS, ridge) on the lower-back sensor of the laboratory walk. These are not the local participants.

| | Leave-pair-out AUC |
|---|---|
| All 73 people (35 fallers) | **0.71**, shuffled labels 0.50, p = 0.015 |
| Cut down to 6 fallers + 34 others, 500 draws | mean 0.65, SD 0.16, 5th to 95th percentile 0.35 to 0.87 |
| Same size, shuffled labels | mean 0.50, SD 0.18, 95th percentile 0.75 |
| Cut-down draws above that 95th percentile | 27 % |

- The frozen encoder carries real fall information in walking of older adults.
- At the local sample size the same real signal is found in about one draw of four. One run cannot prove or disprove a signal of this size.

## 5. The feature step: how many features?

Same kind of test, scored for six feature counts at once (`smoke_features.py`). Three kinds of planted signal, all of strength 0.90: one clinical measure, the sum of five random measures, and the main direction of all measures. 1,200 planted runs and 720 random-label runs.

| Features picked | 12 | 15 | 20 | 30 | 50 | all |
|---|---|---|---|---|---|---|
| Random labels, held-out AUC (encoder + features) | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 |
| Planted signal, held-out AUC (encoder + features) | 0.780 | 0.780 | 0.780 | 0.781 | 0.781 | 0.778 |
| Planted signal, share detected | 58 % | 58 % | 59 % | 60 % | 61 % | 60 % |
| Difference to 20 (AUC, with its standard error) | 0.000 ± 0.001 | 0.000 ± 0.001 | | +0.001 ± 0.001 | +0.001 ± 0.001 | −0.003 ± 0.001 |

- **The count hardly matters between 12 and 50.** No count over-fits, and none is reliably better than 20. So 20 is kept.
- Only the walk and the two standing tests have many more candidates than 20 (81 to 220). There, 30 or 50 is at most 0.005 higher on average. Turn, sit-to-stand and Timed Up and Go have 19 to 35 candidates, so "top 20" is most or all of them.
- The 20 picked features are not 20 separate pieces of information. They behave like about 2 independent measures in standing, 3 in walking and 5 to 8 in the other tests (planted labels).

## Other checks

| Check | Result |
|---|---|
| Unit tests on invented data | 17 of 17 pass |
| Feature routine against the routine of the earlier pipeline | Largest difference 0, same 20 names in 72 of 72 checks (IMU and video, all six tests) |
| Test recognised from the embedding (chance 1 in 6) | IMU 192 of 238, video 193 of 234 |
| Video pooling: mean over joints against joints kept apart | Same coverage; the simpler one (512 values) is kept |
