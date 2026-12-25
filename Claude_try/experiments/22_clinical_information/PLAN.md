# Experiment 22. Do the round-two signals carry more clinical information than the body-model baseline? Plan

Written 24 December 2026, after the signal files were traced and the clinical table was assembled (`a_trace_signals.py`,
`b_clinical.py`: neither reads the other's data) and before any relation between a signal and a clinical variable was
computed in this experiment.

Already seen, and therefore not new evidence here: the fall-history AUCs of the two figures (previous-year outcome,
all six tests: 0.85 round two, 0.83 baseline) and the seven measure-by-four-outcome correlations of experiment 21.

## Question

Do the virtual-IMU signals of the round-two pipeline (`a40v2_oe`) predict or separate the participants' clinical
characteristics better than the baseline signals (GVHMR + WIMUSim, the body model alone), beyond what chance and 40
participants allow?

## Signals

The two sets behind `figures/fall_combined/{a40v2_oe,gvhmr_wimusim}/prior2_auc_by_test.png`. `a_trace_signals.py`
follows the figure code back to the files and recomputes every checksum: 1,040 files per set, all identical to the
inventory recorded when the figure was made, the same clips with the same number of samples in both sets, 40 people.

| Set | Signal files | What the figure's models read (written by the project's `prepare.py` from those files) |
|---|---|---|
| Round two | `Claude_try/private/fall/a40v2_oe/virtual_imu/<person>/<task>/<condition>/<clip>.h5` | `Claude_try/private/fall/a40v2_oe/local/` |
| Baseline | `/Data/zkavian/reconstruct_sensors_by_camera/outputs/gvhmr_wimusim/virtual_imu/...` | `~/fall_project/.../Claude_suggestion_FPF/virtual_IMU/local/gvhmr_wimusim/` |

Three descriptions of each set, identical procedure for both:

1. **Encoder values**: the frozen UniMTS encoder's 512 values per person and test (`embeddings_imu_all15.csv`), as in
   the figure. Accelerometers of all 15 sites.
2. **Movement features**: the study's gait, turn, chair-rise and sway measures (`subject_features.csv`), as in the figure.
   Accelerometer, gyroscope and orientation.
3. **Plain signal statistics** (new, `c_descriptors.py`, read from the signal files themselves): per test, site and
   sensor type, eight statistics that do not depend on the sensor's axes (size of the movement overall, in three
   frequency bands and of its rate of change; two frequency measures; regularity). A check that does not rely on the
   pretrained encoder or on the extractor, whose gait and chair-rise measures assume the nominal axes.

Reference, not tested: the worn sensors as the original fall analysis reads them (encoder values from four worn
sites, worn movement features).

## Clinical variables

`b_clinical.py`, from `clinical_combined.csv` and the forms' free text; listed with group sizes in
`tables/22_clinical_information/variables.csv`. 43 variables, fixed before the analysis:

- **Frailty (7)**: Clinical Frailty Scale, CFS ≥ 4, Fried score, Fried ≥ 1, Fried ≥ 3, exhaustion, a composite of CFS,
  Fried, gait speed and grip for sex.
- **Strength, gait and muscle (9)**: clinic gait speed, < 0.8 and < 1.0 m/s, grip strength, grip relative to own sex,
  low grip (SDOC cut-offs), ultrasound muscle thickness, the same relative to own sex, weak-and-slow (SDOC sarcopenia).
- **Falls (7)**: number of falls in the previous year, ≥ 1, ≥ 2 (the figure's outcome), a fall during follow-up,
  ≥ 2 over both periods, the study's high-risk group, high risk under the World Falls Guidelines (approximated).
- **General health (12)**: number of medications, polypharmacy, number of diagnoses, diabetes, hypertension, heart or
  vascular disease, bone/joint/muscle condition, CNS-active drug, leisure walking per week, blood pressure, pulse.
  The diagnosis and drug-class variables are coded by keyword from AI-transcribed handwriting and are not verified.
- **Person and body size (8)**: age, age ≥ 75, sex, height, weight, BMI, obesity, subcutaneous fat. Reported as
  context: a signal can carry these through body shape without measuring how a person moves.

A yes/no variable needs at least six people in the smaller group (the figure's outcome has six). The first four
families (35 variables) form the family of clinical tests. Injurious falls (5 people) and weight loss (3) are too rare.

## Model and validation: the figure's procedure with the fall label replaced by each clinical variable

- People: everyone with a recording of the test (38–40); for "all six tests", everyone with all six.
- **Leave-pair-out**: for every pair of people who differ on the variable, the models are fitted on all other people
  and asked which of the two has the higher value. The share of pairs ordered correctly is the **concordance**; for a
  yes/no variable it is exactly the figure's held-out AUC. 0.5 is chance, 1 is perfect. One scale for yes/no, ordered
  and continuous variables.
- Models: the project's preparation steps called from its own modules (`ev.rotate`, `resample.transform`). Encoder model:
  ridge on standardised encoder values. Features model: one feature per construct, present in 75% of the training
  people, median fill, standardise, the 20 with the strongest univariate relation in the training people, ridge.
  **Encoder + features**: mean of the two models' held-out differences. This is the primary description, as in the figure.
- One change, needed for ordered and continuous variables and to afford shuffles for 43 variables: ridge **regression**
  on the variable (yes/no as 0/1, others as normal scores of their ranks) in place of logistic ridge. Penalty 4, the
  value at which the two losses have the same curvature at the figure's C = 1. Nothing is tuned on the participants.
  Checks: (i) penalty 0.04 and 400; (ii) for yes/no variables, the figure's own logistic model; (iii) with the
  project's logistic functions and its paired cohorts, the loop must reproduce the stored AUCs of both figures.
- Primary analysis: **all six tests together, encoder + features** (the figure's last row). Secondary: each test
  alone; encoder alone; features alone; plain signal statistics; all three descriptions together.

## Statistics

Per variable and set:
- concordance, and a one-sided p-value against 2,000 shuffles of the clinical table across people (the same shuffles
  for every variable and both sets, every step that reads the variable repeated).

Round two against baseline, per variable (people are the unit; the same people, pairs and folds for both sets):
- difference in concordance with a 95% interval from resampling people (10,000 draws; models not refitted);
- **primary test**: jackknife over people of the difference, t distribution (for a yes/no variable this is DeLong's
  test for two correlated AUCs up to small-sample terms);
- as in experiment 19, the share of shuffles with a difference at least as large (what unrelated variables produce).

Multiple comparisons:
- Benjamini–Hochberg at 5% across the 35 clinical variables, separately for "above chance" (each set) and for
  "round two differs from baseline"; Holm-adjusted values reported beside them. The eight context variables are
  corrected among themselves. The secondary grid (6 tests × 35 variables) is corrected as one family of 210.
- One overall test: mean concordance over the 35 clinical variables, round two minus baseline, with the resampling
  interval and the shuffle distribution (the shuffles keep the correlation between variables).

## Reading rule, fixed now

- "Round two carries more clinical information" only if the overall mean difference has an interval excluding zero
  and exceeds 95% of the shuffled differences, or at least one variable's difference survives the correction in the
  primary analysis. The same rule in the other direction.
- A variable above chance in one set and not in the other is **not** a difference between the sets.
- Otherwise: "no difference shown", with the size of difference this cohort could have shown (from the intervals).
- What 40 people resolve: the standard error of one concordance is about 0.05 for a continuous variable, 0.08–0.12 for
  a yes/no variable with 6–12 people in the smaller group; of a paired difference roughly 0.03–0.08.

## Interpretable layer (descriptive)

- Which movement features each set provides (75% rule), by test, and which are lost or gained.
- For every clinical variable and every feature both sets provide: Spearman correlation across people in each set,
  plotted one against the other. Named, clinically established measures (gait speed, cadence, stride-time variability,
  TUG and turn duration, chair-rise duration and power, sway size, path and frequency) are tabulated against the
  main clinical outcomes with a participant-resampling interval for the difference between sets.

## What would change the conclusion

If the two sets gave the same concordance only because the encoder is blind to what round two changes, the plain
signal statistics would show a difference that the encoder does not. If round two's features arm were lower only
because the extractor fails on its axes, the loss would sit in the features arm and in the tests with lost features,
not in the encoder arm.
