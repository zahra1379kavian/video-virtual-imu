# Experiment 22. Clinical information in the round-two signals against the body-model baseline: results

24 December 2026. Plan: [PLAN.md](PLAN.md), written before any signal was related to a clinical variable.
Figures: `Claude_try/figures/22_clinical_information/`. Tables: `Claude_try/tables/22_clinical_information/`.

## Answer

**No. The round-two signals do not carry significantly more clinical information than the baseline signals.**
Both sets order people on frailty, clinic gait speed and strength about as well as the worn sensors do, and they do
it equally well: mean concordance over the 35 clinical variables 0.706 (round two) against 0.686 (baseline),
difference +0.020 with a 95% interval of −0.006 to +0.048. No single variable differs after correction for multiple
comparisons (smallest adjusted p = 0.13).

The two sets are not interchangeable in every detail. Three patterns, none of which passes the plan's rule for a
difference among the clinical variables:

1. Round two **loses six movement features** the extractor can no longer compute, among them gait speed and stride
   length, the features most strongly related to frailty in the baseline.
2. In **standing with eyes open** the baseline orders people better on frailty and strength (−0.075, interval −0.122
   to −0.028). Most of this disappears once sex, age, height and weight are removed from the clinical variables.
3. The baseline carries more information on **body size** (weight, obesity): a difference that does survive
   correction, in the context family. This is information about who the person is, not about how they function.

## What was compared

| | Round two | Baseline |
|---|---|---|
| Figure | `figures/fall_combined/a40v2_oe/prior2_auc_by_test.png` | `figures/fall_combined/gvhmr_wimusim/prior2_auc_by_test.png` |
| Signal files | `private/fall/a40v2_oe/virtual_imu/` | `/Data/zkavian/reconstruct_sensors_by_camera/outputs/gvhmr_wimusim/virtual_imu/` |
| Files, people | 1,040 clips, 40 people | the same 1,040 clips, same samples per clip |

`a_trace_signals.py` follows the figure code back to these files and recomputes every checksum: all 2,080 files are
the ones the figures were made from. As a second check, the analysis loop of this experiment, run with the project's
logistic model on its paired cohorts and the fall outcome, reproduces every AUC stored with both figures (largest
difference 3 × 10⁻⁵, rounding of a stored table).

Each set is described three ways, with the same procedure: the frozen encoder's values, the study's movement
features (both exactly as the figures' models read them) and plain statistics computed from the signal files. The
figure's procedure is kept and the fall label is replaced in turn by each of 43 variables (35 clinical in four
families, 8 context). **Concordance** is the share of pairs of people that a model, fitted without the two, puts in
the right order on the variable: 0.5 is chance, 1 is perfect, and for a yes/no variable it is the held-out AUC of the
figures. Primary analysis: one model from all six tests, encoder + features, 38 people (37 for three variables).

## Main result (all six tests, encoder + features)

![Figure 1](../../figures/22_clinical_information/fig1_primary.png)

| Variables | Round two | Baseline | Worn sensors | Round two − baseline [95% interval] | Shuffled tables with a difference this large |
|---|---:|---:|---:|---:|---:|
| **All 35 clinical variables** | **0.706** | **0.686** | 0.694 | **+0.020 [−0.006, +0.048]** | 60% |
| Frailty (7) | 0.858 | 0.865 | 0.846 | −0.007 [−0.035, +0.024] | 94% |
| Strength, gait and muscle (9) | 0.775 | 0.776 | 0.772 | −0.001 [−0.025, +0.024] | 99% |
| Falls (7) | 0.680 | 0.634 | 0.668 | +0.046 [−0.051, +0.147] | 59% |
| General health (12) | 0.581 | 0.545 | 0.562 | +0.037 [−0.007, +0.081] | 41% |
| Context: person and body size (8) | 0.574 | 0.679 | 0.630 | −0.105 [−0.164, −0.037] | 6% |

- **Against chance.** Both sets are far above the shuffled clinical table overall (p = 0.0005, the smallest value
  2,000 shuffles allow). After Benjamini–Hochberg correction 13 of 35 variables are above chance for round two, 12 for
  the baseline and 14 for the worn sensors (Holm: 8 and 12). The twelve are shared: the Clinical Frailty Scale and
  its ≥ 4 cut, the Fried score and both its cuts, the frailty composite, clinic gait speed and both its cuts, grip
  strength, grip for sex, and weak-and-slow (SDOC sarcopenia). Round two's thirteenth is exhaustion (0.80 against
  0.72); the difference between the sets on it is not significant (p = 0.17), so this is not evidence that round two
  detects exhaustion better.
- **Between the sets.** No variable differs after correction (0 of 35; smallest adjusted p 0.13 Benjamini–Hochberg,
  0.22 Holm). Two have an unadjusted p below 0.05, one in each direction: the Fried score (baseline higher by 0.066)
  and diastolic blood pressure (round two higher by 0.128, with neither set above chance).
- **Reading rule of the plan.** The interval of the overall difference includes zero, the difference is smaller than
  what 60% of shuffled tables produce, and no variable survives correction: **no difference shown**.

What the numbers mean clinically, for either set: given two older adults, a model that has seen neither picks the
frailer one in about 82% of pairs (Clinical Frailty Scale), the slower walker in 85%, and separates people below
0.8 m/s from the rest with an AUC of 0.96. Grip strength is ordered correctly in about 70% of pairs. The signals
say little or nothing about ultrasound muscle thickness, medication count, blood pressure, pulse, the coded diagnoses
or falls during follow-up. For two or more falls in the previous year (the figures' outcome) both sets give 0.83,
which with six cases is not above chance after correction.

## By test, and by description of the signals

![Figure 2](../../figures/22_clinical_information/fig2_by_test.png)

![Figure 3](../../figures/22_clinical_information/fig3_overall_by_arm.png)

Mean concordance over the 35 clinical variables, encoder + features:

| Test | Round two | Baseline | Worn | Difference [95% interval] |
|---|---:|---:|---:|---:|
| 6-min walk | 0.691 | 0.697 | 0.717 | −0.006 [−0.029, +0.016] |
| 360° turn | 0.665 | 0.659 | 0.683 | +0.006 [−0.008, +0.020] |
| 5× sit-to-stand | 0.666 | 0.677 | 0.691 | −0.011 [−0.026, +0.003] |
| TUG | 0.659 | 0.658 | 0.713 | +0.001 [−0.026, +0.029] |
| Sway, eyes open | 0.539 | 0.614 | 0.564 | **−0.075 [−0.122, −0.028]** |
| Sway, eyes closed | 0.578 | 0.600 | 0.578 | −0.022 [−0.064, +0.024] |

- The clinical information sits in the **moving tests**. Either standing test alone is close to chance for most
  variables, for the worn sensors too.
- In the moving tests the two sets are the same within about ±0.02.
- **Sway, eyes open** is the one place with a consistent sign: the baseline is higher, most clearly in the features
  description (0.494 against 0.594) and for frailty and strength. The interval excludes zero, but 11% of shuffled
  tables give a difference this large, so the plan's two-part rule is not met. In the grid of 210 single-test
  comparisons, 28 have an unadjusted p below 0.05 (20 with the baseline higher, 17 of those in the two standing
  tests) and one survives correction: muscle thickness in eyes-open sway, where neither set is above chance.
- By description, all six tests: encoder values +0.013 [−0.012, +0.037], movement features +0.010 [−0.026, +0.046],
  plain signal statistics −0.009 [−0.024, +0.005], all three together +0.014 [−0.005, +0.035]. The plain statistics,
  which do not depend on the pretrained encoder or on the extractor, agree with the other two: the equality is not an
  artefact of an encoder that cannot see what round two changed.
- In the 6-min walk the **features** description is lower for round two (0.634 against 0.685, interval −0.092 to
  −0.015) and the encoder description slightly higher (+0.017); together they cancel. The next section explains the
  first.

## Single movement features (descriptive)

![Figure 4](../../figures/22_clinical_information/fig4_feature_correlations.png)

![Figure 5](../../figures/22_clinical_information/fig5_named_measures.png)

**Features each set provides** (present in 75% of the people who did the test):

| Test | Baseline | Round two | Lost in round two (people with a value: baseline → round two) |
|---|---:|---:|---|
| 6-min walk | 57 | 52 | gait speed, left and right (37, 32 → 11, 11); stride length (37, 32 → 11, 11); observed stride distance (37 → 14) |
| 5× sit-to-stand | 22 | 21 | peak upward velocity of the rise (36 → 6) |
| 360° turn, TUG, both sway tests | 28, 16, 197, 197 | the same | none |

These are the measures the extractor obtains by integrating acceleration along the nominal sensor axes; round two's
signals are in the worn sensors' axes. In the baseline they are among the strongest single relations in the data:
gait speed against the frailty composite −0.70 (worn sensors −0.90) and against clinic gait speed +0.68 (worn +0.97);
rise velocity against the frailty composite −0.52 (worn −0.68). Round two gains no feature in return.

**Features both sets provide.** In walking, turning, chair rise and TUG the two sets rank people almost identically
on the same feature (median agreement 0.95 to 1.00), so their relations to the clinical variables coincide (figure 4,
on the diagonal). These features are timing and orientation measures taken from the body model's orientation, which
round two does not change. In standing the two sets rank people differently on the same feature (median agreement
0.35 eyes open, 0.16 eyes closed), and round two's sway features agree better with the worn sensors' (0.40 and 0.50
against 0.24 and 0.24). The strength of the relation to the clinical variables is nonetheless the same in both sets
and in the worn sensors: mean absolute correlation over the 197 sway features and 35 variables 0.17 (round two), 0.16
to 0.18 (baseline), 0.16 (worn). A sway signal closer to the worn one is not thereby more informative about these
clinical variables, because worn sway itself relates to them only weakly in this cohort.

Other points from figure 5: timed measures relate to frailty in both sets nearly as in the worn sensors (360° turn
duration 0.59 and 0.59, worn 0.71; time to stand 0.58 and 0.58, worn 0.69; cadence −0.55 and −0.55, worn −0.58).
Stride-time variability has the wrong sign in **both** virtual sets (−0.32 and −0.33; worn +0.44) and swing-time
asymmetry carries nothing in either (0.0; worn 0.39): step-to-step variability is not recovered by either pipeline.

## Body size, and what remains without it

The context family is where the sets differ after correction: weight (round two 0.43, baseline 0.67; adjusted
p = 0.02) and obesity (0.16 against 0.65; adjusted p = 0.002; round two's value is below chance, the baseline's is
not above it). By test the baseline's advantage on person and body-size variables sits in the standing tests: from
eyes-closed sway alone the baseline orders sex at 0.75 and weight at 0.66 where round two gives 0.49 and 0.51 and the
worn sensors 0.48 and 0.48. The body model's standing signal therefore contains information about the person's build
that a worn sensor does not measure, and round two's standing signal does not contain it.

Because several clinical variables go with sex and build (grip strength above all), the clinical variables were
re-analysed after removing what sex, age, height and weight explain. **This was added after the first results and is
post hoc.**

![Figure 6](../../figures/22_clinical_information/fig6_adjusted.png)

- Mean over the 15 ordered clinical variables: round two 0.591, baseline 0.613, difference −0.022 [−0.054, +0.009].
  No variable differs after correction.
- Frailty composite 0.74 in both sets (worn 0.72) and clinic gait speed 0.79 in both (worn 0.82) stay well above
  chance: both sets measure function beyond who the person is.
- The eyes-open sway difference falls from −0.075 to −0.032 [−0.080, +0.013]. This is consistent with the baseline's
  advantage in standing coming largely from build rather than from sway, but the adjusted and unadjusted intervals
  overlap and the comparison was not planned.
- By description the picture sharpens: encoder values favour round two (+0.030 [+0.011, +0.051]) and movement
  features favour the baseline (−0.044 [−0.082, −0.008]), the latter with the lost gait features.

## Checks

| Check | Result |
|---|---|
| The loop reproduces the stored fall AUCs of both figures | yes, to 3 × 10⁻⁵ |
| Fast ridge engine against a brute-force implementation | identical pair outcomes on 120 random training splits |
| Shuffled clinical table, mean concordance | 0.499 |
| Yes/no variables with the figures' own logistic model (20 variables) | round two 0.751, baseline 0.715 (ridge regression on the same variables: 0.749, 0.717); correlation between the two models' concordances 0.997; no variable differs (smallest p 0.17) |
| Ridge penalty 0.04 and 400 in place of 4 | overall difference +0.028 and +0.005 |
| All three descriptions together | +0.014 [−0.005, +0.035] |

## What 38 to 40 people can and cannot show

- The 95% interval of one variable's difference has a median half-width of 0.11 (0.09 for ordered variables, 0.14
  for yes/no variables). A true difference below roughly 0.15 on a single variable cannot be established here, less
  still after correction for 35.
- The overall mean is tighter: half-width 0.027. An average advantage of about 0.04 or more for either set would
  probably have been seen. The data therefore support "the two sets are within a few hundredths of each other on
  average", which is stronger than "no difference found".
- The intervals resample people without refitting the models and are somewhat too narrow; the shuffled tables show
  what model fitting alone produces when a variable is unrelated to the signals (95% of absolute mean differences
  below 0.077). The plan required both.
- A variable above chance in one set and not in the other is not a difference between the sets. No such contrast is
  used as evidence here.

## Limits and notes

- The second image path in the request was the same as the first; the baseline figure was taken to be
  `figures/fall_combined/gvhmr_wimusim/prior2_auc_by_test.png`, the only figure made from the stated baseline folder.
- Diabetes, hypertension, heart or vascular disease, bone/joint/muscle condition, CNS-active drug and the number of
  diagnoses were coded by keyword from AI-transcribed handwriting that carries unreviewed fields
  (`private/clinical_information/free_text_coding.csv` holds the text beside each code). None is above chance in
  either set; they should not be cited without checking the coding.
- "A fall during follow-up" uses the summary sheet's `1-year f/u` column, whose coding is not documented in the
  forms. It is not above chance in any set, the worn sensors included.
- The frailty composite and the SDOC and World Falls Guidelines groupings were built here from the available fields.
- The worn-sensor reference uses the original analysis's four-site encoder values; it is a reference, not a third arm
  of the test.
- The clinical variables are correlated (several are cuts of the same scale), so "13 of 35" counts far fewer than 13
  independent findings.
- Exploratory throughout: one cohort, no held-out people left for confirmation.

## What follows for the pipeline

- For predicting clinical status from all six tests, the body model alone is as good as round two; the gain of round
  two in waveform agreement does not translate into more clinical information with these models and this cohort.
- The loss in the features description is avoidable. Gait speed, stride length and rise velocity fail because the
  extractor integrates along the nominal axes; computing those measures from nominal-axis signals (or rotating round
  two's signals back for them) should restore them. Whether round two's values would then relate to the clinical
  variables better than the baseline's is not known; the shared walking features suggest parity.
- The standing result is a caution for any claim built on sway: the baseline's apparent information in standing
  includes the person's build, and the sway signals that agree best with worn sensors relate only weakly to the
  clinical variables recorded here.

## Files

| | |
|---|---|
| `a_trace_signals.py` | figure → model inputs → signal files, checksums |
| `b_clinical.py` | the 43 variables (`tables/.../variables.csv`; person-level table in `private/`) |
| `c_descriptors.py` | plain signal statistics from the signal files |
| `d_concordance.py` | leave-pair-out engine: `check`, `main` (2,000 shuffles), `penalty`, `logistic`, `adjusted` |
| `e_statistics.py` | intervals, jackknife tests, corrections: `primary.csv`, `concordance_all.csv`, `overall.csv`, `sensitivity.csv`, `adjusted*.csv` |
| `f_features.py` | `feature_availability.csv`, `feature_correlations.csv`, `feature_correlation_summary.csv`, `named_measures.csv` |
| `g_figures.py` | the six figures |
| `run_all.sh` | everything in order (about 35 minutes on 16 cores) |
