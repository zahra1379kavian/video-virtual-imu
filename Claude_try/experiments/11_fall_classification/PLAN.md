# Experiment 11. Fall classification with the new signals: plan

Written 24 December 2026, before any fall label was read by this experiment and before any of its models was run.

## Question

The fall-classification figure `clinical_application/results/Claude_suggestion_FPF/virtual_IMU/figures/prior2_auc_by_test.png`
was made from the routed export. Does it change when the same analysis, with unchanged code, reads the signals of the
recommended pipeline instead?

The earlier parts of `Claude_try` did not answer this. Their classification test was recognising which task a signal
comes from, not fall history.

## Why a change is not expected (prediction made before the run)

- The fall models are trained and tested on the same kind of signal. A fixed rotation per site and task and fixed gains
  per frequency band change every person's features in nearly the same way, so they should change the ranking of people
  very little. Most of the downstream gain found so far was of this kind.
- No method improved how people are ranked (Pearson r across people about 0.7 for every method).
- In standing, where the worn sensors classify best (AUC 0.89 and 0.93), the recommended signals agreed less well with
  the worn sensors on sway magnitude (ICC 0.45 and 0.43 against 0.58 and 0.52 for the routed export).

Predicted result: mean AUC over the six tests within about 0.05 of the routed export (0.723), no gain in standing.

## Signals

Fall labels are never read when signals are generated. All 40 people are needed, so the frozen recipe
(`08_confirm/FROZEN.md`, unchanged settings) is refitted in 8 participant folds over all 40 people: every person's
signals come from mount rotations, a translator and gains fitted on the other 35 people.

| Set | Signals | Role |
|---|---|---|
| `a40_hyb5` | recommended recipe | primary |
| `a40_r_mount_eq2` | frame and spectrum calibration only | ablation |
| `a40_tr_v2` | translator alone (minimum error) | ablation |
| `delivered_hyb5` | the 35 evaluation people exactly as exported, the 5 development people from a fit on those 35 | sensitivity to how the recipe was fitted |
| `rout_check` | the routed export itself, run through the wrapper | must reproduce the existing result exactly |

Existing results are used as they are: routed export, body model (`gvhmr_wimusim`) and worn sensors.

## Analysis

The existing code in `classification_predictio_task/algorithms/Claude_suggestion_FPF` is run unchanged (UniMTS on three
groups of five sites, the project's movement features, ridge models, leave-pair-out AUC, 500 label shuffles). Only the
folder it reads and the folder it writes are redirected, from outside, to `Claude_try/private/fall/`.

- Primary measure: outcome two or more falls in the previous year, model FPF (encoder + features), virtual IMU only,
  paired cohort. AUC per test and the mean over the six tests.
- Secondary: features-only and encoder-only models, and the two-year outcome. Reported, not used for the conclusion.
- Difference to the routed export, with two measures of uncertainty:
  1. interval from resampling people 2,000 times with the held-out pair outcomes fixed (as the existing intervals);
  2. the same difference on the 500 shuffled label sets, which are identical across runs. This shows how large a
     difference arises with no relation between labels and signals.

## Reading the result

There are six cases among 37 to 40 people. One case moving a few ranks changes an AUC by 0.01 to 0.03.

- "Improved" only if the mean difference to the routed export has an interval that excludes zero and is larger than
  95% of the shuffled differences.
- Otherwise: "no improvement shown". A single test with a higher AUC is not a result.
- The same rule applies in the other direction ("worse").
