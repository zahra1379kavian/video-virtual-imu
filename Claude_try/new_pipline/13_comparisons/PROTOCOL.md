# Analysis plan for replacements and ablations

**Recorded 28 December 2026 during input reconstruction, before scoring the new arms.** This is a retrospective experiment. The original results and the cohort have already informed design choices. No threshold or model will be selected from these comparisons. All arms, including failed extractions and unfavorable results, are retained.

## Population and estimands

* Use the 969 evaluation clips that pass the paper's original reconstruction check, excluding the five development participants. Do not add easier cases for models that can handle the 31 excluded clips. Task labels are available for extraction, grouping and repeating the original input sampling schedule. There is no task routing in the new reconstruction algorithms.
* Anchor the analysis by reconstructing the original nine-method feature intersection and its results. Use the same clip IDs, exact feature keys, worn measurements and finite observations. For each experiment add its arms to this intersection before the participant median. Use this shared support for within-experiment rankings and direct contrasts. Also report pairwise support against the anchor to detect losses to the joint mask. Always display the corresponding matched reference. No mean imputation, model-dependent reference, clock refit or gain calibration.
* Two principal outcomes are mean feature Spearman ρ over the same estimable entries, and trunk/head 1–3 Hz acceleration correlation with worn IMUs. These test between-person ordering and time-resolved motion separately. Include mean ICC(A,1), moving and standing subsets, availability, angular velocity, amplitude, fixed-axis correlation, RMSE and task/region/frequency breakdowns. The CFS analysis is a secondary check of preservation of associations. The 48 entries use the original extractor throughout, without substituting a new stride detector.
* Reuse the paper's key minimum of 10 participants, equal weight per key within entry and equal weight per entry. Show losses of keys as well as entries. For waveforms use the original scored site windows, frozen lag, cross-half rotations, 2.5 s minimum, same filters and aggregation. Retain the paper's 2,000 joint participant bootstrap replicates for features and 5,000 for waveform contrasts. Report paired changes as **reference minus alternative**. Use additional simultaneous intervals for principal contrasts, via the 95th percentile of the maximum absolute centered bootstrap deviation divided by the bootstrap SD, resampling the same people across the family. Zero-variance contrasts remain descriptive. Secondary analyses are descriptive, without feature-wise discovery claims.

## Experiment 1

Compare the full GVHMR → HTD-Refine → WIMUSim pipeline with the following alternatives. Keep the identical quiet-stance rule on each method's own kinematics. Compare all five to the reference for both principal outcomes as one family. Use the same 30 Hz timeline, camera, subject boxes, keypoints, HMR2 image descriptors, nominal 15 sites, filtering, target timestamps, evaluator and hardware assumptions where applicable. Do not tune pretrained models on the cohort.

| Body | Temporal processing | Simulator | Question |
|---|---|---|---|
| GVHMR | SmoothNet | WIMUSim | Can a pretrained pose filter substitute for video-conditioned optimization? |
| GVHMR | HTD-Refine | IMUSim | Do simulator dynamics matter on identical input motion? |
| WHAM | Native | WIMUSim | Can a second global motion estimator with contact-aware refinement replace the upstream pair? |
| WHAM | SmoothNet | WIMUSim | Does a second body estimate work under the same temporal filter? |
| WHAM | SmoothNet | IMUSim | What survives a three-stage replacement? |

Use WHAM with static camera and no flip augmentation, adapting its inputs to the shared detector and features. Use published 32-frame 3DPW/SPIN SmoothNet on local 6D rotations including the root and centered metric translation, stride one and overlap averaging. IMUSim uses the same motion low-pass and mounting geometry with its own continuous trajectory and ideal sensors. Include a jerk-matched nonlearned control with stance enabled and the original per-sensor selector as contextual benchmarks. Matching jerk uses the refined output and is a diagnostic only. Isolate body effects through WHAM versus GVHMR with **the same** SmoothNet or no additional refinement. No inference about HTD-Refine on WHAM.

## Experiment 2

Cross HTD-Refine on/off with the entire Lucas–Kanade stance branch on/off, keeping nominal frames and WIMUSim. Compare the full model to the other three cells for both principal outcomes as one family. Report interaction as the difference in the benefit of the stance branch with and without refinement. Include the gain on standing separately. No claims of independence of the two modules.

* Test multi-view noise attenuation off, main view only (compare with unattenuated multi-view), gravity only, and translation only with static gravity retained. These distinguish denoising, observation geometry and the two physical terms.
* Compare AllTracker and Lucas–Kanade for body-patch displacement at a shared 0.1–2 Hz passband. Keep background registration and anatomical axes fixed. Also compare restricted and full bandwidth for Lucas–Kanade. Contrast adding the earlier all-motion patch correction with the final stance-only rule.
* Vary one constant at a time around 0.05 m/s, 10 s and 0.45 of body height. Use 0.04 and 0.06 m/s, 5 and 15 s, 0.40 and 0.50. Include the existing continuous stillness alternative. Report actual activation as well as agreement. These are sensitivity analyses, not an optimization grid.

### Additional descriptive check

The original equal-entry mean gives standing 20 of 48 votes. Alongside it, report the result when the five tasks receive equal weight. This secondary check was added after reproducing the original tables, before examining any new method comparisons. It does not change the two principal outcomes.
