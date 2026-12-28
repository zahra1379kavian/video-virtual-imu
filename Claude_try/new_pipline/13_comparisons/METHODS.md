# Methods and reproducibility

## Comparison design

The target is the model denoted `htd_quiet_dn` in [the source of the paper figures](../12_followup/paper_figures/labels.py). The starting estimates come from [GVHMR](https://zju3dv.github.io/gvhmr/), which reconstructs motion in a gravity-aligned world. [HTD-Refine](https://github.com/ant-research/HTD-Refine) fits the trajectory to additional estimates of image keypoints, velocity and acceleration. [WIMUSim](https://www.frontiersin.org/journals/computer-science/articles/10.3389/fcomp.2025.1514933/full) simulates the worn sites from the body, its motion, the mount geometry and a hardware model. The study uses ideal hardware. The quiet-stance term modifies the simulated trunk and head accelerometers when movement is slow and upright. No other patch correction runs in the reference.

All model outputs are evaluated against the original worn measurements. The 35 evaluation participants are disjoint from the five development participants. All 40 had already contributed to the research program. The gate, inclusion rules and model choices have a history of evaluation here. This is an exploratory comparison on a reused cohort. The [analysis plan](PROTOCOL.md) records which tests were designated for this comparison.

### Frozen data

| Task | Eligible clips |
|---|---:|
| Walking | 774 |
| Timed Up and Go | 70 |
| Chair rise | 28 |
| 360° turn | 31 |
| Standing with eyes open or closed | 66 |
| **Total** | **969** |

The [follow-up coverage audit](../12_followup/README.md) documents the 31 exclusions from 1,000 evaluation clips. Twenty-six archived motions were inconsistent with stored signals, three lacked a recovery recipe and two lacked a stored motion. No new arm can introduce clips outside this set. One Timed Up and Go clip has no eligible waveform window. The clinical extractor can yield a different set of finite features on each clip. Its coverage is counted separately.

The comparison uses the existing camera and person track on each clip. The input timeline is 30 Hz. The camera is static. For 222 clips the HMR2.0a tokens, 17 image keypoints, boxes and intrinsics were stored. For 747 recovered clips [encode.py](encode.py) runs the original recovery routine up to the temporal network input, using the original recordings and the same time grid and crop sampling. It keeps the original stride of one frame for walking appearance and three for other recovered clips, with interpolated descriptors and full-rate keypoints. This inherited sampling policy uses task metadata. The new networks receive no task labels. The original height field is shared by all gates and conversions. For two people (29 clips), that field uses the archived mesh-height fallback. Thus the WHAM arm shares a scale input with GVHMR on those clips.

### External methods

* **WHAM** provides an independent global trajectory and skeleton estimate from keypoint sequences and image features, including contact-aware motion refinement. This tests whether the result transfers to a second world-motion estimator. [Shin et al., CVPR 2024](https://openaccess.thecvf.com/content/CVPR2024/papers/Shin_WHAM_Reconstructing_World-grounded_Humans_with_Accurate_3D_Motion_CVPR_2024_paper.pdf) and [official code](https://github.com/yohanshin/WHAM).
  * [world.py](world.py) uses the official ViT BEDLAM + 3DPW network, the first-frame HMR2.0a SMPL readout from the same image token, zero camera angular velocity and y-up global output. It uses the single-pass demo path without flipping or SMPLify. The shared front end replaces WHAM's own detection and cropping. The mean predicted shape determines the neutral SMPL rest joints. The first 22 joints have the shared anatomical hierarchy. The paper arm retains its own SMPL-X shape. The body comparison therefore includes the choice of body representation.
  * The primary WHAM comparison replaces both GVHMR and HTD-Refine. WHAM has its own trajectory refinement. The cleaner body comparisons use the same downstream SmoothNet or the same absence of added refinement on both bodies. A WHAM initialization of HTD-Refine was not evaluated.
* **SmoothNet** tests whether a learned temporal pose prior can replace the additional image-conditioned optimization. It has no access to the HTD targets. [Zeng et al., ECCV 2022](https://www.ecva.net/papers/eccv_2022/papers/136650615.pdf) and [official code and 3DPW/SPIN checkpoint](https://github.com/cure-lab/SmoothNet).
  * [simulate.py](simulate.py) applies the 32-frame model at stride one to the first two columns of each local rotation matrix, including the root, and the three mean-centered translation coordinates. Overlap predictions are averaged and the columns reorthogonalized. Applying the shared temporal network to metric root translation is an adaptation. Both bodies use the same implementation.
* **IMUSim** tests sensitivity to the simulation model and numerical differentiation. It evaluates continuous trajectories and ideal accelerometers and gyroscopes. [Young, Ling and Arvind, IPSN 2011](https://www.research.ed.ac.uk/en/publications/imusim-a-simulation-environment-for-inertial-sensing-algorithm-de/).
  * The [project's IMUSim adapter](../../../sensor_reconstruction/baselines/vsmp_imu/method_a/imusim_backend.py) uses the Python 3 build from [POSE2IMU](https://github.com/H-IAAC/POSE2IMU-Framework). It fits IMUSim's default position and quaternion splines to the filtered native motion, using the same gravity magnitude, 9.80665 m/s². Its spline smoothing is part of the simulator change. The original timestamps fit inside its valid bounds. The [WIMUSim arm](../01b_body/compare.py) uses the paper's original function, including its interpolation and differentiation.
  * Both arms use the same fourth-order zero-phase 6 Hz low-pass on translation and sign-continuous joint quaternions, 15 anatomical sites with identical local offsets and rotations, native paired sampling near 128 Hz, no additive noise and no fitted mount. Each arm drives its own stance detector. A simulator swap therefore measures the effect on the end-to-end output, including changes to the gate.
* **Internal controls** include the original per-sensor selector, GVHMR alone and a filter matching HTD-Refine's RMS joint jerk per clip. The latter uses information from HTD-Refine and tests a smoothing explanation. It is unsuitable as an independent deployment baseline. The historical CNN trained on this cohort's sensor data belongs to the separate 46-entry panel, outside the 48-entry comparison.

### Ablations

The 2 × 2 comparison holds GVHMR, WIMUSim and the nominal mounting fixed. A new nominal GVHMR + stance arm replaces the calibrated surrogate used in earlier experiments. Removing the complete stance branch also removes the only use of Lucas–Kanade in the final signal generation. It cannot isolate the choice of tracker from the physical correction. The additional controls address this distinction.

| Intervention | Mechanism tested |
|---|---|
| AllTracker versus Lucas–Kanade at 0.1–2 Hz | [AllTracker](https://alltracker.github.io/) estimates long-range motion. Both methods receive a shared passband. Its cached 10 Hz cropped tracks differ from the 30 Hz full-resolution LK tracks. Background motion removal still uses LK for both. This tests replacement of body-patch displacement under the available acquisition settings. |
| Lucas–Kanade at 0.1–2 versus 0.1–6 Hz | Contribution of the upper band with the same tracker and noise rule. |
| Disable noise attenuation | How much is gained by using between-camera scatter to reduce power from noisy displacement estimates? |
| Main view only versus all views without attenuation | Isolates additional views. A single camera has no estimate of between-view scatter. |
| Gravity only or translation only | Tests lean-induced gravity and the second derivative of displacement separately. The translation-only arm keeps static gravity for continuity. |
| Add general image-plane tracking | Tests broadening the correction to moving sites using the original follow-up's uniform correction and its stance overlay. |
| Speed, duration or height changed one at a time | Checks dependence on each fixed threshold. The continuous alternative changes several aspects jointly and is a separate design comparison. |

The [original gate](../12_followup/quiet.py) requires the lumbar site to be higher than 0.45 of body height above the lower foot, and both feet and lumbar to move below 0.05 m/s for 10 s. It uses 1 Hz smoothed positions and a 0.5 s taper. Inside this gate, tracked displacement and site height determine the tilt. The small-angle horizontal specific force is approximately D″ − gD/h. Where tracks are unsupported the body signal remains. The gyroscopes and limb signals are invariant under this correction. [stance.py](stance.py) verifies the reference acceleration array, orientation, angular velocity and gate support against the archived files. The [continuous variant](../12_followup/quiet_cont.py) tapers from 0.05 to 0.10 m/s, allows stretches from 2 s and adapts the lower frequency limit.

## Scoring

1. **Anchor.** Rebuild the original nine-method complete-case mask including the worn feature. All 71 pre-included keys are indexed by exact task, condition, feature, measure, side, axis, unit, sensor list, signal source and sway definition. Use the [original extraction](../12_followup/extract.py) in own-orientation mode for new arms. Never copy a missing output from the parent when a correction was applied.
2. **Matched analyses.** Add all methods in one experiment to that mask and retain only the common finite clip–key observations *before* taking participant medians. This prevents two methods from using different clips for the same person's estimate. Pairwise sensitivity adds one method at a time to the anchor. This may change the reference, number of people per key or entries. An available observation is not automatically included in the paired analysis. Results conditional on successful extraction can overstate real-world performance.
3. **Features.** Use [clinical.run](../11_evaluation/clinical.py). Compute Spearman ρ with tied ranks and absolute-agreement single-measure ICC(A,1) across people, requiring at least ten people and defined statistics for each key. Average keys equally within entry, then entries equally. The six entries outside the paper inclusion list stay unavailable. Secondary estimates give each of the five tasks 20% weight. For the Clinical Frailty Scale (CFS), report the mean absolute gap between virtual–CFS and worn–CFS correlations across entries. A smaller gap means closer reproduction of the association.
4. **Waveforms.** [The original waveform scorer](../03b_uncertainty/test.py) uses the same fixed recording lag for every arm. Retain the paper's matched sites, longest valid paired interval of at least 2.5 seconds and common finite scores. Use second-order zero-phase Butterworth bands 0.1–1, 1–3, 3–6 and 0.1–6 Hz. The cross-half score r is the normalized three-axis inner product after fitting a proper rotation on the opposite half. The RMS ratio is virtual divided by worn, ideally 1. Report RMSE in m/s² or rad/s and fixed-axis scores as well. Take the median over clips and sites per participant, task and region, then average tasks within participant and people equally. Trunk includes lumbar, sternum and forehead. The [frozen lag](../../lib/sync.py) and cross-half rotations use worn data for evaluation. These are alignment-assisted scores.
5. **Uncertainty.** Resample people, preserving all repeated measurements and each feature's missingness. Use the original 2,000 joint draws for features (seed 94), 5,000 for paired waveform changes (seed 5), and percentile 95% intervals. Incomplete feature draws are excluded from that summary. Intervals require more than 95% usable draws. For the two principal outcomes use the same 2,000 participant draws for both endpoints. Compute the maximum absolute centered deviation divided by the contrast-specific bootstrap SD within each draw. Multiply the 95th percentile of these maxima by each SD to obtain approximate simultaneous half-widths, separately across ten replacement and six ablation contrasts. Individual feature, task and mechanism results are descriptive. No new fall prediction, clinical equivalence or external validation is claimed.

The task-specific waveform intervals were added as a descriptive analysis after inspecting the ablation estimates. They resample the participants who have a score for that task, using the same 5,000 paired draws per comparison. They do not change the analysis families. The point estimates of changes and interactions are calculated before rounding the individual method scores.

### Reading the data files

The three folders under `tables/` separate the original results (`anchor`), replacement comparisons (`external`) and component changes (`ablation`). Only aggregate statistics are exported.

| Files | Meaning |
|---|---|
| `principal.csv` | Planned outcomes, reference and alternative values, paired change, simultaneous limits, usable draws and critical value |
| `groups.csv`, `tasks.csv`, `entries.csv` | Group, task and individual feature estimates with pointwise intervals. Only the key-level bias has a single physical unit. The mixed-unit mean bias retained from the original file has no physical interpretation. |
| `entries_keys.csv`, `entries_missing_keys.csv` | Results by original feature definition and the planned keys that did not qualify. Blank p and strong fields are unused fields from the original scorer. |
| `feature_contrasts.csv`, `entry_contrasts.csv` | First method minus second method. The interaction row is the increase from stance correction with HTD-Refine minus the increase without it. |
| `availability.csv`, `pairwise_support.csv` | Worn measurements, finite virtual observations, those retained from the paper under each method and the common intersection. Pairwise support adds a single method to the paper intersection. |
| `support_summary.csv` | Three reference estimates for the replacement experiment. The original data, those same data restricted to keys estimable in the joint comparison, and finally those keys on jointly available clips. This separates changes in feature definitions from changes in the sample. |
| `waves.csv`, `waves_task.csv`, `waveform_coverage.csv` | Signal estimates and available windows. A window count here includes each band, so four rows can come from a single clip and site. The paper's archived waveform panel contains some earlier methods with different feature coverage. |
| `wave_contrasts.csv`, `trunk_task_contrasts.csv` | Paired waveform r changes by region and by trunk/head task. Slow, mid, high and full denote 0.1–1, 1–3, 3–6 and 0.1–6 Hz. |
| `activation.csv`, `frailty.csv` | Counts of clips with nonzero gate weight, fraction of weighted samples, fraction of lumbar samples changed, and a separate analysis of CFS correlations. Gate data cover stance-enabled models only. The ablation file also includes the jerk control used in the replacement study. |

The method identifiers are defined in [study.py](study.py). `gv`, `htdref`, `gv_q` and `htd_quiet_dn` form the factorial design from neither component to both. `gs_q` changes the refiner, `hi_q` changes the simulator, `wham_q` replaces the upstream pair with WHAM, `ws_q` adds SmoothNet to WHAM and `wsi_q` also changes the simulator. `rout` denotes the earlier per-sensor selector. `matched_q` denotes the jerk control with stance correction. The [figure labels](render.py) map the other ablation identifiers to their settings.

## Verification

* The two simulators used identical anatomical mount offsets and rotations at all 15 sites. Analytical checks at rest and during 0.4 rad/s rigid rotation had maximum errors below 0.0012 m/s² in acceleration and 0.00041 rad/s in angular velocity across the two implementations. The WIMUSim adapter reported an Euler-angle singularity in the rotation check. The simulated sensor vectors satisfied the analytical test.
* WHAM and all five signal alternatives reproduced cached outputs for one native standing clip and one recovered walking clip to numerical tolerance. Two interruptions of the simulation queue were handled by resuming from completed files. Every generated body and signal folder was checked against the same 969 clip identifiers. Missing extracted features were retained as missing.
* A second pass through scoring produced byte-identical copies of the 48 aggregate CSVs. The support breakdown and the walking foot amplitude comparison are descriptive diagnostics added after inspecting coverage. Neither changes the planned masks or the principal analysis.

## Reproduction in the study environment

From the repository root, the following command uses the lab's two GPUs for the missing visual features, the CPU for the recurrent network and the simulators, and the original Python environments for scoring.

```bash
bash Claude_try/new_pipline/13_comparisons/run.sh all
```

The phases `prepare`, `predict`, `extract`, `score`, `test` and `figures` can also be run separately in that order. The final phase needs the aggregate tables, NumPy, pandas, Matplotlib, the paper layout module and Times New Roman regular and bold. The first phase verifies pinned public repositories and checkpoint digests in [prepare.sh](prepare.sh). The existing licensed SMPL file, original recordings, study environments, follow-up predictions and participant data remain local. Use the original [runbook](../RUNBOOK.md) and [follow-up](../12_followup/README.md) for their provenance.

Checkpoints, per-clip outputs and logs are confined to the ignored `private/` folder. Successful files are reused when resuming an interrupted run with identical settings. For changed inputs or implementation, use a fresh private run folder. Keep prior results separate. [checks.py](checks.py) tests sensor geometry, static gravity, constant angular velocity, centripetal acceleration, data coverage, reported contrasts and invariant channels. The publication tables are under [tables](tables/) and the figures under [comparisons](../figures/revised/comparisons/). No participant records are needed for replotting.

The run used two NVIDIA TITAN RTX GPUs for the FP32 image encoder. WHAM, SmoothNet, both simulators, the clinical extractor and the resampling ran on CPU. The [execution record](tables/provenance.json) gives model revisions, environment versions and checksums. The [asset script](prepare.sh) pins the WHAM and SmoothNet code, model weights and WHAM regressors. The neutral SMPL file requires local access.

To regenerate the PNGs from the archive alone, run `python 13_comparisons/render.py` at its root with the plotting dependencies listed above. The archive includes the layout and label modules needed by this command. The full study repository and original authorized data are required for model inference and scoring. In that repository, `python package.py` from this directory assembles the reviewed text, results and PNGs using Python-Markdown and Beautiful Soup. Reread the narrative against the numerical results after any reanalysis before packaging.
