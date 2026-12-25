# Experiments, in the order they were run

Every script reads the local cache built by `lib/build_cache.py` and writes aggregate tables to `tables/`.
Participant-level signals, predictions and logs stay in `private/` (not tracked). Run from the repository root:

```bash
source Claude_try/env.sh
$py Claude_try/lib/build_cache.py --workers 16        # once: 1,040 paired clips
$py Claude_try/lib/dataset.py                          # once: model-ready arrays
```

| Folder | Question | Script | Tables | Outcome |
|---|---|---|---|---|
| `00_protocol` | Who is used for what? | `lib/splits.py` | — | 5 development, 23 explore, 12 confirmation people; fixed before any fit |
| `01_root_cause` | Where does the body-model signal fail? | `a_baseline.py` | `01_root_cause/a_*` | Reproduces the report; agreement confined to below 3 Hz |
| | Clock offset? | `b_lag.py` | `b_*` | Median 16–31 ms; worth 0.02–0.05 in r |
| | Gravity or translation? | `c_gravity_translation.py` | `c_*` | Translation in moving tasks; orientation in slow sway |
| | Do raw keypoints hold more? | `d_keypoints_2d.py` | `d_*` | Yes at head and sternum, vertical, step band |
| | Stance-leg kinematics? | `e_stance_leg.py` | `e_*` | No |
| | Ceiling of a gait-phase template | `f_phase_template.py` | `f_*` | r 0.47 at the trunk with error-free phase |
| `02_mount` | Is the axis mismatch a fixed mount? | `mount.py` | `02_mount/*` | One rotation per site and task; 20–52° from nominal at limbs |
| `03_translator` | Learned kinematics-to-IMU network | `run.py` (+ `lib/translator.py`) | `03_translator/*` | `pilot_v1` overfits; `tr_v2` matches linear filters with less shrinkage |
| `04_controls` | Smoothing, gain, linear filters | `linear.py` | `04_controls/*` | Smoothing lowers error and correlation together |
| `05_keypoints` | Keypoint-anchored translation | `kat_axes.py`, `build_kat.py` (+ `lib/keypoints.py`) | `05_keypoints/*` | Gain at 1–3 Hz only; no gain as a network input |
| `06_features` | Agreement of descriptors and clinical features | `lib/features.py`, `lib/site_features.py` | `06_features/*`, `08_final/*` | Calibration raises ICC; no method raises ranking across people |
| `07_classification` | Transfer between worn and virtual | `lib/classify.py` | `07_classification/*`, `08_final/*` | Frame and spectrum calibration carry most of the gain |
| `08_confirm` | Frozen recipe on untouched people | `run_confirm.sh`, `evaluate.py` | `08_final/confirm/*` | See `README.md` at the top of `Claude_try` |
| `09_report` | Figures and README tables | `fig_*.py`, `make_tables.py` | `figures/`, `08_final/summary_*.md` | — |
| `10_export` | Virtual IMU files in the study's layout | `export_h5.py` | `private/export/<method>/` | 1,000 files, 35 people, readable by `load_paired_clip` |
| `11_fall_classification` | Does the fall-classification figure change with the new signals? | `PLAN.md`, `run_all.sh` (`make_signals.py`, `build_inputs.py`, `run_fall.py`, `compare.py`, `agreement.py`) | `11_fall/*`, `private/fall/<set>/` | No improvement shown: mean AUC 0.72 → 0.74, +0.02 [−0.02, 0.06] |

Translator runs (`03_translator/run.py --name <name> --config '<json>'`), all with 5 participant-held-out folds on the
explore people unless stated:

| Name | Change from `tr_v2` | Result |
|---|---|---|
| `pilot_v1` | width 192, 10 blocks, 3,000 steps, no augmentation (fold 0 only) | Overfits; worse than its input for the gyroscope |
| `pilot_A`, `pilot_B`, `pilot_C` | width 96 / 48 / 96 + hidden input sites, 1,500 steps (fold 0 only) | Held-out curve flat after 250 steps; `C` best |
| `tr_v2` | reference: width 96, 6 dilated blocks, dropout 0.3, mirroring, 15% hidden input channels, 800 steps | Walking accelerometer r 0.50 (body 0.34) |
| `tr_kat` | + keypoint-anchored translation channels | Within ±0.02 of `tr_v2` |
| `tr_norout` | without the routed (point-track) signals | Same in moving tasks; sway accelerometer 0.28 → 0.13 |
| `tr_notask` | without the task label | Same as `tr_v2` |
| `tr_stft` | + magnitude-spectrogram loss (weight 0.5) | Same r; amplitude ratio 0.58–0.89, still shrunk |

Post-processing stages (`lib/stages.py`), each fitted on training people only:

| Action | What it does |
|---|---|
| `mount` | Rotates each virtual sensor into the worn frame with one rotation per site and task |
| `equalise` | Reshapes each site's spectrum so that average power per band (0.1–6 Hz, six bands) equals the worn average; gains capped at 3; nothing above 6 Hz |
| `transplant` | Keeps one signal's waveform and takes the amount of motion per band (or in total) from another, clip by clip |
| `combine` | Accelerometer from one method, gyroscope from another |
| `assemble` | Adds the slow part (below 0.1 Hz) and the orientation so the study's feature extractor can read the result |

Fall-classification signal sets (`11_fall_classification`, all 40 people; results in `private/fall/<set>/results/`):

| Set | Signals | Mean AUC, previous-year outcome |
|---|---|---:|
| `rout_check` | The routed export through the wrapper | 0.723, identical to the existing result files |
| `a40_hyb5` | Recommended recipe, refitted in 8 participant folds (35 people fit, 5 predicted) | 0.743 |
| `delivered_hyb5` | 35 evaluation people as exported, 5 development people from a fit on those 35 | 0.739 |
| `a40_r_mount_eq2` | Frame and spectrum calibration only | 0.725 |
| `a40_tr_v2` | Translator alone | 0.751 |

# Second round (24 Dec 2026)

Settings: `source Claude_try/env.sh; source Claude_try/experiments/18_recipe_v2/env_v2.sh` selects the synchronised
dataset (`dataset_v4`), offset-corrected scoring (`CLAUDE_TRY_SYNC=1`) and the second-round stages
(`CLAUDE_TRY_STAGES=v4`). Without the second line every first-round script behaves as before.

| Folder | Question | Scripts | Tables | Outcome |
|---|---|---|---|---|
| `12_frequency` | Why is there no agreement above 3 Hz? | `a_resim_check.py` (re-simulator reproduces the study's signals), `b_filter_differentiation.py`, `c_noise_budget.py`, `d_lag_highfreq.py`, `e_sync_table.py`, `f_build_synced_dataset.py`, `g_sampling_noise_lag.py` | `12_frequency/*` | Not frame rate, filter or differentiation. Body-model noise above the motion, and a clock offset per recording that hides the agreement the tracks do have |
| `13_translation` | Where is fast translation measurable in the video? | `a_image_vertical.py`, `b_tat_axes.py`, `c_build_tat.py`, `d_linear_probe.py` (+ `lib/tracks.py`, `lib/tat.py`) | `13_translation/*` | 30 Hz full-resolution tracks hold 1–6 Hz image-plane motion at trunk and arms; the report's 10 Hz tracks do not above 4.5 Hz |
| `14_ceiling` | Which axis holds the error; what could one camera reach? | `a_axis_oracle.py`, `b_tracking_limit.py` | `14_ceiling/*` | Depth axis 4–6 times too large; perfect image plane would give 0.85 at the trunk, 0.6–0.7 at legs and feet |
| `15_sway` | Why is standing weak, and what helps? | `a_sources.py`, `b_build_rout2.py`, `c_magnitude_ranking.py`, `d_slow_part.py` (+ `lib/sway.py`) | `15_sway/*` | Sub-millimetre signal; 30 Hz pendulum recovers 0.5–3 Hz; round one added body-model drift; the report's signal still ranks sway magnitude best |
| `16_icc_pearson` | ICC up, Pearson down: error or meaning? | `a_decompose.py` | `16_icc_pearson/*` | Both correct; ICC = Pearson × C_b; the body model's 0.82 is one person |
| `17_task_atlas` | Which task, site and signal fails, and by which mechanism? | `a_atlas.py`, `b_edge_artefact.py`, `c_edge_profile.py` | `17_task_atlas/*` | 29 of 150 cells below 0.4: all of standing, feet in sit-to-stand; clip ends carry twice the error for one second |
| `18_recipe_v2` | Second-round recipe | `env_v2.sh`, `stages_explore.sh`, `stages_standing.sh`, `FROZEN_V2.md`, `run_confirm_v2.sh` | `18_recipe_v2/*`, `summary_confirm.md`, `summary_explore.md` | See `ROUND2.md` |
| `19_fall_v2` | Why the fall-classification gap, and does round two close it? | `a_attenuation.py`, `PLAN.md`, `make_signals_v2.py`, `run_all_v2.sh`, `combined_tests.py` (one model from all six tests; extra row in the AUC figure) | `19_fall_v2/*` | Gap equals what rank agreement predicts; see `ROUND2.md` |
| `20_report_v2` | Figures 11–17, summary tables | `fig_causes.py`, `fig_results.py`, `make_tables_v2.py` | `figures/` | — |
| `22_clinical_information` | Do the round-two signals carry more clinical information than the body-model baseline (the two sets behind `figures/fall_combined/*/prior2_auc_by_test.png`)? | `PLAN.md`, `a_trace_signals.py`, `b_clinical.py`, `c_descriptors.py`, `d_concordance.py` (the fall figure's leave-pair-out procedure with each of 43 clinical variables as the outcome; 2,000 shuffles), `e_statistics.py`, `f_features.py`, `g_figures.py`, `run_all.sh`; clean PYTHONPATH | `22_clinical_information/*`, figures in `figures/22_clinical_information/` | No: mean concordance over 35 clinical variables 0.706 against 0.686, +0.020 [−0.006, +0.048]; no variable differs after correction. See `22_clinical_information/RESULTS.md` |

Translator runs of this round (all `03_translator/run.py`, same architecture and settings as `tr_v2`):

| Name | Inputs and pairs | Result (explore, offset-corrected scoring) |
|---|---|---|
| `tr_v2` | first round | walking accelerometer 0.54; 3–6 Hz 0.37 |
| `tr_tat` | + track-anchored translation channel | 0.57; 0.39 |
| `tr_v3a` | + standing clips rebuilt from 30 Hz tracks (`dataset_v3`) | 0.57; 0.39 |
| `tr_v3b` | + image-only track channel | as `tr_v3a` |
| `tr_v4a` | as `tr_v3a`, **synchronised pairs** (`dataset_v4`) | **0.63; 0.53** (frozen) |
| `tr_v4b` | as `tr_v3b`, synchronised pairs | 0.62; 0.53 |

New stage actions in `lib/stages.py`: `wiener` (least-squares band gains: turns down bands a signal follows poorly),
`crossover` (two sources joined at a frequency), `route` (one source for moving tasks, another for standing).
New libraries: `resim.py`, `tracks.py`, `tat.py`, `sway.py`, `sync.py`.
