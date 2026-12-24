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
