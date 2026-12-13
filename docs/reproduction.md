# Reproducing the analysis

The [figure gallery](../results/README.md) contains the exact figure files used in the [manuscript revision](https://github.com/zahra1379kavian/DL_project_report/tree/78cb73e0bc28e76eb237fb2f48783537bc3e733d). The appendix code comes from `extension_corrected/method1_fixed` in `fall_project` through revision `2f450aac5292ec5e2237e640ac06d154b1e6eca2`.

## Environment

Run from the root of this repository.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export MPLBACKEND=Agg
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

code=sensor_reconstruction/track_fusion/experiments/reconstruction
```

The requirements file covers CPU analysis. The GPU workflows also use the checkpoint-specific environments for GVHMR and SMPL-X, RTMW-L, AllTracker and CoTracker3, WIMUSim, and the generative baselines. Set `VIRTUAL_IMU_VENDOR` to the directory containing the GVHMR and WIMUSim checkouts. Use the relevant environment's Python for motion recovery and dense tracking. The figures use Times New Roman. The overview scripts also use `rsvg-convert` and require the four Times font files expected by `VIRTUAL_IMU_FONT_DIR`.

## Study inputs

Path settings are defined in [study_paths.py](../study_paths.py). Existing catalogues carry absolute recording and signal paths. Mount the authorized inputs at the paths in those catalogues or prepare catalogues against your local mounts.

| Environment variable | Contents |
| --- | --- |
| `VIRTUAL_IMU_WORK` | Writable analysis directory. Defaults to `work/` in this repository. |
| `VIRTUAL_IMU_STUDY_STORE` | Study storage with `outputs/main_clock_checked_20261027/`, `outputs/pilot_clock_checked_20261027/`, `outputs/main_20261027/`, `outputs/step3_coverage_20261124/`, recorder clock maps, checkpoints and baseline waveform outputs under `outputs/routes_20261110/`. |
| `VIRTUAL_IMU_DATA_ROOT` | Authorized root for the synchronized recordings, poses and wearable measurements. |
| `VIRTUAL_IMU_PAPER_OUTPUT` | Expanded AllTracker study directory with `recovery/`, `tracking/`, `work/`, `clip_features.csv.gz`, `routes.csv.gz` and the exported virtual IMUs. For a reconstruction run, point this to a writable working copy. |
| `VIRTUAL_IMU_TRACKING_CACHE` | Tracker working directory with `results/manifest.csv`, background tracks and the cached tracker and camera geometry results. |
| `VIRTUAL_IMU_FUSION_CACHE` | Reconstruction experiment caches. Existing caches use folder names such as `stage2`, `stage7` and `stage11`. The AllTracker comparison uses `stage11/four_sized_sensor_alltracker/`. |
| `VIRTUAL_IMU_FUSION_ARCHIVE` | Archive containing the original standing, torso tracking and camera coverage artifacts. |
| `VIRTUAL_IMU_BASELINE_ARCHIVE` | Archive with the original baseline analysis tables and evaluation folds. |
| `VIRTUAL_IMU_REPORT_RESULTS` | Study summary output, including `fig3_feature_coverage.csv`. Use the existing study summary for analysis or a separate working directory to regenerate it. |
| `VIRTUAL_IMU_FALL_LABELS` | Restricted CSV with `subject` and either `prior_year_falls` or the original `previous_count` column. A count of two or more defines recurrent falls. |
| `VIRTUAL_IMU_FIGURE_OUTPUT` | Writable folder for figures and analysis tables. Defaults to `work/figures/`. |

Keep generated participant-level files in the configured work location. Use the frozen input versions matching the comparison you are reproducing.

## Regenerate figures from saved inputs

| Result | Script and inputs |
| --- | --- |
| Method overview | `figures/prepare_method_overview_components.py build`, then `figures/prepare_method_overview_components.py draw` and `figures/draw_method_overview.py`. Uses the saved mesh, routing inputs and waveform components. The final manuscript composite is in the gallery. |
| Body-model ICC and change with routing | `figures/icc_agreement.py`, then `figures/plot_icc_agreement.py`. Uses expanded study clip features and saved feature coverage. |
| Body-model Pearson correlation and change with routing | `figures/correlation_metrics.py`, then `figures/plot_pearson_agreement.py`. Uses the same paired study features. |
| Router choices by task and movement | `figures/plot_waveform_router_choices.py`. Uses the per-signal routes and saved candidate losses from the expanded AllTracker study. |
| Lumbar spectra, controlled sway and sway direction | `sway_analysis/figures.py`. Uses `standing/spectra.pkl`, `controlled.json` and the cached 20 mm, 0.5 Hz reconstruction under `SWAY_WORK`. It writes the PNG plots used for the manuscript PDFs. |
| Bland–Altman plots and individual lumbar agreement | `sway_analysis/bland_altman.py`. Uses matched sway features and also writes `lumbar_sway_agreement.csv` with the ICC and participant count for each measure and condition. |
| Waveform RMSE | `study/followup.py draw --work /path/to/paper_followup_20261211`. Reads the cached follow-up summary tables and exports `waveform_benchmark.pdf` and PNG previews. |

```bash
python "$code/figures/icc_agreement.py"
python "$code/figures/plot_icc_agreement.py"
python "$code/figures/correlation_metrics.py"
python "$code/figures/plot_pearson_agreement.py"
python "$code/figures/plot_waveform_router_choices.py"
python "$code/sway_analysis/figures.py"
python "$code/sway_analysis/bland_altman.py"
```

Set `SWAY_WORK` to the saved sway run or an empty work directory for a new run. It defaults to `sway_control/` under `VIRTUAL_IMU_WORK`. `SWAY_FIGURES` overrides the figure output directory for the sway plots. The gallery contains the final manuscript exports, including the composed or resized versions of the generated plots.

## Reproduce the appendix analyses

With the expanded AllTracker run and the generator outputs in place, run the follow-up analyses in this order.

```bash
python "$code/study/followup.py" benchmark --workers 12
python "$code/study/followup.py" ablation --workers 6
python "$code/study/followup.py" falls --workers 3
python "$code/study/followup.py" draw
python "$code/study/selection_ablation.py" --workers 10
python "$code/study/standing_calibration.py"
python "$code/sway_analysis/standing_rerun.py"
```

- `benchmark` scores waveform RMSE on the 999 usable expanded clips and the 220 windows matched to POSE2IMU. It extracts features from the camera-only generators and writes clip features plus the summary tables. The manuscript's generator table uses `named_metrics` on `generator_clip_features.csv` with `body`, `routed`, `vsmp` and `pose2imu` in panel A and `body`, `routed` and `vsmp` in panel B. Use the common scope for each panel so all methods in that panel use the same clips.
- `ablation` builds the routing design and the body-derived tilt calibration used by the selection and standing scripts. `selection_ablation.py` scores the fixed candidates and selection rules. `standing_calibration.py` computes the reference standing comparison. `standing_rerun.py` adds fixed-pose tracks and produces the spectra and calibration results.
- `falls` evaluates the five-feature lumbar sway panel, refitting the router inside each held-out fold. `fall_history.csv` contains the aggregate AUCs and `fall_folds.csv` and `fall_routes.csv` contain restricted fold membership and routing details.

To rebuild the controlled sway experiment, use the GVHMR environment with PyAV, SMPL-X and PyTorch3D for rendering, the RTMW-L environment for landmarks, and the AllTracker environment for dense point tracks. Set `gv`, `pose` and `tracker` to the respective Python executables. The neutral SMPL-X asset is read from `GVHMR/inputs/checkpoints/body_models/smplx/SMPLX_NEUTRAL.npz` under `VIRTUAL_IMU_VENDOR`.

```bash
"$gv" "$code/sway_analysis/render_sway.py"
"$pose" "$code/sway_analysis/landmarks.py"
"$tracker" "$code/sway_analysis/track_sway.py"
"$gv" "$code/sway_analysis/reconstruct.py"
python "$code/sway_analysis/controlled.py"
python "$code/sway_analysis/checks.py"
python "$code/sway_analysis/figures.py"
```

The controlled analysis reads the standing calibration gains. It compares the decoded motion and reconstructed signals with the analytic ankle-pivot reference, including the diagnostic with reversed tilt. Use a fresh `SWAY_WORK` if repeating inference with different model settings. These workflows keep videos, participant-level inputs and intermediate files in the configured local work directories.

## Rebuild the expanded study

1. Use [preprocessing](../preprocessing/) and the [GVHMR + WIMUSim baseline](../sensor_reconstruction/baselines/gvhmr_wimusim/pipeline/) to prepare the synchronized inputs, paired clip catalogue and body-only simulations. Use `tracking/shared/inputs.py` under [track fusion](../sensor_reconstruction/track_fusion/) to build the five-camera inventory.
2. Run `study/recover_recordings.py` and `study/recover_recordings.py long_chair` in the GVHMR environment. Run `study/recover_motion_bouts.py choose` and `study/extend_motion_windows.py` to select additional windows. Generate their motion and background tracks with the `build` and `prepare` commands in `recover_motion_bouts.py`.
3. Run `study/track_recordings.py` in the tracker environment for the original views, then for recovered views using `--extra`, `--long-chair` and `--bouts`. Use `--selection extended.csv` for the extended bouts. Use the same selection for motion and background preparation.
4. Run `study/reconstruct_virtual_imus.py calibrate` and `study/extract_worn_imu_features.py` in the analysis environment. Then run `study/run_study_pipeline.py --workers 8` to form candidates, route held-out participants, extract matched features, and write and verify the agreement tables. For an existing feature export, run `study/summarize_feature_agreement.py` directly.

The [baseline directories](../sensor_reconstruction/baselines/) implement the original GVHMR + WIMUSim, POSE2IMU and VSMP-IMU routes. Shared reference, seed and fold logic lives under [baseline evaluation](../sensor_reconstruction/evaluation/route_comparison/).
