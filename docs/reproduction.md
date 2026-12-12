# Reproducing the analysis

The paper and appendix use the manuscript revision `f1daed1dd7201672c0caa09a0008fa9f6a6b2006`. Experiment code was collected from `fall_project` at revision `adf936e0986099ccbf3c27e8a155edd3559c5ce2`, including local research scripts referenced by the analysis. The [figure gallery](../results/README.md) contains the exact exported PDFs.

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
| `VIRTUAL_IMU_STUDY_STORE` | Study storage with `outputs/main_clock_checked_20261027/`, `outputs/pilot_clock_checked_20261027/`, `outputs/main_20261027/`, `outputs/step3_coverage_20261124/`, recorder clock maps, checkpoints and baseline waveform outputs under `outputs/routes_20261110/`. |
| `VIRTUAL_IMU_DATA_ROOT` | Authorized root for the synchronized recordings, poses and wearable measurements. |
| `VIRTUAL_IMU_PAPER_OUTPUT` | Expanded AllTracker study directory with `recovery/`, `tracking/`, `work/`, `clip_features.csv.gz`, `routes.csv.gz` and the exported virtual IMUs. For a reconstruction run, point this to a writable working copy. |
| `VIRTUAL_IMU_TRACKING_CACHE` | Tracker working directory with `results/manifest.csv`, background tracks and the cached tracker and camera geometry results. |
| `VIRTUAL_IMU_FUSION_CACHE` | Reconstruction experiment caches. Existing caches use folder names such as `stage2`, `stage7` and `stage11`. The AllTracker comparison uses `stage11/four_sized_sensor_alltracker/`. |
| `VIRTUAL_IMU_FUSION_ARCHIVE` | Archive containing the original standing, torso tracking and camera coverage artifacts. |
| `VIRTUAL_IMU_BASELINE_ARCHIVE` | Archive with the original baseline analysis tables and evaluation folds. |
| `VIRTUAL_IMU_REPORT_RESULTS` | Study summary output, including `fig3_feature_coverage.csv`. Use the existing study summary for analysis or a separate working directory to regenerate it. |
| `VIRTUAL_IMU_FALL_LABELS` | Restricted CSV with `subject` and `prior_year_falls` columns. A count of two or more defines recurrent falls. |
| `VIRTUAL_IMU_FIGURE_OUTPUT` | Writable folder for figures and analysis tables. Defaults to `work/figures/`. |

Keep generated participant-level files in the configured work location. Use the frozen input versions matching the comparison you are reproducing.

## Regenerate the paper plots from saved inputs

| Result | Script and inputs |
| --- | --- |
| Method overview | `figures/prepare_method_overview_components.py build`, then `figures/prepare_method_overview_components.py draw` and `figures/draw_method_overview.py`. This drawing workflow uses the saved mesh, routing inputs and waveform components. The exact manuscript composite is supplied in the figure gallery. |
| Body-model ICC and change with routing | `figures/icc_agreement.py`, then `figures/plot_icc_agreement.py`. Reads the expanded study clip features and checks them against saved feature coverage. |
| Body-model Pearson correlation and change with routing | `figures/correlation_metrics.py`, then `figures/plot_pearson_agreement.py`. Uses the same paired study features. |
| Signal RMSE by mobility task | `figures/evaluate_signal_reconstruction.py draw --tracker=alltracker --tracks=… --tables=…`. Reads the saved AllTracker signal tables. Use `build` with the same options to reconstruct those tables from the study and comparison artifacts. |
| Recurrent falls by task | `figures/evaluate_signal_reconstruction.py falls --tracker=alltracker --tracks=…`. Reads the cached AllTracker features and prior-year fall labels. It reuses the sway panel results if the preceding `draw` command has produced them. |
| Router choices by task and movement | `figures/plot_tracker_route_choices.py`. Reads the saved AllTracker and Lucas–Kanade router comparisons. |

For example, use the following commands with `alltracker_signal_tables` set to the directory containing `rmse_units.csv.gz`, `activity_clips.csv` and `distributions.npz`.

```bash
python "$code/figures/icc_agreement.py"
python "$code/figures/plot_icc_agreement.py"
python "$code/figures/correlation_metrics.py"
python "$code/figures/plot_pearson_agreement.py"

python "$code/figures/evaluate_signal_reconstruction.py" draw \
  --tracker=alltracker --tracks="$VIRTUAL_IMU_PAPER_OUTPUT/tracking" \
  --tables="$alltracker_signal_tables"
python "$code/figures/evaluate_signal_reconstruction.py" falls \
  --tracker=alltracker --tracks="$VIRTUAL_IMU_PAPER_OUTPUT/tracking"
python "$code/figures/plot_tracker_route_choices.py"
```

The feature-agreement figures use the expanded run, where 35 evaluation participants are held out one at a time and the router chooses acceleration and angular velocity separately. The saved RMSE, recurrent-fall and appendix router-choice figures use the separately run AllTracker comparison. Its waveform-and-size router is configured at sensor level. The code retains that run's inputs and evaluation settings.

## Rebuild the expanded study

1. Use [preprocessing](../preprocessing/) and the [GVHMR + WIMUSim baseline](../sensor_reconstruction/baselines/gvhmr_wimusim/pipeline/) to prepare the synchronized inputs, paired clip catalogue and body-only simulations. Use `tracking/shared/inputs.py` under [track fusion](../sensor_reconstruction/track_fusion/) to build the five-camera inventory.
2. Run `study/recover_recordings.py` and `study/recover_recordings.py long_chair` in the GVHMR environment. Run `study/recover_motion_bouts.py choose` and `study/extend_motion_windows.py` to select additional windows. Generate their motion and background tracks with the `build` and `prepare` commands in `recover_motion_bouts.py`.
3. Run `study/track_recordings.py` in the tracker environment for the original views, then for recovered views using `--extra`, `--long-chair` and `--bouts`. Use `--selection extended.csv` for the extended bouts. Use the same selection for motion and background preparation.
4. Run `study/reconstruct_virtual_imus.py calibrate` and `study/extract_worn_imu_features.py` in the analysis environment. Then run `study/run_study_pipeline.py --workers 8` to form candidates, route held-out participants, extract matched features, and write and verify the agreement tables. For an existing feature export, run `study/summarize_feature_agreement.py` directly.

The [baseline directories](../sensor_reconstruction/baselines/) implement the original GVHMR + WIMUSim, POSE2IMU and VSMP-IMU routes. Shared reference, seed and fold logic lives under [baseline evaluation](../sensor_reconstruction/evaluation/route_comparison/).
