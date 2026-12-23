# Corrected sway reconstruction

The [before-and-after figure](figures/sway_before_after.png) compares five lumbar measures with the [original results](../tables/lumbar_sway_agreement.csv). The other 11 [figures](figures/) are the ones included in the revised report. The [17 aggregate tables](tables/) contain the underlying estimates.

Method 4 uses the anatomical sign for lean and includes the acceleration of the rotating sensor in its specific force. Four [frequency-dependent gains per site](tables/site_gains.csv) were fit on the five development participants. The rerun used the existing body estimates and tracks, the same 35 evaluation participants and 69 sway clips from 34 of them.

| Method 4 outcome | Original | Corrected |
| --- | ---: | ---: |
| Median lateral force correlation in 12 moving simulations | −0.91 | +0.95 |
| Median dynamic force RMSE in those simulations (m/s²) | 0.094 | 0.036 |
| Lumbar mean-frequency ICC, eyes open (34 people) | 0.088 | 0.364 |
| Lumbar mean-frequency ICC, eyes closed (33 people) | 0.103 | 0.412 |
| Median sway magnitude ICC, eyes open | 0.49 | 0.38 |
| Median sway magnitude ICC, eyes closed | 0.65 | 0.55 |

The [controlled trials](tables/controlled_sway.csv) and [standing comparison](tables/standing_calibration.csv) also show the corrected model with all gains set to one. It had lower dynamic force RMSE (0.024 m/s²) and higher magnitude ICCs (0.57 and 0.60) than calibrated method 4. The primary analysis retains the development calibration. The [router](tables/reconstruction_selection.csv) is a separate result.

## Reproduction

Run from the repository root with the study environment and authorized inputs configured in [study_paths.py](../../study_paths.py). Use fresh work, paper, figure and sway directories to prevent reuse of intermediate estimates. In the paper directory, reuse only the archived `recovery/`, `tracking/` and `full_recording_worn_features.csv.gz`. In the sway directory, reuse the rendered `a*_f*` cases, `alltracker/` and `tracks/`. Keep participant files in restricted storage.

```bash
set -e
code=sensor_reconstruction/track_fusion/experiments/reconstruction
export PYTHONPATH="$PWD:$PWD/$code/study" MPLBACKEND=Agg
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$VIRTUAL_IMU_FIGURE_OUTPUT"
python -m unittest discover -s sensor_reconstruction/track_fusion/tracking -p test_sway_motion.py
for step in calibrate paths route extract; do
    python "$code/study/reconstruct_virtual_imus.py" "$step" --workers 14
done
python "$code/study/summarize_feature_agreement.py"
python "$code/study/verify_study_outputs.py"
python "$code/study/followup.py" benchmark --workers 10
python "$code/study/followup.py" ablation --workers 5
python "$code/study/followup.py" falls --workers 3
python "$code/study/followup.py" draw
python "$code/study/selection_ablation.py" --workers 14
python "$code/study/standing_calibration.py"
for step in standing_rerun controlled checks figures bland_altman tracker_comparison; do
    python "$code/sway_analysis/$step.py"
done
(
    cd "$code/figures"
    python prepare_method_overview_components.py build
    python prepare_method_overview_components.py draw
    python plot_study_overview.py
    python plot_waveform_router_choices.py
    python -c 'import icc_agreement; icc_agreement.build()'
    python plot_icc_agreement.py
    python -c 'import correlation_metrics; correlation_metrics.build()'
    python plot_pearson_agreement.py
)
python "$code/sway_analysis/export_results.py" results/problem2
python "$code/figures/plot_sway_revision.py" results/problem2
```
