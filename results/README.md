# Paper figures

The [Problem 2 rerun](problem2/README.md) contains the corrected sway results and a [before-and-after comparison](problem2/figures/sway_before_after.png). The original exports remain below.

The 11 files below are byte-for-byte copies of the figures included by [`main.tex`](https://github.com/zahra1379kavian/DL_project_report/blob/78cb73e0bc28e76eb237fb2f48783537bc3e733d/main.tex). The LaTeX paths identify the corresponding files in the manuscript repository.

| Location | Figure | LaTeX filename |
| --- | --- | --- |
| Main text | [Video to virtual IMUs](figures/method_overview.png) | `virtual_imu_overview.png` |
| Main text | [Body-model ICC](figures/icc_body_model.pdf) | `fig_atlas_A_body_alone.pdf` |
| Main text | [Change in ICC with routing](figures/icc_router_change.pdf) | `fig_atlas_B_router_change.pdf` |
| Appendix | [Body-model Pearson correlation](figures/pearson_body_model.pdf) | `fig_pearson_A_body_alone.pdf` |
| Appendix | [Change in Pearson correlation with routing](figures/pearson_router_change.pdf) | `fig_pearson_B_router_change.pdf` |
| Appendix | [Router choices by task and movement](figures/router_choices_by_task_and_movement.pdf) | `fig4_router_choices_split.pdf` |
| Appendix | [Lumbar displacement spectra during standing sway](figures/lumbar_spectrum.pdf) | `lumbar_spectrum.pdf` |
| Appendix | [Displacement and acceleration during controlled sway](figures/controlled_sway.pdf) | `controlled_sway.pdf` |
| Appendix | [Lateral displacement and specific force](figures/sway_direction.pdf) | `sway_direction.pdf` |
| Appendix | [Bland–Altman plots for calibrated lumbar tilt](figures/sway_bland_altman.png) | `fig_sway_bland_altman.png` |
| Appendix | [Waveform RMSE for expanded and matched recordings](figures/signal_rmse_by_task.pdf) | `fig7_signal_rmse.pdf` |

## Aggregate tables

- [ICC by feature and change with routing](tables/icc_router_change_by_feature.csv) and [Pearson correlation by feature and change with routing](tables/pearson_router_change_by_feature.csv)
- [Route shares by task](tables/route_shares_by_task.csv), [route outcomes by movement](tables/route_choices_by_movement.csv) and [route outcomes by signal and movement](tables/route_outcomes_by_signal_and_movement.csv)
- [Reconstruction and selection ablation](tables/reconstruction_selection.csv), [standing amplitude calibration](tables/standing_calibration.csv), [paired calibration intervals](tables/standing_calibration_intervals.csv) and [individual lumbar sway agreement](tables/lumbar_sway_agreement.csv)
- [Waveform RMSE and bootstrap intervals](tables/signal_rmse_by_task.csv) and [generator feature agreement](tables/generator_feature_agreement.csv)
- [Exploratory fall history classification during sway](tables/standing_fall_history.csv)

## Earlier exports

The [vector method diagram](figures/method_overview.pdf) and the [earlier recurrent-fall comparison across mobility tasks](figures/recurrent_fall_classification.pdf) remain available. The earlier comparison has its own [AUC table](tables/recurrent_fall_classification.csv).

See the [reproduction guide](../docs/reproduction.md) for the inputs and scripts behind the manuscript results.
