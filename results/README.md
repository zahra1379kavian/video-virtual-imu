# Paper figures

The PDFs match the figures included by the manuscript at revision `f1daed1`. The order below follows the manuscript.

| Location | Figure | Analysis |
| --- | --- | --- |
| Method | [Video to virtual IMUs](figures/method_overview.pdf) | GVHMR body motion and anatomical point tracks feed four reconstruction candidates. |
| Experiments | [Body-model ICC](figures/icc_body_model.pdf) | Absolute agreement between body-model features and worn IMU features. |
| Experiments | [Change in ICC with routing](figures/icc_router_change.pdf) | Paired change in agreement for eyes-open and eyes-closed standing. |
| Experiments | [Signal RMSE by task](figures/signal_rmse_by_task.pdf) | Band-limited waveform RMSE with held-half sensor-axis alignment. |
| Experiments | [Recurrent-fall classification](figures/recurrent_fall_classification.pdf) | ROC AUC for worn and virtual input features across mobility tasks. |
| Appendix | [Body-model Pearson correlation](figures/pearson_body_model.pdf) | Pearson's correlation between body-model features and worn IMU features. |
| Appendix | [Change in Pearson correlation with routing](figures/pearson_router_change.pdf) | Paired change in feature correlation during standing. |
| Appendix | [Router choices by task and movement](figures/router_choices_by_task_and_movement.pdf) | Route selection and switches from the body-only reconstruction across task conditions. |

See the [reproduction guide](../docs/reproduction.md) for the inputs and scripts behind each result.

## Aggregate tables

- [ICC by feature and change with routing](tables/icc_router_change_by_feature.csv)
- [Pearson correlation by feature and change with routing](tables/pearson_router_change_by_feature.csv)
- [Waveform RMSE and bootstrap intervals](tables/signal_rmse_by_task.csv)
- [Recurrent-fall AUC and bootstrap intervals](tables/recurrent_fall_classification.csv)
- [Route shares by task](tables/route_shares_by_task.csv) and [route decisions by amount of movement](tables/route_choices_by_movement.csv)
