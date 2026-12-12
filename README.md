# Video-based virtual IMUs for gait and balance

**Zahra Kavian · University of British Columbia**

This project estimates the acceleration and angular velocity that 15 body-worn inertial measurement units (IMUs) would record during mobility assessments. It combines GVHMR and WIMUSim with anatomical point tracks from AllTracker. A learned router selects a reconstruction for each sensor and signal type. The study compares reconstructed signals and gait and balance features with synchronized worn IMUs and explores recurrent-fall classification.

<p align="center">
  <img src="results/figures/method_overview.png" width="820" alt="Multi-view video feeds body motion estimation and point tracking. A router selects among four virtual IMU reconstructions.">
</p>

[Paper and appendix](https://github.com/zahra1379kavian/DL_project_report) · [Figure gallery](results/README.md) · [Reproduction guide](docs/reproduction.md)

## Results

| Paper | Appendix |
| --- | --- |
| [Method overview](results/figures/method_overview.pdf) | [Pearson correlation with the body model](results/figures/pearson_body_model.pdf) |
| [ICC with the body model](results/figures/icc_body_model.pdf) | [Change in Pearson correlation with routing](results/figures/pearson_router_change.pdf) |
| [Change in ICC with routing](results/figures/icc_router_change.pdf) | [Router choices by task and amount of movement](results/figures/router_choices_by_task_and_movement.pdf) |
| [Signal RMSE by mobility task](results/figures/signal_rmse_by_task.pdf) | |
| [Recurrent-fall classification by task](results/figures/recurrent_fall_classification.pdf) | |

## Repository layout

| Folder | Contents |
| --- | --- |
| [Study pipeline](sensor_reconstruction/track_fusion/experiments/reconstruction/study/) | Recording recovery, tracking, reconstruction, participant-held-out routing, feature extraction and agreement |
| [Figure generation](sensor_reconstruction/track_fusion/experiments/reconstruction/figures/) | ICC, Pearson correlation, waveform RMSE, recurrent-fall classification and route-choice plots |
| [Track fusion](sensor_reconstruction/track_fusion/) | AllTracker, CoTracker3 and Lucas–Kanade comparisons, camera timing, and reconstruction experiments |
| [Baselines](sensor_reconstruction/baselines/) | GVHMR + WIMUSim, VSMP-IMU and POSE2IMU |
| [Baseline evaluation](sensor_reconstruction/evaluation/route_comparison/) | Cohort folds, waveform and feature agreement, and baseline comparisons |
| [Preprocessing](preprocessing/) and [movement features](movement_features/) | Pose and worn-IMU preparation, task segmentation, and gait and balance feature extraction |
| [Results](results/) | The eight figure PDFs used by the manuscript and appendix, with the method overview preview |

## Reproduce

Use Python 3.10 for the analysis environment. The plots can be browsed on GitHub without installing any software. To regenerate plots or run the reconstruction, follow the environment and input instructions in the [reproduction guide](docs/reproduction.md). Study recordings, fitted motion, participant-level tables, clinical labels and model weights are held separately.
