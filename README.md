# Video-based virtual IMUs for gait and balance

**Zahra Kavian · University of British Columbia**

This project estimates the acceleration and angular velocity that 15 body-worn inertial measurement units (IMUs) would record during mobility assessments. It combines GVHMR and WIMUSim with anatomical point tracks from AllTracker. A learned router selects a reconstruction for each sensor and signal type. The study compares reconstructed signals and gait and balance features with synchronized worn IMUs and explores recurrent-fall classification.

<p align="center">
  <img src="results/figures/method_overview.png" width="820" alt="Multi-view video feeds body motion estimation and point tracking. A router selects among four virtual IMU reconstructions.">
</p>

[Paper and appendix](https://github.com/zahra1379kavian/DL_project_report) · [Figure gallery](results/README.md) · [Reproduction guide](docs/reproduction.md)

## Results

The [figure gallery](results/README.md) maps all 11 figures in `main.tex` to their exports here. It also links the aggregate tables for reconstruction selection, standing calibration, the camera-only generator comparison and the exploratory fall analysis.

## Repository layout

| Folder | Contents |
| --- | --- |
| [Study pipeline](sensor_reconstruction/track_fusion/experiments/reconstruction/study/) | Recording recovery, tracking, reconstruction, participant-held-out routing, feature extraction and agreement |
| [Lumbar sway analysis](sensor_reconstruction/track_fusion/experiments/reconstruction/sway_analysis/) | Standing calibration, lumbar spectra, synthetic sway reconstruction and Bland–Altman plots |
| [Figure generation](sensor_reconstruction/track_fusion/experiments/reconstruction/figures/) | Method overview, ICC, Pearson correlation and route-choice plots |
| [Track fusion](sensor_reconstruction/track_fusion/) | AllTracker, CoTracker3 and Lucas–Kanade comparisons, camera timing, and reconstruction experiments |
| [Baselines](sensor_reconstruction/baselines/) | GVHMR + WIMUSim, VSMP-IMU and POSE2IMU |
| [Baseline evaluation](sensor_reconstruction/evaluation/route_comparison/) | Cohort folds, waveform and feature agreement, and baseline comparisons |
| [Preprocessing](preprocessing/) and [movement features](movement_features/) | Pose and worn-IMU preparation, task segmentation, and gait and balance feature extraction |
| [Results](results/) | All manuscript and appendix figures with aggregate tables |

## Reproduce

Use Python 3.10 for the analysis environment. The plots can be browsed on GitHub without installing any software. To regenerate plots or run the reconstruction, follow the environment and input instructions in the [reproduction guide](docs/reproduction.md). Study recordings, fitted motion, participant-level tables, clinical labels and model weights are held separately.
