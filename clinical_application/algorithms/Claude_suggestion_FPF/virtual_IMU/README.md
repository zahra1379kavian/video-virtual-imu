# FPF with virtual IMUs

This is an exploratory adaptation of the [original protocol](../PROTOCOL.md). All six tests use the AllTracker virtual signals for both UniMTS and the IMU movement features. The frozen MotionBERT embeddings, video features, camera selection and paired video comparison groups are unchanged. The [result summary](../../../results/Claude_suggestion_FPF/virtual_IMU/README.md) links to the figures.

The AllTracker router can select the unmodified GVHMR + WIMUSim signal. It did so for 93.3% of the generated accelerometer traces. See the [source audit](../../../analysis/Claude_suggestion_FPF/virtual_IMU/SOURCE_AUDIT.md) for overlap by test, sway signal checks, validation limits and the commands to compare the two runs.

## Reproduce the analysis

Run from the project root with the existing project environment. The commands below use the second CUDA device for UniMTS. Omit the device argument for CPU inference. Each command writes only to the virtual IMU directories.

```bash
algorithm=classification_predictio_task.algorithms.Claude_suggestion_FPF
analysis=classification_predictio_task.analysis.Claude_suggestion_FPF.virtual_IMU
local_data=classification_predictio_task/algorithms/Claude_suggestion_FPF/virtual_IMU/local
results=classification_predictio_task/results/Claude_suggestion_FPF/virtual_IMU
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

.venv/bin/python -m unittest "$algorithm.virtual_IMU.test_virtual" "$algorithm.test_fpf"
.venv/bin/python -m "$algorithm.virtual_IMU.prepare" --device cuda:1 --workers 10
.venv/bin/python -m "$algorithm.virtual_IMU.evaluate" --workers 20
.venv/bin/python -m "$algorithm.external_walk" apply --embeddings "$local_data" --output "$results/main_run"
.venv/bin/python -m "$analysis.summarise"
.venv/bin/python -m "$analysis.smoke" --workers 20
.venv/bin/python -m "$analysis.plot"
.venv/bin/python -m "$analysis.verify"
```

The input directory defaults to `/Data/zkavian/reconstruct_sensors_by_camera/outputs/paper_alltracker/virtual_imu/`. Its parent holds `virtual_imu_catalog.csv` and `verified_signal_files.csv`. The preparation stage verifies every HDF5 file against that inventory, including identity, recording integrity, and the 15 positions. It reads the original classification input directory for participant identifiers. The fall labels enter the evaluation stage. The existing external walking check also requires the original LTMM lumbar embeddings.

## Mapping all 15 sites

The project's UniMTS implementation follows its training range of one to five sensors at a time. The three passes below contain each site exactly once per window. A hand and a wrist share the same nearest graph node, as do a shank and a foot. The groups keep those signals separate.

| Pass | Generated sites | UniMTS node indices |
|---|---|---|
| 1 | Lumbar, left and right feet, left and right wrists | 9, 3, 7, 17, 21 |
| 2 | Sternum, left and right upper arms, left and right hands | 11, 15, 19, 17, 21 |
| 3 | Forehead, left and right upper legs, left and right lower legs | 13, 1, 5, 3, 7 |

Body-frame acceleration in m/s² includes gravity. Each continuous clip is resampled separately from approximately 128 Hz to 20 Hz. The standard 10-second window and tail rule is applied. The three 512-value vectors are averaged within a window, then windows are averaged within each participant and test. The independent lumbar pass is used only for the original external walking comparison.

Short clips below the original three-second minimum are skipped by the encoder when a longer clip exists for that participant and test. For three participants whose only TUG recording is shorter, the full clip repeats to fill 10 seconds. A sensitivity analysis removes those participants. All clips contribute to movement feature extraction at their native durations.

## Inputs and comparisons

- `prepare.py` runs the project's existing movement extractor separately on each self-referencing virtual HDF5. Each measure uses the sites specified by its existing definition. The original measurement exclusions, estimator checks and participant-level median aggregation apply. A measure requiring an 8 Hz bandwidth is ineligible when the export has a lower or undocumented motion cutoff.
- Two raw eye-condition attributes disagree with the aligned video, the virtual catalog and the [reviewed project corrections](../../tabpfn_3_5/README.md). The analysis uses the reviewed eyes-open condition in memory for those clips. The original attributes remain in `local/recordings.csv`.
- `inputs.py` loads feature columns for video only from the existing classification matrix. It loads the virtual feature matrix from `local/`. The original paired participant lists come from the task, source and participant identifiers of the saved run. The main comparison therefore preserves the original 37-person eyes-open cohort. Both additional recordings enter the all-available analysis.
- `evaluate.py` calls the original evaluator for the measured outcomes, leave-one-out probabilities and the two ridge sensitivity checks. In `resample.py`, each held-out pair shares its label-independent transforms across permutations. Each shuffle recomputes ANOVA selection and all ridge fits with the same logistic loss, intercept, C and L-BFGS settings. The resampled implementation is checked against the original on the observed labels and on random and planted labels. Completed groups are cached by input and code hashes.
- The [analysis code](../../../analysis/Claude_suggestion_FPF/virtual_IMU) verifies the paired video probabilities, pair outcomes, feature selections and shuffled AUCs against the original result. It retains the original video bootstrap intervals because the changed IMU group sizes move the shared random stream. Family-adjusted p-values use the new maximum over 36 comparisons.
- The main results use the original keys `imu`, `video` and `combined`. In this folder `imu` always denotes virtual IMU. The `imu_all` rows use every available virtual recording for the outcome and test. The `cohort_checks` folder adds both video and fusion on the expanded sway cohort and on the strict TUG cohort.

## Separate GVHMR + WIMUSim signals

[gvhmr_wimusim.py](gvhmr_wimusim.py) replays saved GVHMR body motion in WIMUSim for every site and clip. The resulting dataset is in `/Data/zkavian/reconstruct_sensors_by_camera/outputs/gvhmr_wimusim/virtual_imu/`. The existing classification results above still use the AllTracker outputs.

To reproduce the signals in a new directory, run from the repository root with the reconstruction environment. The output directory must be new to protect completed datasets.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python_gvhmr=/Data/zkavian/reconstruct_sensors_by_camera/envs/gvhmr/bin/python
"$python_gvhmr" -m classification_predictio_task.algorithms.Claude_suggestion_FPF.virtual_IMU.gvhmr_wimusim --workers 8 --output /Data/zkavian/reconstruct_sensors_by_camera/outputs/gvhmr_wimusim_replay
```

The previous clip catalog identifies the original simulations, timing and video coverage. Each new signal comes from GVHMR motion, a 6 Hz motion filter and WIMUSim with nominal sensor placements, zero bias and zero noise. The simulator runs on the full clip before excluding 0.25 seconds at each edge. The code reads the archived simulation values only to measure reproducibility. It does not use AllTracker corrections, routing or worn IMU waveforms.

The rate comes from the saved simulation settings when available and otherwise from the median interval between video timestamps. The audit reports the maximum absolute difference from the archived body simulation for every clip and signal. The HDF5 attribute `recorded_condition` preserves the originally recorded eye condition alongside the reviewed `condition`. The catalog, individual file checksums, coverage table and verification summary are next to the `virtual_imu` directory.

## Classification with GVHMR + WIMUSim

The [GVHMR + WIMUSim results](../../../results/Claude_suggestion_FPF/virtual_IMU/gvhmr_wimusim/README.md) use a dedicated input directory and separate outputs. The setting `FPF_VIRTUAL_SOURCE=gvhmr_wimusim` selects the signal root, the local feature and embedding cache, and the results folder together. Preparation checks the reconstruction method in every HDF5. The default source remains `paper_alltracker`.

Run from the repository root. The subshell keeps the setting local to this run. The two long commands for evaluation and smoke tests can run concurrently once preparation finishes.

```bash
(
    set -e
    export FPF_VIRTUAL_SOURCE=gvhmr_wimusim
    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
    algorithm=classification_predictio_task.algorithms.Claude_suggestion_FPF
    analysis=classification_predictio_task.analysis.Claude_suggestion_FPF.virtual_IMU
    local_data=classification_predictio_task/algorithms/Claude_suggestion_FPF/virtual_IMU/local/gvhmr_wimusim
    results=classification_predictio_task/results/Claude_suggestion_FPF/virtual_IMU/gvhmr_wimusim

    .venv/bin/python -m unittest "$algorithm.virtual_IMU.test_virtual" "$algorithm.test_fpf"
    .venv/bin/python -m "$algorithm.virtual_IMU.prepare" --device cuda:1 --workers 12
    .venv/bin/python -m "$algorithm.virtual_IMU.evaluate" --workers 14
    .venv/bin/python -m "$algorithm.external_walk" apply --embeddings "$local_data" --output "$results/main_run"
    .venv/bin/python -m "$analysis.summarise"
    .venv/bin/python -m "$analysis.smoke" --workers 14
    .venv/bin/python -m "$analysis.plot"
    .venv/bin/python -m "$analysis.verify"
)
```

To redraw the ten PNGs after a completed run, use `FPF_VIRTUAL_SOURCE=gvhmr_wimusim .venv/bin/python -m classification_predictio_task.analysis.Claude_suggestion_FPF.virtual_IMU.plot`. Run the corresponding `verify` module with the same source setting to refresh the figure checksums.
