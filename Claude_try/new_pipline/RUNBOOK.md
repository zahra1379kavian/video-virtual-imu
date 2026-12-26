# Reproducing the stage checks

Use the original repository, study mounts and software environments. Paths below are relative to this folder after sourcing the environment. The catalogue, mounted recorder volumes, study extractor, frozen evaluations of historical methods, clock table, GVHMR results and locally licensed body models are required. No participant videos, per-person features or model weights are embedded in this document. The private subfolders, plots and logs are local under the study's existing ignore rules.

```bash
# Run from the repository root
source Claude_try/new_pipline/env.sh
```

The variable `py` selects the feature environment. The variable `gp` selects the GVHMR, PyTorch and WIMUSim environment. The server uses a 32-thread CPU and two TITAN RTX cards. The Mac ran the independent CPU and Metal numerical checks using its local PyTorch installation. Keep the study data on the server. The solver checks use synthetic data and do not require the participant files.

The files named `claude*.md` contain static reviews of code and method, before execution. They include concerns raised about earlier versions. For a new implementation, `bash review.sh path/to/new_review.md PIPELINE.md path/to/code.py` sends the listed design and code files to the Claude CLI without tools. Keep recordings, keys, clinical tables and participant-level outputs out of review inputs. When reproducing, inspect each stage before advancing. Use a fresh output folder when changing upstream inputs. The tracking and benchmark scripts resume from existing files.

## Reproduction order

### Scoring, clocks and coverage

```bash
"$py" 00_scoring/run.py
"$py" 06_clocks/run.py
"$py" 01_coverage/run.py
"$py" 08_stitching/run.py
"$py" 01b_body/audit.py
```

T0 re-extracts the nominal body signals and checks historical means. All new feature scores use participant medians. The frozen study clock table supplies offsets to which the two screening choices are applied in clocks.py. The relaxed screen is the default. The archived original-screen coverage is in 01_coverage/strict.csv. For a fresh sensitivity run use the original screen in a separate copy of 01_coverage so that the per-person files for T8 remain aligned with the selected analysis.

### Body-model and tracker experiments

The HTD checkout and supplemental imports live under 01b_body/private. The checkpoint is weights/pvanet.pt there. refine.py verifies the full SHA-256 before use. The tracker wrappers expect the local CoTracker and AllTracker code in the study store, the CoWTracker2 checkout and safetensors under 02_tracker/private and the local ffmpeg executable on PATH.

```bash
"$gp" 01b_body/refine.py audit
CUDA_VISIBLE_DEVICES=0 "$gp" 01b_body/refine.py 0 1
CUDA_VISIBLE_DEVICES="" "$gp" 01b_body/compare.py
"$py" 10_extractor/extract.py htd
"$py" 11_evaluation/clinical.py htd

export PATH="$PWD/02_tracker/private:$PATH"
"$gp" 02_tracker/bench.py prepare lk
CUDA_VISIBLE_DEVICES=1 "$gp" 02_tracker/bench.py co all cow
"$gp" 02_tracker/segment.py
"$gp" 02_tracker/bench.py score
```

The comma-free STIMULI environment variable selects jobs by their single-digit IDs. For example, use separate GPU workers with STIMULI=3012 and STIMULI=54. The 901-frame benchmark reports synthetic position noise, drift, coverage, gain and phase. The empirical Stage A diagnostic is fixed to GVHMR and LK. It does not depend on choosing a benchmark winner. Independent GPU benchmarks and the diagnostic can overlap in time. A failed tracker benchmark disqualifies the tested chain as a validated implementation.

### Point measurements and camera diagnostics

```bash
mkdir -p 02b_recorder/private
"$py" 02b_recorder/inventory.py
g++ -O3 -fPIC -shared 02b_recorder/mesh.cpp -o 02b_recorder/private/raster.so
"$gp" 02b_recorder/track.py pilot 5
"$gp" 02b_recorder/track.py main 15
"$gp" 02b_recorder/track.py other 11
"$py" 02b_recorder/quality.py
CUDA_VISIBLE_DEVICES=0 "$gp" 06_clocks/geometry.py
```

Each view file in 02b_recorder/private/tracks has reference-clock times, pose landmarks, mesh-registration diagnostics, point rows and a fit array. The fit array is indexed by current frame and patch. Its eight columns are translation x and y in original pixels, in-plane rotation in radians, fractional scale change, surviving count, attempted count, RMS similarity residual and median forward–backward error in pixels. Patches 0–14 follow vimu.SITES. Three further patches measure background movement.

The point rows are current frame index, patch index, previous x and y, current x and y, forward-and-backward status, retained indicator, LK photometric difference, reverse error and similarity residual. A retained point can belong to a patch too small for a stable fit. Unavailable fits have missing residuals. The confidence inputs are consistency measures. They are neither calibrated probabilities nor independent ground truth. Flow is pose-initialised in the forward direction only. Backward tracking, pixel bounds and photometric filters further check the result. Mesh masks gate seeds, then points are re-seeded every five frames.

### Fixed diagnostic and simulation

```bash
"$gp" 04_stage_a/check.py cpu cuda
for branch in "" recorder; do
    export PIPE_BRANCH="$branch"
    "$py" 03_measurements/observe.py
    "$py" 03b_uncertainty/fit.py
    "$gp" 03b_uncertainty/test.py
    "$gp" 05_simulation/build.py
done
PIPE_BRANCH=recorder "$py" 03b_uncertainty/quality_check.py
unset PIPE_BRANCH
"$py" 04_stage_a/trace.py
```

The empty branch selects the historical LK cache for the design's original T3. The recorder branch reads the newly tracked points and writes to isolated recorder subfolders. The two versions differ in support, source and temporal taper as well as diagnostics. The reduced-quality analysis refits on identical recorder data, removing only spatial residual and ambiguity.

Each new Stage A position file is in 04_stage_a/recorder/private. It contains a site-by-sample correction in metres, track fraction per band, depth suppression, and dominant-source flags in the mounted sensor axes. Bands are approximately 0.1–1, 1–3 and 3–6 Hz. Codes 0, 1 and 2 respectively mean body prior, image tracks and depth suppression. These are local sensitivities of the position update before the final filter and differentiation. They do not apportion gravity or uniquely decompose an acceleration sample. The gyro flag is always zero.

Virtual sensor files in 05_simulation/recorder/private contain acc in m/s² including gravity, gyr in rad/s, and quat in wxyz order. Axes follow the calibrated sensor frame. Each has 15 sites and the original study sample grid, available from vimu.load(clip_id) as video_t and body_valid. Calibration is a constant per-site rotation fitted by pooling movements of the five development people. The study's previous task-indexed rotation choice would require the task at inference. The nominal placement is retained.

### Features and comparisons

```bash
"$py" 10_extractor/extract.py anatomy
"$py" 10_extractor/diagnose.py
"$gp" 11_evaluation/waves.py
"$py" 11_evaluation/clinical.py main
"$py" 11_evaluation/t4.py
"$py" 11_evaluation/figures.py
```

Read 10_extractor/FRAMES.md and 11_evaluation/PROTOCOL.md. The secondary T4 analysis has its own folder. The historical, all-method and T4 comparisons have different intersections. Never combine coefficients from different panels as a paired gain. The three-axis waveform metric estimates one proper rotation on the other half of each same-method sample window. Fixed-axis scores are provided as well. The previously estimated video-to-worn lag is used for training and scoring, never generation. TUG boundaries use the same lag. Existing study feature extraction retains the original matched clip windows.

### Additional views and later source check

```bash
export PIPE_BRANCH=recorder
"$gp" 07_multiview/check.py cpu cuda
"$gp" 07_multiview/solve.py pilot
"$gp" 07_multiview/solve.py
"$py" 10_extractor/extract.py multi loose
"$py" 10_extractor/extract.py multi strict
"$py" 07_multiview/score.py
"$gp" 02c_source_check/recheck.py
PYTHONPATH="$PWD/02b_recorder:$PYTHONPATH" "$gp" 02c_source_check/extended.py
"$gp" 02c_source_check/coverage.py
unset PIPE_BRANCH
"$py" 09_connected/gate.py
```

The additional-view solver uses step innovations in a local camera fitted to the primary body, with no room-coordinate hand-off. Its outputs follow the manifest in 07_multiview/private/views.csv. The source recheck is separate. It verifies new file paths against the original timing and pixel thresholds. The 02c signals and axis records cover newly verified evaluation clips only. They do not overwrite either branch or the prespecified comparisons.

The T9 gate records prerequisite outcomes. A failed Stage A ends the connected-body path. There is no fitted Stage B model in this run.
