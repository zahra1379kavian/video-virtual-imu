# VIDIMU Figure 5 reproduction

For the separate [frozen video-to-IMU validation on the 16 paired participants](validation/README.md), see [the new figures](validation/figures/revised/paper/).

**All four trials matched [Figure 5 on page 6](https://arxiv.org/pdf/2303.16150#page=6).** The test compares left knee angles during walking forward (A01). All 12 root mean squared errors (RMSEs) match to the published two decimal places. All eight sample counts match exactly.

[Open the full-resolution figure](results/figure5.png) · [Run script](reproduce_figure5.py) · [Original notebook](vidimu-tools/synchronize/EstimateFileSynchronization.ipynb)

![Four walking trials showing the left knee angle from IMUs in red and video in blue, followed by smoothing, mean removal and alignment](results/figure5.png)

## Results

The paper and the run gave the same values below. Columns C–E compare 180 samples at 30 Hz, or six seconds. A cut of four video samples means shifting the video signal left by about 133 ms. The test leaves the files unchanged.

| Trial | C · Smoothed RMSE (°) | D · Centered RMSE (°) | E · Aligned RMSE (°) | IMU cut (samples) | Video cut (samples) |
| --- | ---: | ---: | ---: | ---: | ---: |
| S40_A01_T01 | 8.10 | 2.87 | 2.87 | 0 | 0 |
| S41_A01_T02 | 12.56 | 12.39 | 6.09 | 0 | 4 |
| S42_A01_T01 | 13.06 | 8.82 | 2.95 | 0 | 3 |
| S44_A01_T01 | 8.24 | 4.61 | 3.23 | 1 | 0 |

For example, S41 improved from 12.39° to 6.09° after shifting video four samples. S40 required no shift. The notebook's change log omits zero-shift trials, so the checks use the traces and labels in the actual plots.

## Run from the project root

The existing project environment has the required packages. The first command reproduces the figure from eight files. The second runs the original 16 subjects and 13 activities, checks for missing panels and exports the same four rows.

```bash
.venv/bin/python VIDIMU/reproduce_figure5.py
.venv/bin/python VIDIMU/reproduce_figure5.py --full
```

Both commands read the supplied TeamShare archive by default. To use another copy, append `--archive /path/to/dataset.zip`. For a fresh Python 3.10 environment, install the [tested versions](requirements.txt) with `python -m pip install -r VIDIMU/requirements.txt`. The upstream pandas concatenation emits a `FutureWarning` with pandas 2.3.3. Both runs completed successfully.

## What the check covers

- **Source.** [VIDIMU-TOOLS](https://github.com/twyncoder/vidimu-tools/tree/649fdf07513fddcf5b0462a1bd888a5b13319c9c) is saved unchanged under [vidimu-tools](vidimu-tools/) with its [GPL-3.0 license](vidimu-tools/LICENSE). The script verifies the [source checksums](upstream.sha256) and runs each Python cell in order. The full run sets only the dataset root in memory. The short run also selects the first activity and first four subjects. The notebook selects the first available trial for each subject.
- **Inputs.** The notebook uses the original BodyTrack positions (`.csv`) and OpenSim joint angles (`ik_*.mot`) in `dataset/videoandimus`. It estimates alignment from these precomputed signals. This check does not run BodyTrack on raw videos, solve inverse kinematics from raw IMUs, or apply changes to the recordings.
- **Archive.** The supplied `dataset.zip` contains 95,975,699 extra bytes. Standard ZIP extraction mislocates the early files. For this archive the script reads the original entry offsets and checks each filename and CRC during extraction. All 416 files for the full run passed. The script uses a temporary directory under `VIDIMU` and discards intermediate notebook outputs. The source archive remains unchanged. Other archive contents and the separate video ZIP remain unverified.
- **Method.** The paper caption describes median filtering. The [synchronization code](vidimu-tools/utils/syncUtilities.py) calls [a five-sample moving average](vidimu-tools/utils/signalProcessing.py) for both signals. This run follows the code. It resamples the IMU angle from 50 to 30 Hz, centers each smoothed signal over 195 samples, and compares 180 samples at shifts of 0–14 samples in either direction.
- **Verification.** The script independently recomputes each RMSE from plotted samples, checks the labels and verifies the overlap between panels D and E after the reported shifts. The published values are test expectations only. The full run produced plots for all 208 trials. Only the four published trials have numerical reference checks.
- **Presentation.** The PNG uses the notebook's plotted lines, axes and numerical labels. The export adds the A–E headings and adjusts the title, font and spacing to fit the four published rows.

## Reference

Martínez-Zarzuela, M. et al. [Multimodal video and IMU kinematic dataset on daily life activities using affordable devices](https://doi.org/10.1038/s41597-023-02554-9). *Scientific Data* **10**, 648 (2023). [Authors' code](https://github.com/twyncoder/vidimu-tools) · [Dataset record cited by the authors](https://doi.org/10.5281/zenodo.8210563).
