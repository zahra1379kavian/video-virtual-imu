"""Configure work directories and model assets for sway analysis."""

from pathlib import Path
import sys

from study_paths import FIGURE_OUTPUT, REPOSITORY, WORK as REPO_WORK, configured_path

VENDOR = configured_path(
    "VIRTUAL_IMU_VENDOR",
    REPOSITORY / "sensor_reconstruction/baselines/gvhmr_wimusim/dependencies/vendor",
)
GVHMR = VENDOR / "GVHMR"
SMPL = GVHMR / "inputs/checkpoints/body_models/smplx/SMPLX_NEUTRAL.npz"
WORK = configured_path("SWAY_WORK", REPO_WORK / "sway_control")
FIGURES = configured_path("SWAY_FIGURES", FIGURE_OUTPUT)

STUDY_CODE = Path(__file__).resolve().parent.parent / "study"
sys.path.insert(0, str(STUDY_CODE))
