"""Experiment 11, step 3. Run the project's fall-classification code, unchanged, on another set of virtual signals.

The code in classification_predictio_task/algorithms/Claude_suggestion_FPF/virtual_IMU takes the folder it reads and
the folders it writes from its `paths` module. This wrapper puts a replacement for that one module in place before the
package is imported, then starts the package's own entry points. No file of the project is edited, and everything is
written under Claude_try/private/fall/<set>/.

  python run_fall.py --set a40_hyb5 --stage prepare --device cuda:1 --workers 10    signals -> embeddings and features
  python run_fall.py --set a40_hyb5 --stage evaluate --workers 14                   models and 500 label shuffles
  python run_fall.py --set a40_hyb5 --stage summarise
  python run_fall.py --set a40_hyb5 --stage plot

Run it with a clean PYTHONPATH (not Claude_try/env.sh): module names of the two code bases would collide.
Fall labels are read by the project's code in the evaluate and summarise stages only.
"""
import argparse
import os
from pathlib import Path
import runpy
import sys
import types

HERE = Path(__file__).resolve()
PRIVATE = Path(os.environ.get("CLAUDE_TRY_PRIVATE", HERE.parents[2] / "private"))
PROJECT = Path(os.environ.get("FALL_PROJECT", Path.home() / "fall_project"))
PACKAGE = "classification_predictio_task.algorithms.Claude_suggestion_FPF.virtual_IMU"
ANALYSIS = "classification_predictio_task.analysis.Claude_suggestion_FPF.virtual_IMU"
ROUTED = Path("/Data/zkavian/reconstruct_sensors_by_camera/outputs/paper_alltracker/virtual_imu")
ROUTED_METHOD = "AllTracker four-candidate waveform-loss router"


def method_label(name):
    return ROUTED_METHOD if name == "rout_check" else f"Claude_try {name}"


def redirect(name):
    """Stand-in for <package>/paths.py: same names, other folders."""
    base = PRIVATE / "fall" / name
    paths = types.ModuleType(PACKAGE + ".paths")
    paths.SOURCE = name
    paths.METHOD = method_label(name)
    paths.ROOT = ROUTED if name == "rout_check" else base / "virtual_imu"
    paths.PACKAGE = PROJECT / PACKAGE.replace(".", "/")
    paths.SUBDIR = name
    paths.LOCAL = base / "local"
    paths.OUTPUT = base / "results"
    paths.MAIN = paths.OUTPUT / "main_run"
    sys.modules[PACKAGE + ".paths"] = paths
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--set", required=True)
    parser.add_argument("--stage", required=True, choices=["prepare", "evaluate", "summarise", "plot"])
    parser.add_argument("--device", default="cuda:1")
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    for key in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"]:
        os.environ[key] = "1"
    os.environ.setdefault("MPLBACKEND", "Agg")
    os.chdir(PROJECT)
    sys.path.insert(0, str(PROJECT))
    paths = redirect(args.set)
    module, argv = {
        "prepare": (PACKAGE + ".prepare", ["--root", str(paths.ROOT), "--device", args.device, "--workers", str(args.workers)]),
        "evaluate": (PACKAGE + ".evaluate", ["--workers", str(args.workers)]),
        "summarise": (ANALYSIS + ".summarise", []),
        "plot": (ANALYSIS + ".plot", ["--steps", "performance"]),
    }[args.stage]
    sys.argv = [module] + argv
    runpy.run_module(module, run_name="__main__", alter_sys=True)
    used = sys.modules[PACKAGE + ".paths"]
    assert used is paths and str(used.LOCAL).startswith(str(PRIVATE)), "the redirection was not used"


if __name__ == "__main__":
    main()
