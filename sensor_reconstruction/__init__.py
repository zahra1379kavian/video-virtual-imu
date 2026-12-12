"""Video-based virtual IMU reconstruction and baseline implementations."""

from pathlib import Path

_ROOT = Path(__file__).resolve().parent
__path__.append(str(_ROOT / "baselines/gvhmr_wimusim/pipeline"))
