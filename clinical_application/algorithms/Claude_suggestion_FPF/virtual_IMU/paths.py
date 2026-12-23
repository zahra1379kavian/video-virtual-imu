import os
from pathlib import Path

from ..paths import RESULTS


SOURCE = os.environ.get('FPF_VIRTUAL_SOURCE', 'paper_alltracker')
METHOD = {'paper_alltracker': 'AllTracker four-candidate waveform-loss router', 'gvhmr_wimusim': 'GVHMR + WIMUSim'}[SOURCE]
ROOT = Path('/Data/zkavian/reconstruct_sensors_by_camera/outputs') / SOURCE / 'virtual_imu'
PACKAGE = Path(__file__).resolve().parent
SUBDIR = '' if SOURCE == 'paper_alltracker' else SOURCE
LOCAL = PACKAGE / 'local' / SUBDIR
OUTPUT = RESULTS / 'virtual_IMU' / SUBDIR
MAIN = OUTPUT / 'main_run'
