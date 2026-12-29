"""Locations for the frozen VIDIMU external validation."""
import os
from pathlib import Path
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
P = ROOT / 'Claude_try/new_pipline'
DATA = Path(os.environ.get('VIDIMU_DATA', '/mnt/TeamShare/Data_Masterfile/H20-00572_All-Dressed/Zahra-Thesis-Data/fall_datasets/VIDIMU'))
ARCHIVE = DATA / 'frozen_validation'
WORK = Path(os.environ.get('VIDIMU_WORK', '/Data/zkavian/VIDIMU'))
VENDOR = Path.home() / 'fall_project/reconstruct_sensors_by_camera/vendor'
HTD = P / '01b_body/private'
OUT = HERE / 'results'
def ids():
    return (WORK / 'clips.txt').read_text().splitlines()
