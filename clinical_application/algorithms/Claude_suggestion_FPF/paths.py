from pathlib import Path


PACKAGE = Path(__file__).resolve().parent
TASK_ROOT = PACKAGE.parents[1]
DATA_ROOT = TASK_ROOT / 'algorithms/tabpfn_3_5/data'
LOCAL = PACKAGE / 'local'
RESULTS = TASK_ROOT / 'results' / PACKAGE.name   # every output of the pipeline and of its checks
FIGURES = RESULTS / 'figures'

# Large files and participant recordings stay outside the repository.
STORE = Path('/Data/zkavian/unimts_task_probe')
CHECKPOINT = STORE / 'checkpoint/UniMTS.pth'
CHECKPOINT_SHA256 = 'a9858c0084d936655240407e30ff9db9adeded6a67dc5650e3f667578e93b220'
LTMM = STORE / 'ltmm'

SHARE = Path('/mnt/TeamShare/Data_Masterfile/H20-00572_All-Dressed/Zahra-Thesis-Data/fall_datasets')
PREPROCESSED = SHARE / 'preprocessed'
