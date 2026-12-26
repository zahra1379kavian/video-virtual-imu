"""Supplementary T4 comparator panel exactly as listed in the design, plus calibration.
The prespecified comparison with all comparators stays in the parent folder."""
from pathlib import Path
import clinical as c
import pandas as pd
D=Path(__file__).resolve().parent/'t4'
D.mkdir(exist_ok=True)
c.FULL=['body','cal','rout','recorder_atten','recorder_uniform','recorder_stage']
pd.read_csv(c.H/'gyro_guard.csv').to_csv(D/'gyro_guard.csv',index=False)
c.H=D
p=c.pair(c.FULL)
t,avg=c.run(p,'evaluation',c.FULL,D/'same.csv',primary=True)
c.gates(t,avg)
c.run(p,None,c.FULL,D/'all40.csv')
c.run(c.whole(p),'evaluation',c.FULL,D/'whole.csv')
