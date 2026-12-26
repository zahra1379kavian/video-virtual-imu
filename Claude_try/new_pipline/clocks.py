"""Frozen experiment 23 video-clock acceptance. Offsets are camera time -> reference time."""
import pandas as pd
import vimu
def accepted(loose=True):
    s=pd.read_csv(vimu.PRIVATE/'checks/sync_cameras.csv')
    narrow=s.source.eq('refined') & s.narrow_peak.ge(.3) & s.narrow_lag_s.abs().le(.2)
    margin=(s.peak-s.second)
    wide=s.source.eq('blind') & s.peak.ge(.3) & s.wide_lag_s.abs().le(2.2)
    return s[narrow | (wide & (margin.ge(.12 if loose else .15) | (s.task.eq('walk') & margin.ge(.04 if loose else .05))))]
