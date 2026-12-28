"""Rebuild the manuscript PNGs from the aggregate CSVs in 12_followup.

From the repository root:
    python Claude_try/new_pipline/12_followup/paper_figures/make.py

Requires Times New Roman (regular and bold), matplotlib, numpy and pandas.
These panels need no participant-level inputs, training or scoring jobs.
For the separate clinical associations, use clinical_panels.py in the study
environment. Its module docstring includes the commands and inclusion rule.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor

from diagnostics import make_diagnostics
from features_panel import make_features
from frailty import make_frailty
from reviewer_panels import make_checks
from stride_panels import make_strides
from waveforms import make_waves

SECTIONS = {"features": make_features, "waveforms": make_waves,
            "diagnostics": make_diagnostics, "strides": make_strides, "frailty": make_frailty,
            "checks": make_checks}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--section", choices=SECTIONS, action="append", help="Only render this section")
    parser.add_argument("--jobs", type=int, default=1, help="Concurrent rendering processes")
    args = parser.parse_args()
    jobs = [SECTIONS[s] for s in dict.fromkeys(args.section or SECTIONS)]
    if args.jobs == 1:
        for job in jobs:
            job()
    else:
        with ProcessPoolExecutor(max_workers=min(args.jobs, len(jobs))) as pool:
            for task in [pool.submit(job) for job in jobs]:
                task.result()


if __name__ == "__main__":
    main()

