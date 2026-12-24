"""Step 1a. Where does the existing body-model signal stand, by task, site, signal and band?

Scores the report's body signal (GVHMR + WIMUSim) and the routed export against the worn sensor
for every clip. Writes clip-level rows to private/ and participant-averaged tables to tables/.
"""
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

import vimu

OUT = Path(os.environ["CLAUDE_TRY"]) / "tables/01_root_cause"


def one(row):
    clip = vimu.load(row["clip_id"])
    rows = []
    for source in ("body", "rout"):
        for signal in ("acc", "gyr"):
            for item in vimu.waveform_rows(clip, clip[f"{source}_{signal}"], signal):
                rows.append(item | dict(source=source, clip_id=row["clip_id"], subject=row["subject"],
                                        task=row["task"], condition=row["condition"], cohort=row["cohort"]))
    return rows


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    cat = vimu.catalog()
    with ProcessPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 16) as pool:
        rows = [r for part in pool.map(one, cat.to_dict("records"), chunksize=8) for r in part]
    table = pd.DataFrame(rows)
    table["nrmse"] = table.rmse / table.worn
    table.to_pickle(vimu.PRIVATE / "01a_baseline_clips.pkl")
    ev = table[table.cohort.eq("evaluation")]
    ev = ev.assign(group=ev.site.map(dict(zip(vimu.NAMES, vimu.GROUP))))
    values = ["r", "r_fixed", "ratio", "nrmse", "rmse", "worn"]
    vimu.by_person(ev, values, ["source", "task", "signal", "band", "site"]).round(4).to_csv(OUT / "a_baseline_by_site.csv", index=False)
    summary = vimu.by_person(ev, values, ["source", "task", "signal", "band", "group"]).round(4)
    summary.to_csv(OUT / "a_baseline_by_group.csv", index=False)
    pd.set_option("display.width", 250)
    full = summary[summary.band.eq("full") & summary.source.eq("body")]
    print(full.pivot_table(index=["signal", "task"], columns="group", values=["r", "ratio", "nrmse"]).round(2).to_string())
    bands = vimu.by_person(ev[ev.source.eq("body")], ["r", "ratio"], ["task", "signal", "band"]).round(3)
    print(bands.pivot_table(index=["signal", "task"], columns="band", values=["r", "ratio"]).round(2).to_string())
