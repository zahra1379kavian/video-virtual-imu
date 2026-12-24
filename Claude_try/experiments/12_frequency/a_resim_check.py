"""12a. Does the numpy re-simulator (lib/resim.py) reproduce the study's cached body-model signals?

Writes private/12_resim_check.csv: per clip, the largest position difference (m) and the correlation of the
re-simulated accelerometer and gyroscope with the cached ones. Clips that do not reproduce (the 'recover' clips,
whose stored motion file belongs to an earlier run) are left out of every re-simulation experiment.
"""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import resim
import vimu


def one(row):
    clip = vimu.load(row["clip_id"])
    out = dict(clip_id=row["clip_id"], task=row["task"], kind=row["kind"], motion=resim.has_motion(clip))
    if not out["motion"] or "body_pos" not in clip:
        return out
    try:
        sim = resim.simulate(clip)
    except Exception as error:
        return out | dict(error=type(error).__name__)
    if sim["pos"].shape != clip["body_pos"].shape:        # stored motion does not cover the clip's samples
        return out | dict(error="coverage")
    ok = clip["body_valid"] & np.isfinite(clip["body_acc"]).all(2)
    out["pos_err"] = float(np.nanmax(np.abs(sim["pos"] - clip["body_pos"])))
    for key in ("acc", "gyr"):
        a, b = sim[key][ok], clip["body_" + key][ok]
        out["r_" + key] = float(np.corrcoef(a.ravel(), b.ravel())[0, 1])
    return out


if __name__ == "__main__":
    cat = vimu.catalog()
    with ProcessPoolExecutor(24) as pool:
        table = pd.DataFrame(list(pool.map(one, cat.to_dict("records"), chunksize=8)))
    table["reproduced"] = table.pos_err.lt(1e-3) & table.r_acc.gt(0.999)
    table.to_csv(vimu.PRIVATE / "12_resim_check.csv", index=False)
    print(table.groupby(["kind"]).agg(clips=("clip_id", "size"), motion=("motion", "sum"), reproduced=("reproduced", "sum"),
                                       r_acc=("r_acc", "median"), r_gyr=("r_gyr", "median")).round(5).to_string())
    print(table.groupby("task").reproduced.agg(["sum", "size"]).to_string())
