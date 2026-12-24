"""Step 1c. Which part of the accelerometer is wrong: gravity seen through a wrong orientation,
or the translational acceleration obtained by differentiating position twice?

specific force = R^T (linear acceleration - g).  With the orientation of each sensor we split both the
worn and the virtual accelerometer into a gravity part (R^T * up * 9.81) and the remainder (translation).
Two hybrids then swap in one worn component at a time:
    worn gravity + virtual translation   = what a perfect orientation would give
    virtual gravity + worn translation   = what a perfect position track would give
The worn orientation is the vendor's fused estimate, so this is a diagnostic, not a ground truth.
"""
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

import vimu

OUT = Path(os.environ["CLAUDE_TRY"]) / "tables/01_root_cause"
UP = np.array([0.0, 0.0, 9.80665])


def gravity(quat):
    return Rotation.from_quat(quat[:, [1, 2, 3, 0]]).inv().apply(UP)


def one(row):
    clip = vimu.load(row["clip_id"])
    fs = float(clip["fs"])
    rows = []
    for i, name in enumerate(vimu.NAMES):
        ar, av, qr, qv = clip["real_acc"][i], clip["body_acc"][i], clip["real_quat"][i], clip["body_quat"][i]
        ok = clip["real_valid"][i] & clip["body_valid"][i]
        for item in (ar, av, qr, qv):
            ok &= np.isfinite(item).all(1)
        ok &= (np.linalg.norm(np.nan_to_num(qr), axis=1) > 0.5)
        sl = vimu.longest(ok)
        if sl.stop - sl.start < vimu.MIN_SECONDS * fs:
            continue
        gr, gv = gravity(qr[sl]), gravity(qv[sl])
        parts = dict(acc_r=ar[sl], acc_v=av[sl], grav_r=gr, grav_v=gv, lin_r=ar[sl] - gr, lin_v=av[sl] - gv)
        for label, (lo, hi) in vimu.BANDS.items():
            f = {k: vimu.band(v, fs, lo, hi) for k, v in parts.items()}
            middle = len(f["acc_r"]) // 2
            halves = [slice(0, middle), slice(middle, len(f["acc_r"]))]
            rot = {}
            for train, test in (halves, halves[::-1]):
                q = vimu.rotation(f["acc_v"][train], f["acc_r"][train])
                for key in ("acc_v", "grav_v", "lin_v"):
                    rot.setdefault(key, np.empty_like(f[key]))[test] = f[key][test] @ q
            energy = np.mean(f["acc_r"] ** 2)
            item = dict(site=name, band=label,
                        share_gravity=np.mean(f["grav_r"] ** 2) / energy, share_translation=np.mean(f["lin_r"] ** 2) / energy)
            for tag, x, y in (("full", rot["acc_v"], f["acc_r"]), ("gravity", rot["grav_v"], f["grav_r"]),
                              ("translation", rot["lin_v"], f["lin_r"]),
                              ("perfect_orientation", f["grav_r"] + rot["lin_v"], f["acc_r"]),
                              ("perfect_translation", rot["grav_v"] + f["lin_r"], f["acc_r"])):
                s = vimu.scores(x, y)
                item.update({f"r_{tag}": s["r"], f"ratio_{tag}": s["ratio"], f"nrmse_{tag}": s["rmse"] / np.sqrt(energy)})
            rows.append(item)
    return pd.DataFrame(rows).assign(clip_id=row["clip_id"], subject=row["subject"], task=row["task"], cohort=row["cohort"])


if __name__ == "__main__":
    cat = vimu.catalog("evaluation")
    with ProcessPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 16) as pool:
        table = pd.concat([t for t in pool.map(one, cat.to_dict("records"), chunksize=8) if len(t)], ignore_index=True)
    table["group"] = table.site.map(dict(zip(vimu.NAMES, vimu.GROUP)))
    table.to_pickle(vimu.PRIVATE / "01c_gravity_translation.pkl")
    values = [c for c in table.columns if c.startswith(("share_", "r_", "ratio_", "nrmse_"))]
    vimu.by_person(table, values, ["task", "band", "site"]).round(4).to_csv(OUT / "c_gravity_translation_by_site.csv", index=False)
    summary = vimu.by_person(table, values, ["task", "band", "group"]).round(4)
    summary.to_csv(OUT / "c_gravity_translation_by_group.csv", index=False)
    pd.set_option("display.width", 260)
    cols = ["share_gravity", "share_translation", "r_full", "r_gravity", "r_translation", "ratio_gravity", "ratio_translation",
            "r_perfect_orientation", "r_perfect_translation", "nrmse_full", "nrmse_perfect_orientation", "nrmse_perfect_translation"]
    for band in ("full", "slow", "mid", "high"):
        print(f"\n=== band {band}")
        print(summary[summary.band.eq(band)].set_index(["task", "group"])[cols].round(2).to_string())
