"""Experiment 02. Is the axis mismatch between virtual and worn sensors a fixed mounting rotation?

H2: each virtual sensor's nominal frame differs from the worn sensor's frame by a rotation that is
    the same for every person (sensors are strapped on by protocol), so one rotation per site, fitted
    on other people, should recover most of what the report's per-clip rotation recovers.

For every clip and site we store the 3x3 cross-moment between the body signal and the worn signal
(0.1-6 Hz). Summing those over training people and taking the nearest proper rotation gives the
site's mount rotation. Scored on held-out people in a fixed frame (no fitting to the test clip).

Variants
  nominal        the pipeline's nominal placement, no rotation
  site           one rotation per site from other people (accelerometer and gyroscope pooled)
  site_task      one rotation per site and task from other people
  person         leave-one-clip-out within the same person (needs that person's worn data: upper bound
                 for a per-person calibration recording)
  clip           the report's cross-half rotation on the same clip (upper bound, uses the test clip)
"""
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

import splits
import vimu

OUT = Path(os.environ["CLAUDE_TRY"]) / "tables/02_mount"


def moments(row):
    clip = vimu.load(row["clip_id"])
    fs = float(clip["fs"])
    out = {}
    for signal in ("acc", "gyr"):
        for i in range(15):
            sl, x, y = vimu.paired(clip, "body", i, signal)
            if sl.stop - sl.start < vimu.MIN_SECONDS * fs:
                continue
            a, b = vimu.band(x[sl], fs, 0.1, 6), vimu.band(y[sl], fs, 0.1, 6)
            m = len(b) // 2
            halves = [slice(0, m), slice(m, len(b))]
            clipwise = np.empty_like(a)
            for train, test in (halves, halves[::-1]):
                clipwise[test] = a[test] @ vimu.rotation(a[train], b[train])
            out[(signal, i)] = dict(xy=a.T @ b, xx=float(np.sum(a * a)), yy=float(np.sum(b * b)),
                                    clip_xy=float(np.sum(clipwise * b)), n=len(b))
    return row["clip_id"], out


def nearest_rotation(m):
    left, _, right = np.linalg.svd(m)
    left[:, -1] *= np.sign(np.linalg.det(left @ right))
    return left @ right


def r_with(rot, item):
    return float(np.sum(rot * item["xy"]) / np.sqrt(item["xx"] * item["yy"]))


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    cat = vimu.catalog()
    split = splits.people()
    cat["role"] = cat.subject.map(lambda s: splits.role(s, split))
    cache = vimu.PRIVATE / "02_mount_moments.pkl"
    if cache.exists():
        data = pd.read_pickle(cache)
    else:
        with ProcessPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 16) as pool:
            data = dict(pool.map(moments, cat.to_dict("records"), chunksize=8))
        pd.to_pickle(data, cache)
    info = cat.set_index("clip_id")

    def fit(clips, site, task=None):
        """Pooled rotation: each clip's moment is divided by its own energies so no clip or signal dominates."""
        total = np.zeros((3, 3))
        for cid in clips:
            if task is not None and info.task[cid] != task:
                continue
            for signal in ("acc", "gyr"):
                item = data[cid].get((signal, site))
                if item is not None:
                    total += item["xy"] / np.sqrt(item["xx"] * item["yy"])
        return nearest_rotation(total) if np.abs(total).sum() > 0 else np.eye(3)

    rows, rotations = [], {}
    use = cat[cat.role.isin(["explore", "development"])]
    for fold, (train_people, test_people) in enumerate(splits.folds(split["explore"])):
        train = use[use.subject.isin(train_people) | use.role.eq("development")].clip_id.tolist()
        test = use[use.subject.isin(test_people)]
        for site in range(15):
            r_site = fit(train, site)
            r_task = {task: fit(train, site, task) for task in vimu.TASKS}
            rotations[(fold, site)] = r_site
            for row in test.itertuples():
                others = [c for c in use[use.subject.eq(row.subject)].clip_id if c != row.clip_id]
                r_person = fit(others, site) if others else np.eye(3)
                for signal in ("acc", "gyr"):
                    item = data[row.clip_id].get((signal, site))
                    if item is None:
                        continue
                    rows.append(dict(clip_id=row.clip_id, subject=row.subject, task=row.task, site=vimu.NAMES[site], signal=signal,
                                     nominal=r_with(np.eye(3), item), site_rot=r_with(r_site, item), site_task=r_with(r_task[row.task], item),
                                     person=r_with(r_person, item), clip=item["clip_xy"] / np.sqrt(item["xx"] * item["yy"])))
    table = pd.DataFrame(rows)
    table.to_pickle(vimu.PRIVATE / "02_mount_scores.pkl")
    values = ["nominal", "site_rot", "site_task", "person", "clip"]
    by_site = vimu.by_person(table, values, ["task", "signal", "site"])
    by_site.round(4).to_csv(OUT / "mount_r_by_site.csv", index=False)
    table["group"] = table.site.map(dict(zip(vimu.NAMES, vimu.GROUP)))
    summary = vimu.by_person(table, values, ["signal", "task", "group"])
    summary.round(4).to_csv(OUT / "mount_r_by_group.csv", index=False)
    pd.set_option("display.width", 250)
    print(summary.round(2).to_string())
    # how far is the fitted mount from the nominal one, and how stable is it across folds?
    angle = lambda r: np.degrees(np.arccos(np.clip((np.trace(r) - 1) / 2, -1, 1)))
    stab = []
    for site in range(15):
        rots = [rotations[(f, site)] for f in range(splits.FOLDS)]
        stab.append(dict(site=vimu.NAMES[site], angle_from_nominal_deg=np.mean([angle(r) for r in rots]),
                         spread_between_folds_deg=np.max([angle(rots[0].T @ r) for r in rots[1:]])))
    stab = pd.DataFrame(stab)
    stab.round(1).to_csv(OUT / "mount_rotation_stability.csv", index=False)
    print(stab.round(1).to_string())
    # person-to-person spread: rotation fitted on each person alone against the pooled one
    spread = []
    pooled = {site: fit(use.clip_id.tolist(), site) for site in range(15)}
    for subject, group in use.groupby("subject"):
        for site in range(15):
            spread.append(dict(subject=subject, site=vimu.NAMES[site], deg=angle(pooled[site].T @ fit(group.clip_id.tolist(), site))))
    spread = pd.DataFrame(spread).groupby("site").deg.describe()[["50%", "75%", "max"]].reindex(vimu.NAMES)
    spread.round(1).to_csv(OUT / "mount_rotation_person_spread.csv")
    print(spread.round(1).to_string())
