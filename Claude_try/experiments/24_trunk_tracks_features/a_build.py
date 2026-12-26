"""24a. Signal sets for the trunk-track feature test. Nothing here is fitted to worn sensors.

Question: if the fast, image-plane translation of the three trunk sensors (lumbar, sternum, forehead) is taken from
point tracks instead of the body model, do the literature-suggested (main) features move towards the worn sensors?

Unchanged in every set: orientation, the whole gyroscope, everything below 1 Hz, and the 12 limb sites, all from
the body model (GVHMR + WIMUSim). Tracks are the study's cached 30 Hz full-resolution Lucas-Kanade patch tracks
(lib/tat.py). Cross-over 1 Hz (chosen in experiment 13b on the exploration people).

Moving tasks (walking, TUG, 360-degree turn, sit-to-stand), trunk accelerometer above 1 Hz:
  t24_body   the body model as it is (baseline, written through the same path as the others)
  t24_ctrl   control: the part along the body camera's line of sight removed, no tracks used
  t24_cand   candidate: image-plane part from the body camera's tracks, line-of-sight part removed;
             where a track is missing the control is used
  t24_keep   variant A: image-plane part from the tracks, line-of-sight part kept from the body model
  t24_all    variant B: as the candidate, with every camera that has tracks

Standing (the 1 Hz split does not apply: the body model's slow drift is as large as the sway). Trunk accelerometer
from tracked displacement through the inverted pendulum of lib/sway.py (gravity and translation terms, no gain):
  t24_body, t24_ctrl   the body model
  t24_cand             Lucas-Kanade 30 Hz tracks, 0.1-6 Hz
  t24_all              Lucas-Kanade 30 Hz tracks, 0.1-2 Hz
  t24_keep             AllTracker 10 Hz tracks, 0.1-2 Hz (the tracker behind the report, same model, no fitted gain)

Output: private/pred/<set>/<clip_id>.npz with acc, gyr (15, T, 3), and private/t24_build.csv (one row per clip).
Run: source Claude_try/env.sh; $py Claude_try/experiments/24_trunk_tracks_features/a_build.py
"""
from concurrent.futures import ProcessPoolExecutor
import warnings

import numpy as np
import pandas as pd

import keypoints as kp
import sway
import tat
import vimu

warnings.filterwarnings("ignore")
TRUNK = [0, 1, 2]
SETS = ["t24_body", "t24_ctrl", "t24_cand", "t24_keep", "t24_all"]
CROSS = dict(crossover_hz=1.0)
STANDING = {"t24_cand": ("lk30", (0.1, 6.0)), "t24_all": ("lk30", (0.1, 2.0)), "t24_keep": ("at10", (0.1, 2.0))}


def with_trunk(clip, fast):
    """Body-model accelerometer with the trunk sites' translation above 1 Hz replaced by `fast` (T, 15, 3)."""
    world = clip["body_pos"].astype(float).transpose(1, 0, 2)
    T = len(world)
    body_hp = kp.highpass(world.reshape(T, -1), float(clip["fs"]), CROSS["crossover_hz"]).reshape(T, 15, 3)
    pos = clip["body_pos"].astype(float).copy()
    pos[TRUNK] = (world - body_hp + fast).transpose(1, 0, 2)[TRUNK]
    return tat.accelerometer(clip, pos)


def moving(clip, clip_id, note):
    body = clip["body_acc"].astype(float)
    out = {name: body for name in SETS}
    axes = tat.main_camera(clip, clip_id)
    if axes is None:
        note["status"] = "no camera fit"
        return out
    world = clip["body_pos"].astype(float).transpose(1, 0, 2)
    T = len(world)
    body_hp = kp.highpass(world.reshape(T, -1), float(clip["fs"]), CROSS["crossover_hz"]).reshape(T, 15, 3)
    plane = np.einsum("tki,tkj->tij", axes, axes)                          # projection onto the image plane
    ctrl_hp = np.einsum("tij,tsj->tsi", plane, body_hp)
    out["t24_ctrl"] = with_trunk(clip, ctrl_hp)
    out["t24_cand"] = out["t24_all"] = out["t24_ctrl"]
    note["status"] = "ok"
    for name, main in (("t24_cand", True), ("t24_all", False)):
        try:
            img = tat.fuse(clip, clip_id, CROSS, only_main=main, image_only=True)
        except Exception:
            note["status"] = "no tracks"
            continue
        w = np.clip(img["support"].T, 0, 1)[..., None]                     # (T, 15, 1)
        out[name] = with_trunk(clip, img["pos"].transpose(1, 0, 2) + (1 - w) * ctrl_hp)
        note["support_" + name] = float(np.mean(img["support"][TRUNK] > 0.5))
        note["views_" + name] = len(img["info"])
    try:
        keep = tat.fuse(clip, clip_id, CROSS, only_main=True, image_only=False)
        pos = clip["body_pos"].astype(float).copy()
        pos[TRUNK] = keep["pos"][TRUNK]
        out["t24_keep"] = tat.accelerometer(clip, pos)
    except Exception:
        pass
    return out


def standing(clip, row, note):
    body = clip["body_acc"].astype(float)
    out = {name: body for name in SETS}
    t = clip["video_t"].astype(float)
    note["status"] = "ok"
    for name, (tracker, band) in STANDING.items():
        try:
            disp, used = sway.displacement(row["clip_id"], row["height_m"], t, tracker, band, False)
            acc, _ = sway.pendulum(clip, disp, True)
        except Exception:
            note["status"] = "no tracks"
            continue
        new = body.copy()
        for i in TRUNK:
            ok = np.isfinite(acc[i]).all(1)
            new[i][ok] = acc[i][ok]
            note[f"support_{name}_{vimu.NAMES[i]}"] = float(ok.mean())
        note["views_" + name] = len(used)
        out[name] = new
    return out


def one(row):
    clip = vimu.load(row["clip_id"])
    note = dict(clip_id=row["clip_id"], subject=row["subject"], task=row["task"])
    out = standing(clip, row, note) if row["task"] == "sway" else moving(clip, row["clip_id"], note)
    gyr = clip["body_gyr"].astype(np.float32)
    for name, acc in out.items():
        if not np.isfinite(acc).all():
            acc, note["status"] = clip["body_acc"].astype(float), "not finite"
        folder = vimu.PRIVATE / "pred" / name
        np.savez(folder / f"{row['clip_id']}.npz", acc=acc.astype(np.float32), gyr=gyr)
    for name in SETS[1:]:
        note["changed_" + name] = float(np.abs(out[name] - out["t24_body"])[TRUNK].mean())
        note["limbs_changed_" + name] = float(np.abs(out[name] - out["t24_body"])[3:].max())
    return note


if __name__ == "__main__":
    for name in SETS:
        (vimu.PRIVATE / "pred" / name).mkdir(parents=True, exist_ok=True)
    rows = vimu.catalog().to_dict("records")
    with ProcessPoolExecutor(26) as pool:
        notes = pd.DataFrame(list(pool.map(one, rows, chunksize=8)))
    notes.to_csv(vimu.PRIVATE / "t24_build.csv", index=False)
    pd.set_option("display.width", 220)
    print(notes.groupby(["task", "status"]).size().unstack(fill_value=0).to_string())
    cols = [c for c in notes.columns if c.startswith(("support_", "views_", "changed_", "limbs_"))]
    print(notes.groupby("task")[cols].median().round(3).T.to_string())
