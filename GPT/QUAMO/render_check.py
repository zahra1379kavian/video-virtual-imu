"""Use the original AllTracker sway renders and analytic ankle-pivot reference."""

import json
from unittest.mock import patch

import numpy as np
import pandas as pd

# Importing smoke sets up the original study and sway script paths.
from smoke import ACC, GYRO, HERE, LUMBAR, ORI, WORK, m, tilt_inputs, variants
from plot_sway import draw
import controlled as c


def run(settings, gain, dest):
    rows = []
    example = None
    for folder, mm, hz in c.CASES:
        scene = json.loads((folder / "scene.json").read_text())
        assert (mm, hz) == (scene["mm"], scene["hz"])
        with np.load(folder / "simulation/kinematics.npz") as data:
            t = data["times"]
            mesh = float(data["mesh_height"])
            body = {
                ORI: data[LUMBAR + "_orientation"],
                ACC: data[LUMBAR + "_acceleration"],
            }
        meta = dict(
            clip=folder,
            clip_id=folder.name,
            task="sway",
            mesh_height_m=mesh,
            height_m=scene["height"],
        )
        _, kin = m.fusion.body(meta)
        with np.load(WORK / "tracks" / (folder.name + ".npz")) as bg:
            span = np.nanmedian(np.ptp(bg["xy"][:, :, 1], axis=1))
        frames = pd.DataFrame(
            [vars(c.row(folder)) | dict(height_m=scene["height"], height_px=span)]
        )
        with patch.object(m, "TRACKING", WORK / "alltracker"):
            part = m.displacement(meta, dict(video_t=t, fs=128), kin, WORK, frames)[
                LUMBAR
            ]
        keep = (t >= 2) & (t < c.SECONDS - 2)
        assert part[1][keep].all()
        _, force, _, gyro = c.truth(t[keep], mm, hz, scene["lever"])
        signals = dict(tilt_inputs(t, body, part, gain))
        signals.update(
            {name: v for name, _, v in variants(t, signals["Unit"], settings)}
        )
        if mm == 5 and hz == 1:
            example = (
                t[keep],
                gyro[:, 0],
                signals["Unit"][GYRO][keep, 0],
                signals["Offline+A"][GYRO][keep, 0],
            )
        for name, values in signals.items():
            rate = values[GYRO][keep]
            ratio = np.nan
            if mm:
                estimated = c.fit(t[keep], rate[:, 0], hz)[0]
                reference = c.fit(t[keep], gyro[:, 0], hz)[0]
                ratio = estimated / reference
            rows.append(
                dict(
                    mm=mm,
                    hz=hz,
                    method=name,
                    drive_ratio=ratio,
                    gyro=np.degrees(c.rms(rate - gyro)),
                    force=c.rms(c.centered(values[ACC][keep] - force)),
                )
            )

    results = pd.DataFrame(rows)
    # Validate the loader and unit conventions against saved benchmark scores.
    saved = pd.read_json(WORK / "controlled.json").replace(
        {"method": {"Inverted": "Reversed"}}
    )
    joined = results.merge(saved, on=["mm", "hz", "method"], validate="one_to_one")
    assert len(joined) == 2 * len(c.CASES)
    np.testing.assert_allclose(joined.gyro_x, joined.gyro_y, atol=1e-9, rtol=0)
    np.testing.assert_allclose(joined.force, joined.acc, atol=1e-9, rtol=0)
    results.to_csv(dest / "rendered.csv", index=False)
    draw(results, example, dest)
    moving = results[results.mm > 0]
    print("Moving renders, median errors")
    print(moving.groupby("method")[["gyro", "force"]].median().round(6))
    print("Stationary render")
    print(results[results.mm == 0].set_index("method")[["gyro", "force"]].round(6))
    print("Median ratio of estimated to true gyro amplitude at the drive frequency")
    print(
        moving.pivot_table(
            index="hz", columns="method", values="drive_ratio", aggfunc="median"
        )
        .round(4)
        .to_string()
    )


if __name__ == "__main__":
    dest = HERE / "results"
    grid = pd.read_csv(dest / "development.csv")
    settings = (
        grid[(grid.task == "sway") & grid.selected].set_index("method").hz.to_dict()
    )
    gain = (
        pd.read_csv(WORK / "standing/gains.csv", dtype={"sensor": str})
        .set_index("sensor")
        .loc[LUMBAR, "tilt"]
    )
    run(settings, gain, dest)
