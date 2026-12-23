"""Pre-inference checks on camera coverage and image scale. No tracker is run."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from standing_calibration import f

from geometry import fundamental, sampson
from observations import STUDY, edges, m, rigs

sys.path.insert(0, str(STUDY.parent / "sway_analysis"))
from conditions import AMPS, DIST, WORK, F, W

OUT = Path(__file__).resolve().parent / "results"


def heels(file, grid):
    """Sample the cached left and right heel keypoints on the study clock."""
    with np.load(file) as data:
        t = data["times"]
        i = np.searchsorted(t, grid).clip(1, len(t) - 1)
        i -= abs(t[i - 1] - grid) < abs(t[i] - grid)
        points = data["xy"][i][:, [19, 22]].astype(float)
        points[abs(t[i] - grid) > 0.51 / float(data["fps"])] = np.nan
    return points


def walking():
    clips = f.catalog().query("task=='walk' and cohort=='evaluation'")
    rows = []
    for row in clips.to_dict("records"):
        root, views = m.cameras(row)
        pairs = list(edges(row, views.camera))
        if not pairs:
            continue
        assert len(pairs) == 1, "This inventory assumes one direct pair per walk."
        pair = pairs[0]
        a, b = pair["a"], pair["b"]
        cams = rigs()[row["subject"]]["cameras"]
        matrix = fundamental(cams[a]["K"], cams[b]["K"], np.asarray(pair["matrix"]))
        views = views.set_index("camera").loc[[a, b]]
        grid = np.arange(row["paired_start_s"], row["paired_end_s"], 1 / 30)
        view_a, view_b = [
            heels(root / "tracks" / (v + ".npz"), grid) for v in views.view_id
        ]
        errors = np.sqrt(sampson(matrix, view_a, view_b)[0])
        paired = np.isfinite(errors)

        # Either heel must be the same one continuously. Do not bridge gaps.
        def duration(mask):
            sl = m.p.longest(mask)
            return (sl.stop - sl.start) / 30

        rows.append(
            {
                "subject": row["subject"],
                "clock_bound_s": views.clock_uncertainty_s.max(),
                "one_heel_s": max(duration(side) for side in paired.T),
                "both_heels_s": duration(paired.all(axis=1)),
                "median_residual_px": np.nanmedian(errors) if paired.any() else np.nan,
            }
        )
    valid = pd.DataFrame(rows)

    def count(label, frame):
        return {
            "criterion": label,
            "clips": len(frame),
            "people": frame.subject.nunique(),
        }

    stats = [count("all walks", clips), count("accepted camera pair", valid)]
    for col in ["one_heel_s", "both_heels_s"]:
        for seconds in [1, 2]:
            stats.append(count(f"{col} >= {seconds}", valid[valid[col] >= seconds]))
    print("Medians across paired clips")
    print(valid.median(numeric_only=True).to_string())
    return pd.DataFrame(stats)


def projected_sway():
    """Ideal pinhole cameras at equal radius, each aimed at the neutral lumbar site."""
    scene = json.loads((WORK / "a1_f0.5/scene.json").read_text())
    radius = DIST - scene["lumbar_z"]
    lever = scene["lever"]
    data = []
    for mm in AMPS:
        x = np.array([-1, 1]) * mm / 1000
        drop = lever - np.sqrt(lever**2 - x**2)
        for angle in [-45, 0, 45]:
            theta = np.deg2rad(angle)
            z = radius - x * np.sin(theta)
            offsets = F * np.column_stack((x * np.cos(theta), drop)) / z[:, None]
            peak = np.linalg.norm(offsets, axis=1).max()
            data.append(
                {
                    "mm": mm,
                    "angle_deg": angle,
                    "peak_px_960": peak,
                    "peak_px_512": peak * 512 / W,
                }
            )
    return pd.DataFrame(data)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for name, table in [
        ("walking_coverage", walking()),
        ("sway_projection", projected_sway()),
    ]:
        print(table.to_string(index=False))
        table.to_csv(OUT / (name + ".csv"), index=False)
