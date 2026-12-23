"""Check changes to gait estimates while keeping the original straight strides."""

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from smoke import ACC, HERE, compare_pilot, cv2, f, imu, m, predict, summarize_gait


def score(row):
    base = m.p.original(row)
    routed = m.p.load_paired_clip(row, row["virtual_imu"])
    estimates, _ = predict(row, base, 3.0)
    video = routed | {"sensors": {
        s: v | {"attrs": v["attrs"] | m.virtual_mount(s)}
        for s, v in routed["sensors"].items()
    }}
    phase = compare_pilot.extract(video)
    strides, _ = imu.foot_strides(video, phase)
    saved, _ = m.p.read(m.OUT / "clips" / (row["clip_id"] + ".pkl"))
    rows = []
    for side, sid in imu.FOOT_SENSORS.items():
        meta = dict(subject=row["subject"], clip_id=row["clip_id"], side=side)
        values = video["sensors"][sid]["values"]
        j = m.SITES.index(sid)
        np.testing.assert_array_equal(values[ACC], estimates["current"][:, j])
        targets = {}
        for method in ("worn", "routed"):
            targets[method] = {
                key: float(saved.loc[
                    (saved.method == method) & (saved.side == side)
                    & (saved.feature == key) & (saved.measure == "mean"), "value"
                ].item()) for key in ("gait_speed", "stride_length")
            }
        rows.append(meta | dict(method="worn") | targets["worn"])
        kept = [s for s in strides if s["straight"] and s["side"] == side]
        if not kept:
            assert np.isnan(targets["routed"]["stride_length"])
            continue
        segments = imu.usable_segments(video, [sid], ["Accelerometer", "Gyroscope", "Orientation"])
        for name in ("current", "ray", "xyz", "travel", "root_ray", "root_xyz"):
            linear = np.full_like(values[ACC], np.nan)
            for start, end in segments:
                acc = imu.lowpass(estimates[name][start:end, j], video["fs"], 20)
                linear[start:end] = imu.world_acceleration(acc, values["Orientation"][start:end])
            lengths, speeds = [], []
            for stride in kept:
                window = slice(stride["start_index"], stride["end_index"] + 1)
                displacement, _, _ = imu.integrate_stride(video["t"][window], linear[window])
                length = np.linalg.norm(displacement[-1, :2])
                lengths.append(length)
                speeds.append(length / stride["duration_s"])
            result = dict(gait_speed=np.mean(speeds), stride_length=np.mean(lengths))
            if name == "current":
                for key in result:
                    np.testing.assert_allclose(result[key], targets["routed"][key], rtol=0, atol=1e-8)
            rows.append(meta | dict(method=name) | result)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    walks = f.catalog().query("cohort == 'evaluation' and task == 'walk'")
    data = []
    with ProcessPoolExecutor(args.workers) as pool:
        for i, batch in enumerate(pool.map(score, walks.to_dict("records")), 1):
            data.extend(batch)
            if i % 100 == 0 or i == len(walks):
                print(f"Checked {i}/{len(walks)} walks")
    table = summarize_gait(pd.DataFrame(data))
    if not (table.common_feet == table.paired_feet).all():
        raise ValueError("Expected identical support for the fixed strides")
    print(table.to_string(index=False))
    table.to_csv(HERE / "fixed_strides.csv", index=False, float_format="%.10g")


if __name__ == "__main__":
    main()
