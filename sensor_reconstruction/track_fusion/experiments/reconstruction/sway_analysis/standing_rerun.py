"""Add fixed-pose tracks to the project's matched standing calibration."""

from paths import WORK
import standing_calibration as s
from standing_calibration import m, f, ACC, LUMBAR, np, pd, Path, TemporaryDirectory
from concurrent.futures import ProcessPoolExecutor
from scipy.signal import welch
from scipy.spatial.transform import Rotation

saved = s.OUT
s.OUT = WORK / "standing"
s.METHODS[2:2] = ["frozen", "frozen_scaled"]


def fixed_pose(base, kin, views, grid, name):
    # Same static pose, solver and IMU synthesis as reconstruct_virtual_imus.clip_paths.
    still = {
        k: v
        if k in ("times", "joints")
        else np.broadcast_to(np.median(v, axis=0), v.shape).copy()
        for k, v in kin.items()
    }
    static = m.p.replace(
        base,
        {
            site: m.p.standing_values(
                base["sensors"][site]["values"],
                None,
                1.0,
                np.diff(base["video_t"]),
                1.0,
                foot=True,
            )
            for site in m.SITES
        },
    )
    corr, bones, _, _ = m.fusion.solve(
        views, still, grid, "alltracker", name, "fine", m.fusion.settings()
    )
    return m.p.replace(
        static, m.fusion.reconstruct(static, still, grid, corr, bones)
    ), corr


def spectra(real, base, kin, grid, corr, points, views):
    t, fs = real["video_t"], real["fs"]
    x = real["sensors"][LUMBAR]["values"]
    a, q = x[ACC], x["Orientation"]
    ok = points[LUMBAR][1] & np.isfinite(a).all(1) & np.isfinite(q).all(1)
    for trial in (base, real):
        ok &= trial["valid"] & trial["sensors"][LUMBAR]["valid"]
    i = m.p.INDEX[LUMBAR]
    visible = np.logical_or.reduce([v["packs"]["alltracker"][1][:, i] for v in views])
    ok &= np.interp(t, grid, visible, left=0, right=0) > 0.99
    sl = m.p.longest(ok)
    # Orientation and acceleration are both in anatomical axes. World z is up.
    world = Rotation.from_quat(q[sl][:, [1, 2, 3, 0]]).apply(a[sl])
    assert abs(np.mean(world[:, 2]) - 9.80665) < 0.5
    values = [
        m.p.interp(t[sl], kin["times"], kin[LUMBAR + "_position"][:, :2]),
        m.p.interp(t[sl], grid, corr[:, i, :2]),
        points[LUMBAR][2][sl],
        world[:, :2],
    ]
    # Keep ten-second segments, same support, units, and frequencies for every source.
    if len(world) < round(10 * fs):
        return None
    hz, power = welch(
        np.stack(values, axis=1),
        fs=fs,
        axis=0,
        nperseg=round(10 * fs),
        window="hann",
        detrend="linear",
    )
    idx = (hz > 0.15) & (hz < 2.05)
    power = power[idx].sum(-1) * 1e6
    power[:, -1] /= (2 * np.pi * hz[idx]) ** 4
    return np.column_stack((hz[idx], power))


def process(job):
    row, gains = job
    name = row["clip_id"]
    dest = s.OUT / (name + ".pkl")
    if dest.exists():
        return m.p.read(dest)
    real, base, routed = f.unpack(row)
    raw, kin = m.fusion.body(row)
    root, frames = m.cameras(row)
    t = base["video_t"]
    grid = np.arange(t[0], t[-1] + 1e-7, 1 / 30)
    views = m.fusion.observations(
        row, raw, kin, grid, frames, root, m.TRACKING, ("alltracker",)
    )
    frozen, corr = fixed_pose(base, kin, views, grid, name)
    old = m.p.read(m.OUT / "work" / (name + ".pkl"))[0]["frozen"]
    for site in m.SITES:
        np.testing.assert_allclose(
            frozen["sensors"][site]["values"][ACC], old[site][ACC], atol=1e-7
        )
    points = m.displacement(row, base, kin, root, frames)
    if gains is None:
        assert row["cohort"] == "development"
        rows = []
        for site, (_, mask, _) in points.items():
            x, y = frozen["sensors"][site], real["sensors"][site]
            sl = m.p.longest(
                mask & base["valid"] & real["valid"] & x["valid"] & y["valid"]
            )
            if sl.stop - sl.start < 4 * base["fs"]:
                continue
            pred, measured = [
                m.p.rms(m.p.band(z["values"][ACC][sl], base["fs"], 0.1, 1.0))
                for z in (x, y)
            ]
            if pred > 1e-7:
                rows.append(
                    dict(
                        subject=row["subject"],
                        sensor=site,
                        clip_id=name,
                        ratio=measured / pred,
                    )
                )
        return rows
    assert row["cohort"] == "evaluation"
    trials = dict(
        worn=real,
        body=base,
        body_scaled=s.scale_body(base, gains.body_scaled),
        frozen=frozen,
        frozen_scaled=s.scale_body(frozen, gains.frozen_scaled),
    )
    for key, parts in [("body_tilt", f.body_lean(row, base)), ("tilt", points)]:
        trials[key + "_unit"] = m.tilt_values(base, parts, {})
        trials[key] = m.tilt_values(base, parts, m.gain_map(gains, key + "_"))
    trials["routed"] = routed
    meta = {key: row[key] for key in m.p.CLIP_KEYS}
    tables = []
    for key, trial in trials.items():
        with TemporaryDirectory() as tmp:
            features, _ = m.movement_features(trial, row, Path(tmp))
        tables.append(m.p.feature_rows(features, meta, key))
    wide = pd.concat(tables).pivot(
        index=["subject", "clip_id", *s.KEY], columns="method", values="value"
    )
    metrics = s.lumbar_metrics(trials, meta)
    spec = spectra(real, base, kin, grid, corr, points, views)
    result = wide.reset_index(), metrics, spec
    m.p.dump(dest, result)
    return result


def main():
    s.OUT.mkdir(parents=True, exist_ok=True)
    cat = f.catalog().query("task=='sway'")
    dev, test = [cat[cat.cohort == k] for k in ("development", "evaluation")]
    assert (
        dev.subject.nunique() == 5
        and len(test) == 69
        and not set(dev.subject) & set(test.subject)
    )
    with ProcessPoolExecutor(6) as pool:
        jobs = dev.to_dict("records")
        rows = pd.DataFrame(
            [
                r
                for group in pool.map(process, [(row, None) for row in jobs])
                for r in group
            ]
        )
        gains = s.calibrate(jobs)
        gains["frozen_scaled"] = (
            rows.groupby(["subject", "sensor"])
            .ratio.median()
            .groupby("sensor")
            .median()
            .clip(lower=0.15)
        )
        assert gains.notna().all().all()
        print(rows[rows.sensor == LUMBAR], gains.loc[LUMBAR], flush=True)
        gains.to_csv(s.OUT / "gains.csv")
        frames, metrics, psd = [], [], []
        for j, (frame, ms, spec) in enumerate(
            pool.map(process, [(r, gains) for r in test.to_dict("records")]), 1
        ):
            frames.append(frame)
            metrics.extend(ms)
            if spec is not None:
                psd.append((ms[0]["subject"], ms[0]["condition"], spec))
            if j % 10 == 0 or j == len(test):
                print(j, "evaluated,", len(psd), "spectra", flush=True)
    m.p.dump(s.OUT / "spectra.pkl", psd)
    s.summarize(pd.concat(frames), pd.DataFrame(metrics))
    old, new = [
        pd.read_csv(path / "standing_calibration.csv", index_col=0)
        for path in (saved, s.OUT)
    ]
    np.testing.assert_allclose(new.loc[old.index], old, atol=1e-7)
    np.testing.assert_allclose(
        new.loc["frozen", "waveform_r"],
        new.loc["frozen_scaled", "waveform_r"],
        atol=1e-7,
    )


if __name__ == "__main__":
    main()
