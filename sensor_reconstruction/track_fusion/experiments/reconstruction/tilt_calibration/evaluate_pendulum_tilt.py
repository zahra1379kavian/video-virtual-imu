"""Stage 8, part 1: push the measured camera noise through the route that made each estimate.

Corrected 8 December 2026. In ../method1/stage8 the noisy copies were built with the Stage 7 physics (bone
rotation and the second derivative of position noise up to 4 Hz, on all 15 sensors) and added to a signal
that a different route had made. The copies were therefore not centred on the estimate: in standing the
estimate lay below its own 90 % interval in 58 % of cases, and many walking and TUG copies gave no feature.

Now each noisy copy is made by the same route as the estimate:
- Standing (Stage 2 route): noise with the measured per-band power is added to the joined track signal, the
  same noise removal is applied again, and the same tilt-to-sensor step and gain follow.
- Walking, chair rise, turn, TUG (Stage 9 routes): the route's last step is rebuilt from its cached inputs
  (checked: with zero noise it returns the stored estimate). Noise enters where the tracks enter that route,
  as acceleration of the trunk sites, with the position noise measured in Stage 7 and the route's own filter.
Part 2 (calibrate.py) turns the copies into intervals.
"""

import os, sys, hashlib, json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fusion_workflow import *
from functools import lru_cache
from collections import defaultdict
from motion import TRUNK, THIGHS
from simulate_track_imu import gravity
from walking_reconstruction.walking import walking_basis, sensor_parts, accelerations
from turns_and_chair_rises.experiment import prepared
from turns_and_chair_rises.reconstruct import fuse_posture, moving_swaps

DIR = STAGES[8]
DRAWS = 200
MOTION_BANDS = [(0.1, 0.5), (0.5, 1.0), (1.0, 2.0), (2.0, 4.0)]


def selected(row, ts):
    if row["task"] == "sway":
        return replace(ts["lk"], read(cache(2, row))["lk"])
    return ts["lk"]


@lru_cache(maxsize=1)
def noise_data():
    """Position noise of the joined tracks (metres, per axis) per clip, sensor and band, from Stage 7."""
    w = pd.read_csv(STAGES[7] / "weights.csv", dtype={"sensor": str})
    w = w[(w["mode"] == "join") & (w.tracker == "lk")]
    if "variant" in w:
        w = w[w.variant == "join_lk"]
    single = w.fine_noise if "fine_noise" in w else w.camera_noise
    # The route averages its cameras.
    w = w.assign(sd=single / np.sqrt(w.views.clip(lower=1))).merge(
        catalog()[["clip_id", "task", "cohort"]], on="clip_id"
    )
    prior = (
        w.query("cohort=='development'").groupby(["task", "sensor", "lo"]).sd.median()
    )
    return w.set_index(["clip_id", "sensor", "lo"]).sd, prior


def compact(trial, tmp):
    rows, _ = extract_features(trial, tmp)
    out = defaultdict(list)
    for r in rows:
        val = r["value"]
        if val is not None and np.isfinite(val):
            key = tuple(str(r[k]) if r.get(k) is not None else "" for k in FEATURE_KEYS)
            out[key].append(val)
    return {k: sum(v) / len(v) for k, v in out.items()}


def standing_route(row, base):
    """Stage 2 route for the LK tracks. Returns make(rng) -> the sensor values of one noisy copy."""
    main = read(cache(2, row))
    saved, _, extra = read(STAGES[2] / "inputs" / (row["clip_id"] + ".pkl"))
    t = base["video_t"]
    n = len(t)
    dt = np.diff(t)
    f = np.fft.rfftfreq(n, 1 / base["fs"])
    items = []
    for (sid, m), (lever, support, cleaned) in saved.items():
        if m != "lk":
            continue
        e = extra[sid, m]
        keep = np.ones(len(f))
        size = np.zeros(len(f))
        for k, (lo, hi) in enumerate(BINS):
            mask = (f >= lo) & (f < hi)
            keep[mask] = np.sqrt(1 - e["removed"][k])
            # Complex amplitude that gives this band the measured noise power (both directions together).
            size[mask] = n * np.sqrt(e["noise_power"][k] / (8 * max(mask.sum(), 1)))
        items.append(
            (
                sid,
                lever,
                support,
                np.fft.rfft(cleaned, axis=0),
                keep,
                size,
                main["gains"].get(("lk", sid), 1.0),
            )
        )

    def make(rng):
        changes = {}
        for sid, lever, support, spectrum, keep, size, gain in items:
            orig = base["sensors"][sid]["values"]
            noise = (
                rng.standard_normal((len(f), 2)) + 1j * rng.standard_normal((len(f), 2))
            ) * size[:, None]
            # The cleaned signal stands in for the truth: add camera noise, then remove the noise power as Stage 2 does.
            signal = np.fft.irfft((spectrum + noise) * keep[:, None], n=n, axis=0)
            new = standing_values(orig, signal, lever, dt, gain)
            changes[sid] = {
                k: np.where(support[:, None], v, orig[k]).astype("float32")
                for k, v in new.items()
            }
        return changes

    return make


def moving_route(row, base):
    """Last step of the Stage 9 LK export, rebuilt from its cached inputs.

    Returns make(noise) -> sensor values, the sites where tracks enter, and the route's filter on track
    acceleration. noise maps a site to a world acceleration (samples x 3); None rebuilds the stored estimate.
    """
    task = row["task"]
    held = row["subject"] if row["cohort"] == "development" else "evaluation"
    if task == "walk":
        gains = json.loads((EXT / "stage_3/results/settings.json").read_text())[
            "folds"
        ][held]["gains"]["control"]
        axes = walking_basis(base)
        with np.load(
            EXT / "stage_3/results/prepared" / (row["clip_id"] + ".npz")
        ) as data:
            corr = {
                s: [
                    data[f"lk_{s}_{key}"]
                    for key in ["world", "acceleration", "observed"]
                ]
                for s in TRUNK
            }

        def make(noise):
            c = {
                s: [w, a + noise[s] * o[:, None] if noise else a, o]
                for s, (w, a, o) in corr.items()
            }
            return accelerations(sensor_parts(base, axes, c), "tracks", gains)

        return make, list(TRUNK), lambda f: ((f >= 0.55) & (f <= 3.6)).astype(float)
    data, diag, _ = prepared(row)
    if task == "sit_to_stand":
        best = diag["posture_route"]
        sites = [s for s in TRUNK + THIGHS if s in data["lk"]]
        turn = {s: gravity(base["sensors"][s]["values"])[0] for s in sites}

        def make(noise):
            changes = dict(data["lk"])
            if noise:
                for s in sites:
                    changes[s] = changes[s] | dict(
                        Accelerometer=changes[s]["Accelerometer"]
                        + turn[s].inv().apply(noise[s])
                    )
            return (
                fuse_posture(base, changes, data[best])
                if best != "baseline"
                else changes
            )

        return make, sites, lambda f: ((f >= 1.0) & (f <= 3.0)).astype(float)
    name = "lk_mid" if task == "turn_360" else "lk_ordered"

    def make(noise):
        d = dict(data)
        if noise:
            for s in TRUNK:
                observed, velocity, good = data[("lk", s)]
                d[("lk", s)] = (observed + noise[s] * good[:, None], velocity, good)
        return moving_swaps(base, d)[name]

    # These routes smooth the track speed with a 0.16 s Gaussian before taking the acceleration.
    return make, list(TRUNK), lambda f: np.exp(-((2 * np.pi * f * 0.16) ** 2) / 2)


def simulation(row):
    target = cache(8, row)
    if target.is_file():
        return
    rng = np.random.default_rng(
        int.from_bytes(hashlib.sha256(row["clip_id"].encode()).digest()[:8], "big")
    )
    ts = trials(row)
    base = ts["baseline"]
    trial = selected(row, ts)
    imputed = []
    mismatch = 0.0
    if row["task"] == "sway":
        draw = standing_route(row, base)
    else:
        make, sites, shape = moving_route(row, base)
        rebuilt = make(None)
        # The rebuilt route must return the stored estimate before any noise is pushed through it.
        mismatch = max(
            float(
                np.nanmax(
                    abs(
                        rebuilt[s]["Accelerometer"]
                        - trial["sensors"][s]["values"]["Accelerometer"]
                    )
                )
            )
            for s in sites
        )
        assert mismatch < 1e-3, (row["clip_id"], mismatch)
        direct, prior = noise_data()
        sigma = {}
        for s in sites:
            sigma[s] = []
            for lo, _ in MOTION_BANDS:
                v = direct.get((row["clip_id"], s, lo), np.nan)
                if not np.isfinite(v):
                    v = prior.get((row["task"], s, lo), np.nan)
                    imputed.append((s, lo))
                sigma[s].append(v)
            # A missing noise level is taken from the development videos, never from the target person's worn IMU.
            assert np.isfinite(sigma[s]).all(), (row["clip_id"], s, sigma[s])
        n = len(base["video_t"])
        f = np.fft.rfftfreq(2 * n, 1 / base["fs"])
        to_acceleration = (2 * np.pi * f) ** 2 * shape(f)
        masks = [(f >= lo) & (f < hi) for lo, hi in MOTION_BANDS]

        def draw(rng):
            noise = {}
            for s in sites:
                raw = np.zeros((len(f), 3), complex)
                for k, mask in enumerate(masks):
                    if mask.any():
                        raw[mask] = (
                            (
                                rng.standard_normal((mask.sum(), 3))
                                + 1j * rng.standard_normal((mask.sum(), 3))
                            )
                            * sigma[s][k]
                            * n
                            / np.sqrt(mask.sum())
                        )
                noise[s] = np.fft.irfft(
                    raw * to_acceleration[:, None], n=2 * n, axis=0
                )[:n]
            return make(noise)

    rows = []
    failures = []
    with TemporaryDirectory() as tmp:
        path = Path(tmp)
        real = compact(ts["real"], path)
        point = compact(trial, path)
        for i in range(DRAWS):
            try:
                rows.append(compact(replace(trial, draw(rng)), path))
            except ValueError as exc:
                if (
                    "length of the input vector x must be greater than padlen"
                    not in str(exc)
                ):
                    raise
                failures.append(dict(clip_id=row["clip_id"], draw=i, reason=str(exc)))
                rows.append({})
    if failures:
        folder = DIR / "draw_errors"
        folder.mkdir(exist_ok=True)
        pd.DataFrame(failures).to_csv(folder / (row["clip_id"] + ".csv"), index=False)
    keys = sorted(set(real) | set(point) | set().union(*(x.keys() for x in rows)))
    draws = np.array([[r.get(k, np.nan) for k in keys] for r in rows])
    dump(target, (keys, real, point, draws, imputed, mismatch))


def main():
    tasks = sys.argv[1:]
    rows = [r for r in catalog().to_dict("records") if not tasks or r["task"] in tasks]
    if any(r["task"] != "sway" for r in rows):
        noise_data()
    with ProcessPoolExecutor(int(os.getenv("METHOD1_WORKERS", 20))) as pool:
        for i, _ in enumerate(pool.map(simulation, rows), 1):
            if i % 10 == 0 or i == len(rows):
                print(i, len(rows), flush=True)


if __name__ == "__main__":
    main()
