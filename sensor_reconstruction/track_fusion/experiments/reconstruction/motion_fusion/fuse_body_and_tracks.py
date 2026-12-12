"""Stage 7: join the 3D body (coarse) and the point tracks (fine) with weights from measured noise.

Corrected 8 December 2026. Changes from ../method1/stage7:
1. Units. The 3D body and the sensor positions are scaled to the person's measured height (as every other
   stage does). Before, corrections in mesh units were added to accelerations in metres.
2. Pixels to metres. One pixel-per-metre value per frame, and the image motion caused by the person coming
   closer is removed (the Stage 3 walking geometry, ../../extension/stage_3/walking.py). Before, one fixed
   value per camera was used for the whole clip, also when the person walked towards the camera.
3. Noise of the fine input. It has two parts: camera noise that does not depend on the movement (measured
   between two cameras), and the error of the pixel-to-metre scale, which grows with the movement. Before,
   only the first part was counted, and it was measured along the one direction two cameras share (mostly
   up-down), so every other disagreement between tracks and 3D body was blamed on the 3D body.
4. One camera. The camera noise comes from a pixel-noise level fitted on development clips with two
   cameras (video only). Before it came from background patches, which read about 100 times lower.
5. The join is the exact weighted solution with the 3D body as prior, and the test for two parallel cameras
   is made before the shared direction is normalised (it could never fail before).
6. Tilt. A sensor's tilt comes from how its patch moves against the neighbouring patch. That difference now
   gets its own noise and its own weight. Before, it was the difference of two corrections that were each
   weighted for position, so the tilt (which enters the accelerometer through gravity) was never weighed.
Points 3 and 6 are candidates. The development people decide whether each is used (see development()).

What this stage does NOT test: the plan's shared body state (one angle and one position per body part,
fitted to all patches at once). Here each sensor's position, and its tilt against one neighbour, is
corrected on its own. A miss of this stage is a miss of this estimator.

Routes written for the gate: join_* (the join), fine_lk (tracks replace the 3D body wherever a camera sees,
the 3D body still moves underneath), tracks_frozen (tracks on a frozen body: the Stage 10 track-only route),
and for standing standing_cal (the Step 2 route), so features and waveforms are compared with the same route.
"""

import json
import sys
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fusion_workflow import *
from motion import POSE_2D, POSE_3D
from shared.inputs import landmarks
from walking_reconstruction.walking import view_geometry
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from scipy.signal import detrend

DIR = STAGES[7]
BANDS = [(0.1, 0.5), (0.5, 1.0), (1.0, 2.0), (2.0, 4.0)]
DRAWS = 8
NEIGHBOR = {
    "6360": "7490",
    "7490": "6360",
    "7507": "7490",
    "6306": "7450",
    "6307": "7464",
    "7450": "7469",
    "7464": "7452",
    "7469": "7450",
    "7452": "7464",
    "7457": "7468",
    "7461": "7467",
    "7468": "7449",
    "7467": "7445",
    "7449": "7468",
    "7445": "7467",
}


def components(x):
    # Reflect both endpoints before band selection so the derivative does not see a periodic jump.
    n = len(x)
    pad = max(1, n // 2)
    x = np.pad(
        detrend(x, axis=0), [(pad, pad)] + [(0, 0)] * (x.ndim - 1), mode="reflect"
    )
    ft = np.fft.rfft(x, axis=0)
    f = np.fft.rfftfreq(len(x), 1 / 30)
    return [
        np.fft.irfft(
            ft * ((f >= lo) & (f < hi)).reshape((-1,) + (1,) * (x.ndim - 1)),
            n=len(x),
            axis=0,
        )[pad : pad + n]
        for lo, hi in BANDS
    ]


def body(row):
    """3D body and sensor positions: as stored (for the camera geometry) and in the person's metres."""
    with np.load(Path(row["clip"]) / "simulation/kinematics.npz") as f:
        raw = {k: f[k] for k in ["times", "joints", *[s + "_position" for s in PARTS]]}
    scale = (
        row["height_m"] / row["mesh_height_m"]
        if np.isfinite(row["height_m"] * row["mesh_height_m"])
        else 1.0
    )
    return raw, {k: v if k == "times" else v * scale for k, v in raw.items()}


def scale_error(xy, joints, axes, factors):
    """Relative standard error, per frame, of the pixel-per-metre value fitted to the body keypoints."""
    world = (joints[:, POSE_3D] - joints[:, [0]]) @ axes.T
    image = xy[:, POSE_2D] - landmarks(xy, [11, 12])[:, None]
    valid = np.isfinite(image).all(2)
    den = np.sum(np.where(valid[:, :, None], world**2, 0.0), axis=(1, 2)).clip(1e-6)
    fitted = np.nansum(world * image, axis=(1, 2)) / den
    left = np.where(valid[:, :, None], image - fitted[:, None, None] * world, 0.0)
    error = (
        np.sqrt(np.sum(left**2, axis=(1, 2)) / (2 * valid.sum(1) - 1).clip(1) / den)
        / factors
    )
    good = (valid.sum(1) >= 5) & np.isfinite(error)
    return np.where(good, error, np.median(error[good]) if good.any() else 0.05)


def observations(
    row,
    raw,
    kin,
    grid,
    frames=None,
    background_root=RUN,
    track_folder=None,
    trackers=TRACKERS,
):
    if frames is None:
        frames = MAN[(MAN.clip_id == row["clip_id"]) & MAN.status.eq("ready")]
    rng = np.random.default_rng(
        zlib.crc32(row["clip_id"].encode())
    )  # the same draws in every run
    out = []
    for v in view_data(
        row, [SimpleNamespace(**d) for d in frames.to_dict("records")], background_root
    ):
        t, xy = v["t"], v["xy"]
        geo = view_geometry(row, v, raw)
        if geo is None:
            continue
        P, factor = geo["axes"], geo["factors"]
        zoom = np.cumsum(np.nan_to_num(geo["zoom_motion"]), axis=0)
        relative = scale_error(xy, interp(t, kin["times"], kin["joints"]), P, factor)
        # Draws of the scale error: independent per frame, then smoothed exactly as the scale itself was.
        eta = gaussian_filter1d(
            rng.standard_normal((len(t), DRAWS)) * relative[:, None],
            max(1.0, 0.22 * v["fs"]),
            axis=0,
        )
        d = {"lk": (np.arange(len(t)), v["shifts"])} if "lk" in trackers else {}
        name = v["row"].view_id + ".npz"
        file = (
            OLD / "standing_tracks" / name
            if row["task"] == "sway"
            else EXT
            / ("stage_3" if row["task"] == "walk" else "stage_4_5")
            / "results/neural_tracks"
            / name
        )
        if track_folder is not None:
            file = track_folder / name
        with np.load(file) as f:
            ti = f["times"]
            ix = np.searchsorted(t, ti).clip(0, len(t) - 1)
            np.testing.assert_allclose(t[ix], ti, atol=1e-6)
            bg = np.cumsum(np.nan_to_num(v["background"]), axis=0)[ix]
            for m in trackers:
                if m == "lk":
                    continue
                d[m] = ix, f[m] - np.diff(bg, axis=0, prepend=bg[:1])[:, None]
        packs = {}
        for m, (ix, x) in d.items():
            st = t[ix]
            step = (x - np.diff(zoom[ix], axis=0, prepend=zoom[ix[:1]])) / factor[
                ix, None, None
            ]
            arr = []
            masks = []
            filled = []
            for j in range(len(PARTS)):
                valid = np.isfinite(step[:, j]).all(1)
                if valid.sum() < 5:
                    arr.append(np.zeros((len(grid), 2)))
                    masks.append(np.zeros(len(grid), bool))
                    filled.append(np.zeros((len(st), 2)))
                    continue
                filled.append(interp(st, st[valid], step[valid, j]))
                arr.append(interp(grid, st, np.cumsum(filled[-1], axis=0)))
                validt = st[valid]
                idx = np.searchsorted(validt, grid).clip(1, len(validt) - 1)
                masks.append(
                    (grid >= validt[0])
                    & (grid <= validt[-1])
                    & (validt[idx] - validt[idx - 1] < 0.35)
                )

            def scale_noise(steps):
                wrong = np.cumsum(
                    steps[:, None, :] * eta[ix][:, :, None], axis=0
                ).reshape(len(st), -1)
                return np.array(
                    [
                        np.square(part).mean(0).reshape(DRAWS, 2).mean(0)
                        for part in components(interp(grid, st, wrong))
                    ]
                )

            own = [scale_noise(f) for f in filled]
            # The same scale error acts on a patch and on its neighbour, so their difference keeps only its own part.
            bone = [
                scale_noise(filled[j] - filled[INDEX[NEIGHBOR[s]]])
                for j, s in enumerate(PARTS)
            ]
            packs[m] = (
                np.stack(arr, 1),
                np.stack(masks, 1),
                np.stack(own, 1),
                np.stack(bone, 1),
            )
        out.append(
            dict(
                camera=v["row"].camera,
                P=P,
                pix=float(np.median(factor)),
                scale_se=float(np.median(relative)),
                packs=packs,
            )
        )
    return out


def shared(a, b, least=0.5):
    """Unit direction seen in both images, or None when the two cameras look along the same line."""
    axis = np.cross(np.cross(*a), np.cross(*b))
    size = np.linalg.norm(axis)
    return axis / size if size > least else None


def settings():
    """The noise model fitted on the development videos and the candidate the development people chose."""
    return json.loads((DIR / "noise_model.json").read_text())


def tracks_only(row, base):
    """Sensor values from the LK tracks alone (no weighting against the 3D body), on any base trial."""
    raw, kin = body(row)
    native = base["video_t"]
    t = np.arange(native[0], native[-1] + 1e-7, 1 / 30)
    corr, bones, _, _ = solve(
        observations(row, raw, kin, t), kin, t, "lk", row["clip_id"], "fine", settings()
    )
    return reconstruct(base, kin, t, corr, bones)


def camera_pairs(row):
    """Two-camera difference of the LK tracks (metres RMS, 0.1-2 Hz), one value per sensor and camera pair."""
    raw, kin = body(row)
    grid = np.arange(row["paired_start_s"], row["paired_end_s"], 1 / 30)
    views = observations(row, raw, kin, grid)
    errors = []
    for i, a in enumerate(views):
        for b in views[:i]:
            axis = shared(a["P"], b["P"], 0.05)
            if axis is None:
                continue
            (x, ok), (y, yes) = a["packs"]["lk"][:2], b["packs"]["lk"][:2]
            for j in range(len(PARTS)):
                sl = longest(ok[:, j] & yes[:, j])
                if sl.stop - sl.start < 30:
                    continue
                signal = band(
                    np.column_stack(
                        [x[sl, j] @ (a["P"] @ axis), y[sl, j] @ (b["P"] @ axis)]
                    ),
                    30,
                    0.1,
                    2,
                )
                errors.append(np.sqrt(np.mean((signal[:, 0] - signal[:, 1]) ** 2)))
    return errors


def pair_rows(views, kin, t, m, meta):
    """What two cameras say about the fine input's error, along the direction both of them see."""
    rows = []
    measurements = [components(v["packs"][m][0]) for v in views]
    for k, (lo, hi) in enumerate(BANDS):
        for j, s in enumerate(PARTS):
            for i, a in enumerate(views):
                for l, b in enumerate(views[:i]):
                    axis = shared(a["P"], b["P"])
                    keep = a["packs"][m][1][:, j] & b["packs"][m][1][:, j]
                    if axis is None or keep.sum() < max(6, 0.35 * len(t)):
                        continue
                    ua, ub = a["P"] @ axis, b["P"] @ axis
                    x, y = (
                        measurements[i][k][keep, j] @ ua,
                        measurements[l][k][keep, j] @ ub,
                    )
                    rows.append(
                        meta
                        | dict(
                            tracker=m,
                            sensor=s,
                            band=k,
                            half_difference=np.mean((x - y) ** 2) / 2,
                            signal=np.mean(x * y),
                            pixel_term=(1 / a["pix"] ** 2 + 1 / b["pix"] ** 2) / 2,
                            scale_term=(
                                a["packs"][m][2][k, j] @ ua**2
                                + b["packs"][m][2][k, j] @ ub**2
                            )
                            / 2,
                        )
                    )
    return rows


def solve(views, kin, t, m, clip_id, mode, model):
    """Correction of each sensor's position, and of the vector from each sensor to its neighbour."""
    pos = interp(t, kin["times"], np.stack([kin[s + "_position"] for s in PARTS], 1))
    other = [INDEX[NEIGHBOR[s]] for s in PARTS]
    coarse = components(pos)
    corrections = np.zeros_like(pos)
    bones = np.zeros_like(pos)
    unc = np.full((4, len(PARTS)), np.nan)
    records = []
    if not views:
        return corrections, bones, unc, records
    kappa = model["kappa"][m] if model["use_scale_term"] else 0.0
    measurements = [components(v["packs"][m][0]) for v in views]
    eye = np.eye(3)
    for k, (lo, hi) in enumerate(BANDS):
        for j, s in enumerate(PARTS):
            for quantity in ["position", "bone"]:
                l = other[j]
                entries = []
                for i, v in enumerate(views):
                    track, mask, own, pair = v["packs"][m]
                    if quantity == "position":
                        valid, y, ref, scale, patches = (
                            mask[:, j],
                            measurements[i][k][:, j],
                            coarse[k][:, j],
                            own[k, j],
                            1,
                        )
                    else:
                        valid, y, ref, scale, patches = (
                            mask[:, j] & mask[:, l],
                            measurements[i][k][:, j] - measurements[i][k][:, l],
                            coarse[k][:, j] - coarse[k][:, l],
                            pair[k, j],
                            2,
                        )
                    if valid.sum() < max(6, 0.35 * len(t)):
                        continue
                    entries.append(
                        (v, valid, y, y - ref @ v["P"].T, kappa * scale, patches)
                    )
                if not entries:
                    continue
                # Camera noise that does not depend on movement: what two cameras disagree on, less the scale part.
                left = []
                for i, (a, ok, x, _, sa, _) in enumerate(entries):
                    for b, yes, y, _, sb, _ in entries[:i]:
                        axis = shared(a["P"], b["P"])
                        keep = ok & yes
                        if axis is not None and keep.sum() > 6:
                            ua, ub = a["P"] @ axis, b["P"] @ axis
                            left.append(
                                np.mean((x[keep] @ ua - y[keep] @ ub) ** 2) / 2
                                - (sa @ ua**2 + sb @ ub**2) / 2
                            )
                normal = np.zeros((len(t), 3, 3))
                rhs = np.zeros((len(t), 3))
                fine = []
                gap = []
                camera = []
                count = []
                seen = np.zeros(len(t), bool)
                for v, ok, y, res, scale, patches in entries:
                    # One camera: pixel noise level of this tracker and band from the development clips.
                    level = patches * model["pixel"][m][k] ** 2 / v["pix"] ** 2
                    fixed = max(np.median(left), 0.05 * level) if left else level
                    vf = np.maximum(fixed + scale, 1e-14)
                    P = v["P"]
                    normal[ok] += (P.T / vf) @ P
                    rhs[ok] += (res[ok] / vf) @ P
                    fine.append(vf)
                    gap.append(np.mean(res[ok] ** 2, axis=0))
                    camera.append(fixed)
                    count.append(ok.sum())
                    seen |= ok
                fine, gap, count = np.array(fine), np.array(gap), np.array(count)
                # The 3D body's own error: what is left of the disagreement after the fine input's error.
                vc = max(0.0, np.average((gap - fine).mean(1), weights=count))
                vf = np.average(fine.mean(1), weights=count)
                target = corrections if quantity == "position" else bones
                if mode == "fine":
                    target[:, j] += (
                        np.linalg.pinv(normal, rcond=1e-6) @ rhs[:, :, None]
                    )[:, :, 0]
                elif vc > 0:
                    target[:, j] += (
                        vc
                        * np.linalg.solve(vc * normal + eye, rhs[:, :, None])[:, :, 0]
                    )
                # n cameras that see the patch act as one camera with noise vf/n: this is the weight the solution applies.
                cameras = count.sum() / max(seen.sum(), 1)
                w = vc / (vc + vf / cameras)
                if quantity == "position":
                    unc[k, j] = np.sqrt(
                        vf / cameras if mode == "fine" else max(1e-14, vf / cameras * w)
                    )
                records.append(
                    dict(
                        clip_id=clip_id,
                        tracker=m,
                        mode=mode,
                        quantity=quantity,
                        sensor=s,
                        lo=lo,
                        hi=hi,
                        views=len(entries),
                        cameras=cameras,
                        one_camera_weight=vc / (vc + vf),
                        fine_weight=w,
                        disagreement=np.sqrt(np.average(gap.mean(1), weights=count)),
                        fine_noise=np.sqrt(vf),
                        camera_noise=np.sqrt(np.mean(camera)),
                        scale_noise=np.sqrt(max(0.0, vf - np.mean(camera))),
                        coarse_noise=np.sqrt(vc),
                        movement=rms(ref),
                        from_pairs=bool(left),
                    )
                )
    if not model["separate_tilt"]:
        bones = corrections - corrections[:, other]
    return corrections, bones, unc, records


def reconstruct(base, kin, t, corr, bones):
    n = base["video_t"]
    dt = np.diff(n)
    pos = interp(t, kin["times"], np.stack([kin[s + "_position"] for s in PARTS], 1))
    changes = {}
    for j, s in enumerate(PARTS):
        l = INDEX[NEIGHBOR[s]]
        a = pos[:, j] - pos[:, l]
        d = bones[:, j]
        omega = np.cross(a, d) / np.maximum(np.sum(a * a, axis=1)[:, None], 0.05**2)
        val = base["sensors"][s]["values"]
        orig = Rotation.from_quat(val["Orientation"][:, [1, 2, 3, 0]])
        R = Rotation.from_rotvec(interp(n, t, omega)) * orig
        acc = interp(
            n, t, np.gradient(np.gradient(corr[:, j], 1 / 30, axis=0), 1 / 30, axis=0)
        )
        force = R.inv().apply(orig.apply(val["Accelerometer"]) + acc)
        changes[s] = (
            {k: v.astype("float32") for k, v in kinematics_values(R, force, dt).items()}
            if np.any(omega) or np.any(acc)
            else val
        )
    return changes


def pairs_job(row):
    raw, kin = body(row)
    native = original(row)["video_t"]
    t = np.arange(native[0], native[-1] + 1e-7, 1 / 30)
    obs = observations(row, raw, kin, t)
    meta = {k: row[k] for k in CLIP_KEYS}
    return [r for m in TRACKERS for r in pair_rows(obs, kin, t, m, meta)]


def fit_noise(pairs):
    """Per tracker: one pixel-noise level per band and one multiplier for the scale term (video only)."""
    model = dict(pixel={}, kappa={}, fit={})
    for m, g in pairs.groupby("tracker"):
        g = g[(g.half_difference > 0) & (g.pixel_term > 0)]
        target = np.log(g.half_difference.to_numpy())
        band_index = g.band.to_numpy()
        a, b = g.pixel_term.to_numpy(), g.scale_term.to_numpy()

        def miss(p):
            return np.log(np.exp(2 * p[band_index]) * a + np.exp(p[-1]) * b) - target

        start = np.r_[
            [
                0.5
                * np.log(
                    np.median(
                        g.half_difference[g.band == k] / g.pixel_term[g.band == k]
                    )
                )
                for k in range(len(BANDS))
            ],
            0.0,
        ]
        best = least_squares(miss, start, loss="soft_l1")
        model["pixel"][m] = np.exp(best.x[:-1]).tolist()
        model["kappa"][m] = float(np.exp(best.x[-1]))
        plain = least_squares(
            lambda p: np.log(np.exp(2 * p[band_index]) * a) - target,
            start[:-1],
            loss="soft_l1",
        )
        model["fit"][m] = dict(
            pairs=len(g),
            log_error_with_scale_term=float(np.sqrt(np.mean(best.fun**2))),
            log_error_pixel_only=float(np.sqrt(np.mean(plain.fun**2))),
            pixel_only=np.exp(plain.x).tolist(),
        )
    return model


def job(args):
    import warnings

    warnings.filterwarnings("ignore", message="Mean of empty slice")
    row, model, variants, with_features = args
    ts = trials(row)
    base = ts["baseline"]
    native = base["video_t"]
    t = np.arange(native[0], native[-1] + 1e-7, 1 / 30)
    raw, kin = body(row)
    obs = observations(row, raw, kin, t)
    primary = next((v for v in obs if v["camera"] == row["camera"]), None)
    single = [primary] if primary is not None else []
    outputs = {}
    records = []
    feature = []
    meta = {k: row[k] for k in CLIP_KEYS}
    for name, mode, m, views, use, tilt in variants:
        views = obs if views == "all" else single
        corr, bones, unc, rec = solve(
            views,
            kin,
            t,
            m,
            row["clip_id"],
            mode,
            model | dict(use_scale_term=use, separate_tilt=tilt),
        )
        values = reconstruct(base, kin, t, corr, bones)
        trial = replace(base, values)
        if with_features:
            feature.append(features(row, name, trial))
        outputs[name] = trial
        records.extend(
            r | dict(variant=name, mode="single" if name.startswith("single") else mode)
            for r in rec
        )
        if name == "join_lk" and with_features:
            dump(cache(7, row), (values, unc, t))
    if with_features:
        # Track-only comparator, built as in Stage 10: the body is frozen, only the tracks move the sensors.
        frozen = {
            k: v
            if k in ("times", "joints")
            else np.broadcast_to(np.median(v, axis=0), v.shape).copy()
            for k, v in kin.items()
        }
        static = replace(
            base,
            {
                s: standing_values(
                    base["sensors"][s]["values"], None, 1, np.diff(native), 1, foot=True
                )
                for s in PARTS
            },
        )
        corr, bones, _, _ = solve(obs, frozen, t, "lk", row["clip_id"], "fine", model)
        outputs["tracks_frozen"] = replace(
            static, reconstruct(static, frozen, t, corr, bones)
        )
        feature.append(features(row, "tracks_frozen", outputs["tracks_frozen"]))
        if row["task"] == "sway":
            outputs["standing_cal"] = replace(ts["lk"], read(cache(2, row))["lk"])
    scores = signal_scores(
        meta, ts["real"], outputs | {"coarse": base, "previous": ts["lk"]}
    )
    return (
        pd.concat(feature) if feature else pd.DataFrame(),
        pd.DataFrame(scores),
        pd.DataFrame(records),
    )


FINAL = [("join_" + tr, "join", tr, "all") for tr in TRACKERS] + [
    ("fine_lk", "fine", "lk", "all"),
    ("single_lk", "join", "lk", "single"),
]
CANDIDATES = {
    "camera_noise_only": (False, False),
    "scale_term": (True, False),
    "camera_noise_only+tilt": (False, True),
    "scale_term+tilt": (True, True),
}


def development():
    """Fit the noise model on development videos, then let the worn IMU of the development people choose
    among the four candidates (scale error counted or not; tilt weighed on its own or not). Rule, written
    before the run: the highest mean over the six task-conditions of the development people's median
    slow-band accelerometer score (median over the 15 sensors, the score the Stage 7 gate uses)."""
    rows = catalog().query("cohort=='development'").to_dict("records")
    with ProcessPoolExecutor(12) as pool:
        pairs = pd.DataFrame([r for batch in pool.map(pairs_job, rows) for r in batch])
        pairs.to_csv(DIR / "development_pairs.csv", index=False)
        model = fit_noise(pairs)
        variants = [
            (name, "join", "lk", "all", use, tilt)
            for name, (use, tilt) in CANDIDATES.items()
        ] + [("fine_lk", "fine", "lk", "all", True, True)]
        result = list(pool.map(job, [(r, model, variants, False) for r in rows]))
    scores = pd.concat([r[1] for r in result])
    scores.to_pickle(DIR / "development_signals.pkl")
    pd.concat([r[2] for r in result]).to_csv(
        DIR / "development_weights.csv.gz", index=False
    )
    slow = scores.query("signal=='Accelerometer' and band=='slow'")
    table = (
        slow.groupby(["task", "condition", "subject", "method"])
        .waveform_share.median()
        .groupby(["task", "condition", "method"])
        .median()
        .unstack()
    )
    table.loc[("mean", ""), :] = table.mean()
    table.to_csv(DIR / "development_choice.csv")
    chosen = table.loc[("mean", ""), list(CANDIDATES)].astype(float).idxmax()
    model["chosen"] = chosen
    model["use_scale_term"], model["separate_tilt"] = CANDIDATES[chosen]
    model["development_people"] = sorted({r["subject"] for r in rows})
    (DIR / "noise_model.json").write_text(json.dumps(model, indent=2) + "\n")
    print(table.round(3).T.to_string(), "\nchosen:", chosen, flush=True)
    return model


def main():
    model = (
        development()
        if "--refit" in sys.argv or not (DIR / "noise_model.json").is_file()
        else json.loads((DIR / "noise_model.json").read_text())
    )
    if "--development" in sys.argv:
        return
    rows = catalog().to_dict("records")
    variants = [
        (name, mode, m, views, model["use_scale_term"], model["separate_tilt"])
        for name, mode, m, views in FINAL
    ]
    if (
        "--collect" not in sys.argv
    ):  # --collect rebuilds the tables from the saved per-clip results
        with ProcessPoolExecutor(12) as pool:
            for i, (row, res) in enumerate(
                zip(rows, pool.map(job, [(r, model, variants, True) for r in rows]))
            ):
                dump(DIR / "scores" / (row["clip_id"] + ".pkl"), res)
                if (i + 1) % 40 == 0:
                    print(i + 1, "clips", flush=True)
    batch = [read(DIR / "scores" / (r["clip_id"] + ".pkl")) for r in rows]
    feats, sigs, weights = [pd.concat(g, ignore_index=True) for g in zip(*batch)]
    weights = weights.rename(columns={"variant": "method"})
    # The frozen-body comparator has few features in moving tasks. It is kept out of features.pkl, because the
    # scoreboard scores every method on the people all methods share, and it would shrink that group.
    extra = feats[feats.method == "tracks_frozen"]
    feats = feats[feats.method != "tracks_frozen"]
    part = DIR / "new_comparator_features.pkl"
    extra.to_pickle(part)
    part.replace(DIR / "comparator_features.pkl")
    # Write beside the target and swap, so another stage never reads a half-written file.
    for name, save in [
        ("features.pkl", feats.to_pickle),
        ("signals.pkl", sigs.to_pickle),
        (
            "weights.csv",
            lambda f: (
                weights[weights.quantity == "position"]
                .drop(columns="quantity")
                .to_csv(f, index=False)
            ),
        ),
        (
            "tilt_weights.csv.gz",
            lambda f: (
                weights[weights.quantity == "bone"]
                .drop(columns="quantity")
                .to_csv(f, index=False, compression="gzip")
            ),
        ),
    ]:
        part = DIR / ("new_" + name)
        save(part)
        part.replace(DIR / name)
    summarize_signals(sigs).to_csv(DIR / "signal_summary.csv", index=False)
    scoreboard(feats, DIR, ("real", "baseline", "lk"))


if __name__ == "__main__":
    main()
