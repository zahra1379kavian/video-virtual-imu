"""Stage 11: expected-loss routing between the 3D body and the point tracks. No task label enters the model.

Stage 7 blended the two inputs with weights from measured noise and lost to the task-specific routes. This
stage does not blend. For every sensor, signal type and frequency band of a clip, a router picks ONE pathway
from numbers it measures in the video. The maths is in router.py.

PROTOCOL (fixed before the run; nothing below is tuned on the result)
  Pathways   body    the 3D body alone (Stage 7 'coarse'). The default.
             tracks  LK tracks replace the 3D body where a camera sees the patch (Stage 7 'fine_lk').
             frozen  LK tracks on a body held still (Stage 7 'tracks_frozen').
             All three use the Stage 7 code and the Stage 7 noise model unchanged. That noise model was
             fitted on the 5 development people; nothing about a pathway is fitted here.
  Unit       one sensor (15) x one signal type (accelerometer, gyroscope) x one band, in one clip.
  Bands      loss measured in the Stage 0 score bands 0.1-1, 1-3 and 3-6 Hz. The three decisions of a sensor
             and signal type split its whole signal: below 1 Hz (with the mean), 1-3 Hz, above 3 Hz. The
             orientation and angle channels follow the decision for the slow gyroscope band. So when all
             decisions of a sensor name the same pathway, its output IS that pathway, sample for sample.
  Loss       1 - waveform score of the pathway against the worn sensor in that band, clipped to [0, 2].
  Inputs     22 numbers from the video only: movement of the 3D body, track-body disagreement and track noise
             in the four Stage 7 bands (log10), number of cameras, body part (9). No task label, no worn IMU.
  Router     one per signal type and band; types movement / linear / boosted (router.py).
  People     the router is trained leave-one-person-out over the 34 evaluation people: each of them is routed by
             a router trained on the other 33. The router type is chosen inside those 33 (person-wise 5-fold).
             The 5 development people never train a router; they are routed by the router of all 34.
  Output     the routed virtual IMU of all 277 clips, its features (unchanged extractor), its waveform scores.
  Judged on  the 34 evaluation people, with the Step 7 pass rule: not worse than the best separate route
             beyond the bootstrap interval, on feature ICC and on the slow accelerometer waveform.
  Task and condition are used only to tabulate results and for the task-specific reference rows.

SECOND DESIGN, added after the first run was seen (so it is exploratory, not the declared protocol)
  The first run showed that a signal put together from different pathways in different bands scores below the
  pathway the router picked (the bands are not independent in the signal). With --whole there is one decision
  per sensor and signal type: the loss is measured over 0.1-6 Hz (the Stage 0 band called 'size'), the movement
  input covers all four Stage 7 bands, and the sensor's accelerometer or gyroscope is taken whole from the chosen
  pathway. Everything else is the protocol above. Its files go to stage11/whole/.

THIRD DESIGN, added the same day at the user's request (exploratory as well)
  The second design still failed in standing, because no pathway held the Stage 2 standing route. With --four
  that route is a fourth pathway, computed for EVERY clip of every task by the Stage 2 code, unchanged:
             standing  gravity-only sensor equation on the camera-joined LK tracks, 2 Hz low-pass, camera noise
                       removed once, one gain per sensor; feet held still (as the Stage 9 standing export).
  Its settings are the Stage 2 settings as they are: noise rule and gains fitted on the standing clips of the
  5 development people. Its inputs for the clips that are not standing are made by standing_inputs.py (the
  Stage 9 standing tracker and `prepare`, unchanged). Where the video gives the route no usable track for a
  sensor (the tracker must hold for 83 % of the bout and at least 4 s), the pathway keeps the 3D body there, so
  choosing it changes nothing. One decision per sensor and signal type, as in the second design. Files in
  stage11/four/, the route's inputs in stage11/standing/.

  Two options for the third design, added after its first result was seen (0 of 19 eyes-closed features again):
    --sized   the loss also sees size. The waveform score re-fits a gain against the worn sensor, so a pathway
              of half the right size loses nothing. With --sized, loss = (1 - waveform score, clipped to [0, 2])
              + |ln(virtual size / worn size)| (clipped to [0, 2]), sizes as RMS over 0.1-6 Hz.
    --sensor  one decision per sensor: the pathway with the smallest predicted loss summed over the sensor's
              accelerometer and gyroscope, so both (and the posture channels) come from one pathway.
  Files in stage11/four_sized/, four_sensor/ and four_sized_sensor/.

Run:  python stage11/experiment.py            (all four steps, declared design)
      python stage11/experiment.py --whole    (all four steps, second design)
      python stage11/experiment.py --four     (third design; run standing_inputs.py first)
      python stage11/experiment.py --four --sized --sensor --pathways --route --compose --tables
      python stage11/experiment.py --tables   (rebuild the tables from the saved per-clip results)

TRACKER (added 10 Dec 2026): --tracker=alltracker or --tracker=cotracker builds the three track pathways
(tracks, frozen, standing) and the video-only inputs from that tracker instead of LK, into the design folder
with '_<tracker>' added (e.g. four_sized_sensor_alltracker/). Do not add --standing: the standing inputs in
stage11/standing/ already hold all three trackers. The reference rows (exported, join, fine_lk, join_lk) stay LK.
The stored neural tracks of the moving tasks cover only some sites (walking: trunk and feet), so give the
all-site tracks with --tracks=<folder> (one .npz per camera view, as paper/track.py writes them).
      python stage11/experiment.py --four --sized --sensor --tracker=alltracker \
          --tracks=/Data/zkavian/reconstruct_sensors_by_camera/outputs/paper_alltracker/tracking --pathways --route --compose --tables
"""

import sys, json, zlib, hashlib, subprocess, time
from pathlib import Path
from importlib.util import spec_from_file_location, module_from_spec

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fusion_workflow import *
import simulate_track_imu as run  # the extension's run.py, loaded here first: this folder also has a run.py (Stage 1), and Stage 7 would otherwise pick that one up

assert Path(run.__file__).parent == EXT
from scipy.signal import detrend


def module(label, path):
    spec = spec_from_file_location(label, path)
    m = module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


fusion = module("fusion", STAGE_CODE[7] / "fuse_body_and_tracks.py")
gate = module("gate", STAGE_CODE[7] / "gate.py")
router = module("router", Path(__file__).resolve().parent / "loss_regression.py")

import fusion_workflow as pipeline

stage2 = module("stage2", STAGE_CODE[2] / "estimate_tracking_noise.py")

FOUR = "--four" in sys.argv
WHOLE = "--whole" in sys.argv or FOUR
SIZED = "--sized" in sys.argv  # the loss also sees size
JOINT = "--sensor" in sys.argv  # one decision per sensor
TRACKER = next(
    (a[10:] for a in sys.argv if a.startswith("--tracker=")), "lk"
)  # the point tracker of the track pathways
assert TRACKER in TRACKERS and (WHOLE or TRACKER == "lk"), (
    "another tracker needs --whole or --four (its own folder)"
)
TRACKS = next(
    (Path(a[9:]) for a in sys.argv if a.startswith("--tracks=")), None
)  # a folder of tracks of TRACKER at all 15 sites
assert TRACKS is None or (TRACKER != "lk" and TRACKS.is_dir())
OBS = (
    dict(track_folder=TRACKS, trackers=(TRACKER,)) if TRACKS else {}
)  # extra settings of fusion.observations
DIR = (
    STAGES[11]
    / (
        ("four" if FOUR else "whole")
        + "_sized" * SIZED
        + "_sensor" * JOINT
        + ("_" + TRACKER) * (TRACKER != "lk")
    )
    if WHOLE
    else STAGES[11]
)
DIR = next(
    (STAGES[11] / a[6:] for a in sys.argv if a.startswith("--out=")), DIR
)  # another output folder, for a test run
STAND = STAGES[11] / "standing"  # the standing route's inputs for every clip
PATHS = ["body", "tracks", "frozen"] + [
    "standing"
] * FOUR  # the first one is the default
SIGNALS = ("Accelerometer", "Gyroscope")
SCORED = {
    "slow": (0.1, 1.0),
    "mid": (1.0, 3.0),
    "high": (3.0, 6.0),
}  # the Stage 0 score bands the losses are measured in
EDGES = [
    (1.0, 3.0),
    (3.0, np.inf),
]  # the two upper parts of a signal; the slow decision gets all the rest
REPORT = (
    "slow",
    "mid",
    "high",
    "size",
)  # bands in which the finished signals are scored, in both designs
PART = {
    "6360": "lumbar",
    "7490": "sternum",
    "7507": "forehead",
    "6306": "thigh",
    "6307": "thigh",
    "7450": "shank",
    "7464": "shank",
    "7469": "foot",
    "7452": "foot",
    "7457": "upper_arm",
    "7461": "upper_arm",
    "7468": "forearm",
    "7467": "forearm",
    "7449": "hand",
    "7445": "hand",
}
LOWS = ("0.1", "0.5", "1.0", "2.0")  # lower edges of the four Stage 7 bands
INPUTS = (
    [f"{a}_{b}" for a in ("movement", "disagreement", "fine_noise") for b in LOWS]
    + ["cameras"]
    + ["part_" + p for p in sorted(set(PART.values()))]
)
MOVE = {
    "slow": ["movement_0.1", "movement_0.5"],
    "mid": ["movement_1.0", "movement_2.0"],
    "high": ["movement_2.0"],
}
if WHOLE:  # one decision per sensor and signal type: one loss band, nothing to split
    SCORED = {"size": (0.1, 6.0)}
    EDGES = []
    MOVE = {"size": ["movement_" + b for b in LOWS]}
FIRST = next(
    iter(SCORED)
)  # the decision that also sets posture (orientation and angles)
UNIT = ["clip_id", "subject", "sensor", "signal", "band"]
WORKERS = 16
assert len(INPUTS) == 22 and set(PART) == set(PARTS)


def standing_view_paths(row, cutoff=2.0):
    """pipeline.view_paths, reading the standing tracks of this stage (every clip) and not Stage 9's folder
    (standing clips only). A camera view the tracker could not handle is left out."""
    saved = pipeline.OLD, pipeline.MAN
    pipeline.OLD = STAND
    pipeline.MAN = saved[1][
        [(STAND / "standing_tracks" / (v + ".npz")).exists() for v in saved[1].view_id]
    ]
    try:
        return pipeline.view_paths(row, cutoff)
    finally:
        pipeline.OLD, pipeline.MAN = saved


# Stage 2's own functions, pointed at this stage's folder: they read and write nothing of Stage 2 or Stage 9.
stage2.OLD = STAND
stage2.DIR = STAND
stage2.view_paths = standing_view_paths


def standing_join(row):
    try:
        return stage2.join(row), ""
    except Exception as e:
        return [], repr(e)  # no file: the clip has no standing route


def standing_finish(job):
    try:
        stage2.finish(job)
        return ""
    except Exception as e:
        return repr(e)


def standing_settings(pairs):
    """The Stage 2 noise settings, computed as stage2.main computes them (development people, standing clips)."""
    pairs = pairs[(pairs.background > 0) & (pairs.power > 0)].copy()
    pairs["share"] = (pairs.pair_noise / pairs.power).clip(0, 1)
    pairs["scale"] = pairs.pair_noise / pairs.background
    dev = pairs[pairs.cohort == "development"]
    keys = ["sensor", "tracker", "band"]
    fitted = lambda frame: frame.groupby(keys)[["share", "scale"]].median()
    errors = []
    for held, test in dev.groupby("subject"):
        guess = test.join(
            fitted(dev[dev.subject != held]), on=keys, rsuffix="_fit"
        ).dropna(subset=["share_fit"])
        guesses = dict(
            background_raw=(guess.background / guess.power).clip(0, 1),
            background_scaled=(guess.scale_fit * guess.background / guess.power).clip(
                0, 1
            ),
            fixed_share=guess.share_fit,
        )
        errors.extend(
            dict(
                held=held,
                rule=name,
                band=k,
                error=(g[guess.band == k] - guess.share[guess.band == k])
                .abs()
                .median(),
            )
            for name, g in guesses.items()
            for k in range(len(BINS))
        )
    rule = pd.DataFrame(errors).groupby("rule").error.mean().idxmin()
    table = fitted(dev)
    overall = dev.groupby("band")[["share", "scale"]].median()
    scale = {
        key: dict(
            share=g.droplevel([0, 1])
            .share.reindex(range(len(BINS)))
            .fillna(overall.share)
            .to_numpy(),
            scale=g.droplevel([0, 1])
            .scale.reindex(range(len(BINS)))
            .fillna(overall.scale)
            .to_numpy(),
        )
        for key, g in table.groupby(["sensor", "tracker"])
    }
    scale["all"] = dict(share=overall.share.to_numpy(), scale=overall.scale.to_numpy())
    return rule, scale, table


def standing_route(rows):
    """Stage 2 on every clip with the Stage 2 settings unchanged, and the proof that the standing clips come
    out as Stage 2 saved them."""
    for r in rows:  # nothing of an earlier run may be read as this run's route
        for d in ("work", "inputs"):
            (STAND / d / (r["clip_id"] + ".pkl")).unlink(missing_ok=True)
    with ProcessPoolExecutor(WORKERS) as pool:
        joined = list(pool.map(standing_join, rows))
        sway = {
            r["clip_id"] for r in rows if r["task"] == "sway"
        }  # the settings were fitted on these clips of the development people
        pairs = pd.DataFrame([r for batch, _ in joined for r in batch])
        rule, scale, table = standing_settings(pairs[pairs.clip_id.isin(sway)])
        kept = pd.read_csv(
            STAGES[2] / "single_camera_noise_settings.csv", dtype={"sensor": str}
        ).set_index(["sensor", "tracker", "band"])
        assert len(table) == len(kept) and np.allclose(
            table.to_numpy(float),
            kept.reindex(table.index).to_numpy(float),
            rtol=1e-9,
            atol=1e-12,
        ), "noise settings differ from Stage 2"
        assert (
            f"single-camera noise rule: {rule}" in (STAGES[2] / "run.log").read_text()
        ), "noise rule differs from Stage 2"
        ok = [r for r, (_, e) in zip(rows, joined) if not e]
        done = list(pool.map(standing_finish, [(r, (rule, scale)) for r in ok]))
    log = pd.DataFrame(
        [
            dict(
                clip_id=r["clip_id"],
                task=r["task"],
                condition=r["condition"],
                cohort=r["cohort"],
                error=e,
            )
            for r, (_, e) in zip(rows, joined)
        ]
    )
    log.loc[
        log.clip_id.isin([r["clip_id"] for r, e in zip(ok, done) if e]), "error"
    ] = [e for e in done if e]
    same = 0
    for r in rows:
        if r["clip_id"] in sway:
            a, b = [
                read(d / "inputs" / (r["clip_id"] + ".pkl"))[0]
                for d in (STAND, STAGES[2])
            ]
            assert a.keys() == b.keys() and all(
                a[k][0] == b[k][0]
                and np.array_equal(a[k][1], b[k][1])
                and np.array_equal(a[k][2], b[k][2])
                for k in a
            ), r["clip_id"]
            same += 1
    log.to_csv(STAND / "route_log.csv", index=False)
    print(
        f"standing route: rule {rule}; {same} of {len(sway)} standing clips identical to the Stage 2 inputs; clips without a route:",
        log.assign(none=log.error.ne("")).groupby("task").none.sum().to_dict(),
        flush=True,
    )


def standing_gains(subject):
    """The Stage 2 gain per sensor, as stage2.main locks it ('dev'): median over the development people other
    than this one. For an evaluation person that is all five."""
    r = pd.read_csv(STAGES[2] / "calibration.csv", dtype={"sensor": str})
    train = r[
        r.subject.ne(subject)
        & r.signal.eq("clean")
        & (r.cohort == "development")
        & (r.tracker == TRACKER)
    ]
    return (
        train.groupby(["subject", "sensor"])
        .ratio.median()
        .groupby("sensor")
        .median()
        .clip(lower=0.15)
        .to_dict()
    )


def standing_pathway(row, base):
    """The Stage 2 standing route of one clip (any task), on the 3D body where the route has no track.
    Returns the trial and the sensors the route really changes."""
    dt = np.diff(base["video_t"])
    changes = {
        s: standing_values(base["sensors"][s]["values"], None, 1.0, dt, 1.0, foot=True)
        for s in FEET.values()
    }
    path = STAND / "inputs" / (row["clip_id"] + ".pkl")
    if path.exists():
        gain = standing_gains(row["subject"])
        for (sid, tracker), (lever, support, cleaned) in read(path)[0].items():
            if tracker != TRACKER:
                continue
            orig = base["sensors"][sid]["values"]
            new = standing_values(orig, cleaned, lever, dt, gain.get(sid, 1.0))
            changes[sid] = {
                k: np.where(support[:, None], v, orig[k]).astype("float32")
                for k, v in new.items()
            }
    return replace(base, changes), sorted(changes)


def pathway_trials(row):
    """The pathways of one clip, built with the Stage 7 (and Stage 2) code and settings, and the video-only numbers."""
    ts = trials(row)
    base = ts["baseline"]
    native = base["video_t"]
    t = np.arange(native[0], native[-1] + 1e-7, 1 / 30)
    raw, kin = fusion.body(row)
    model = fusion.settings()
    views = fusion.observations(row, raw, kin, t, **OBS)
    corr, bones, _, _ = fusion.solve(
        views, kin, t, TRACKER, row["clip_id"], "fine", model
    )
    tracks = replace(base, fusion.reconstruct(base, kin, t, corr, bones))
    # The join is solved only for its records: movement, disagreement and track noise per sensor and band.
    _, _, _, records = fusion.solve(
        views, kin, t, TRACKER, row["clip_id"], "join", model
    )
    still = {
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
    corr, bones, _, _ = fusion.solve(
        views, still, t, TRACKER, row["clip_id"], "fine", model
    )
    frozen = replace(static, fusion.reconstruct(static, still, t, corr, bones))
    paths = dict(body=base, tracks=tracks, frozen=frozen)
    own = []
    if FOUR:
        paths["standing"], own = standing_pathway(row, base)
    return (
        ts,
        paths,
        [
            r | dict(standing=r["sensor"] in own)
            for r in records
            if r["quantity"] == "position"
        ],
    )


def pathways_job(row):
    import warnings

    warnings.filterwarnings("ignore")
    ts, paths, records = pathway_trials(row)
    scores = pd.DataFrame(
        signal_scores({k: row[k] for k in CLIP_KEYS}, ts["real"], paths)
    )
    # A clip without a long enough stretch of worn signal has no score and therefore no unit.
    return (
        scores[scores.band.isin(list(SCORED))] if len(scores) else scores
    ), pd.DataFrame(records)


def unit_table(scores, records):
    """One row per unit: the loss of every pathway and the 22 video-only inputs. A unit that no camera sees,
    or that has no worn signal to score, is not in the table and stays on the default pathway."""
    share = scores.pivot_table(
        index=[*CLIP_KEYS, "sensor", "signal", "band"],
        columns="method",
        values="waveform_share",
    ).reindex(columns=PATHS)
    share.columns = ["share_" + p for p in PATHS]
    size = scores.pivot_table(
        index=[*CLIP_KEYS, "sensor", "signal", "band"],
        columns="method",
        values="size_ratio",
    ).reindex(columns=PATHS)
    share[["size_" + p for p in PATHS]] = size.reindex(share.index).to_numpy()
    share = share.dropna(subset=["share_" + p for p in PATHS]).reset_index()
    r = records.assign(lo=records.lo.map(lambda v: f"{v:.1f}"))
    x = r.pivot_table(
        index=["clip_id", "sensor"],
        columns="lo",
        values=["movement", "disagreement", "fine_noise"],
    )
    x.columns = [f"{a}_{b}" for a, b in x.columns]
    x = np.log10(x.clip(lower=1e-5))
    x["cameras"] = r.groupby(["clip_id", "sensor"]).cameras.mean()
    x["has_standing"] = r.groupby(
        ["clip_id", "sensor"]
    ).standing.max()  # not a router input: used to tabulate only
    x = x.dropna().reset_index()
    for p in sorted(set(PART.values())):
        x["part_" + p] = (x.sensor.map(PART) == p).astype(float)
    u = share.merge(x, on=["clip_id", "sensor"], how="inner")
    for p in PATHS:
        u["L_" + p] = router.losses(u["share_" + p])
        if SIZED:  # a pathway with no size to compare gets the largest size penalty
            u["L_" + p] += (
                np.log(u["size_" + p].clip(lower=1e-6))
                .abs()
                .clip(upper=router.CLIP)
                .fillna(router.CLIP)
            )
    u["mv"] = np.nan
    for name, cols in MOVE.items():
        here = u.band == name
        u.loc[here, "mv"] = np.log10(np.sqrt((10 ** u.loc[here, cols]).pow(2).sum(1)))
    assert u[INPUTS + ["mv"]].notna().all().all() and not u.duplicated(UNIT).any()
    return u


def read_units():
    return pd.read_csv(DIR / "units.csv.gz", dtype={"sensor": str})


def set_units(units):
    global UNITS
    UNITS = units


def route_job(job):
    people, training = job
    return router.held_out_routes(UNITS, people, training, INPUTS, PATHS)


def route_all(units):
    evaluation = sorted(units[units.cohort == "evaluation"].subject.unique())
    development = sorted(units[units.cohort == "development"].subject.unique())
    assert not set(evaluation) & set(development)
    jobs = [([p], [q for q in evaluation if q != p]) for p in evaluation] + [
        (development, evaluation)
    ]
    with ProcessPoolExecutor(WORKERS, initializer=set_units, initargs=(units,)) as pool:
        out = list(pool.map(route_job, jobs))
    routes = pd.concat([r for r, _ in out], ignore_index=True)
    picks = pd.concat([k for _, k in out], ignore_index=True)
    # Every unit is routed exactly once, and never by a router that saw its person.
    assert len(routes) == len(units) and not routes.duplicated(UNIT).any()
    assert (
        picks[picks.routed.isin(evaluation)].training_people == len(evaluation) - 1
    ).all()
    assert (
        picks[~picks.routed.isin(evaluation)].training_people == len(evaluation)
    ).all()
    for c in [
        "route",
        "route_task",
        "route_perfect",
        *["route_" + k for k in router.KINDS],
    ]:
        routes[c] = routes[c].astype(int)
    if JOINT:
        # One decision per sensor: the smallest predicted loss summed over the sensor's signal types.
        predicted = np.column_stack(
            [np.zeros(len(routes))]
            + [routes["predicted_" + p].to_numpy(float) for p in PATHS[1:]]
        )
        routes["route_separate"] = routes.route
        routes["route"] = (
            pd.DataFrame(predicted)
            .groupby(
                (routes.clip_id + "|" + routes.sensor + "|" + routes.band).to_numpy()
            )
            .transform("sum")
            .to_numpy()
            .argmin(1)
        )
    # A unit the standing route has no track for is on the 3D body whatever was picked: say so.
    same = (
        routes[UNIT]
        .merge(units[UNIT + ["has_standing"]], on=UNIT, validate="one_to_one")
        .has_standing.to_numpy(bool)
    )
    routes.loc[(np.array(PATHS)[routes.route] == "standing") & ~same, "route"] = 0
    routes["pathway"] = np.array(PATHS)[routes.route]
    return routes, picks


def split(x, fs):
    """x as three parts that add up to x exactly: below 1 Hz (with the mean and the trend), 1-3 Hz, above 3 Hz.
    The two upper parts are cut in the frequency domain, both ends reflected as in Stage 7."""
    n = len(x)
    pad = max(1, n // 2)
    y = np.pad(detrend(x, axis=0), [(pad, pad), (0, 0)], mode="reflect")
    ft = np.fft.rfft(y, axis=0)
    f = np.fft.rfftfreq(len(y), 1 / fs)
    upper = [
        np.fft.irfft(ft * ((f >= lo) & (f < hi))[:, None], n=len(y), axis=0)[
            pad : pad + n
        ]
        for lo, hi in EDGES
    ]
    return [x - sum(upper), *upper]


def compose(paths, chosen, fs):
    """The routed values of every sensor. `chosen` maps (sensor, signal, band) to a pathway; a unit that is not
    listed stays on the default pathway. Accelerometer and gyroscope: each of the three parts of the signal
    comes from the pathway chosen for it. Orientation and angles: from the pathway of the slow gyroscope band."""
    changes = {}
    skipped = 0
    for s in PARTS:
        values = {}
        for k in SIGNALS:
            pick = [chosen.get((s, k, name), PATHS[0]) for name in SCORED]
            source = {p: paths[p]["sensors"][s]["values"][k] for p in set(pick)}
            if len(source) == 1:
                values[k] = source[pick[0]].copy()
                continue
            if not all(np.isfinite(v).all() for v in source.values()):
                # A signal with gaps cannot be split into bands: it stays whole, on the slow band's pathway.
                skipped += 1
                values[k] = source[pick[0]].copy()
                continue
            parts = {p: split(v, fs) for p, v in source.items()}
            values[k] = sum(parts[p][j] for j, p in enumerate(pick))
        posture = paths[chosen.get((s, "Gyroscope", FIRST), PATHS[0])]["sensors"][s][
            "values"
        ]
        changes[s] = values | {k: posture[k].copy() for k in ("Orientation", "Angles")}
    return changes, skipped


def routed_trial(row, chosen):
    """The routed virtual IMU of one clip, rebuilt from its routes (about one second; the same numbers every time)."""
    ts, paths, _ = pathway_trials(row)
    changes, skipped = compose(paths, chosen, paths[PATHS[0]]["fs"])
    return ts, paths, replace(paths[PATHS[0]], changes), skipped


def compose_job(job):
    import warnings

    warnings.filterwarnings("ignore")
    row, chosen = job
    ts, paths, routed, skipped = routed_trial(row, chosen)
    # The task-specific model as Stage 10 exports it: the Stage 2 route in standing, the Stage 9 route elsewhere.
    # A reference row, stored with LK tracks; it stays LK whatever --tracker says (so do 'join' and the tables' fine_lk, join_lk).
    exported = (
        replace(ts["lk"], read(cache(2, row))["lk"])
        if row["task"] == "sway"
        else ts["lk"]
    )
    candidates = {
        "routed": routed,
        **paths,
        "join": replace(paths[PATHS[0]], read(cache(7, row))[0]),
        "exported": exported,
    }
    scores = pd.DataFrame(
        signal_scores({k: row[k] for k in CLIP_KEYS}, ts["real"], candidates)
    )
    return (
        scores,
        features(row, "routed", routed),
        dict(
            clip_id=row["clip_id"],
            units=len(chosen),
            off_default=int(sum(v != PATHS[0] for v in chosen.values())),
            skipped=skipped,
        ),
    )


def by_person(scores):
    """Per person: the median over that person's sensors and clips (the Stage 7 gate's summary)."""
    return (
        scores.groupby(["signal", "band", "task", "condition", "subject", "method"])
        .waveform_share.median()
        .unstack("method")
    )


def differences(table, method, others, draws=2000):
    """Mean over the task-conditions of the median over people, and its change against other methods.
    Interval: the people are drawn again with replacement, the same people in every task."""
    rows = []
    for (signal, name), g in table.groupby(level=["signal", "band"]):
        g = g.droplevel(["signal", "band"])
        people = np.array(sorted(g.index.get_level_values("subject").unique()))
        groups = g.index.droplevel("subject").unique()
        cols = list(g.columns)
        cube = np.full((len(groups), len(people), len(cols)), np.nan)
        for (task, cond, person), v in g.iterrows():
            cube[groups.get_loc((task, cond)), np.searchsorted(people, person)] = (
                v.to_numpy(float)
            )
        stat = lambda c: np.nanmedian(c, axis=1).mean(0)
        now = stat(cube)
        rng = np.random.default_rng(zlib.crc32(f"{signal}|{name}".encode()))
        boot = np.array(
            [
                stat(cube[:, rng.integers(len(people), size=len(people))])
                for _ in range(draws)
            ]
        )
        i = cols.index(method)
        for o in others:
            j = cols.index(o)
            d = boot[:, i] - boot[:, j]
            rows.append(
                dict(
                    signal=signal,
                    band=name,
                    method=method,
                    against=o,
                    people=len(people),
                    value=now[i],
                    other=now[j],
                    difference=now[i] - now[j],
                    lower=np.nanquantile(d, 0.025),
                    upper=np.nanquantile(d, 0.975),
                )
            )
    return pd.DataFrame(rows)


def clip_features(routed):
    """Per-clip feature values of every method, on the frozen feature list (as the Stage 7 gate reads them)."""
    raw = gate.clip_features()
    return pd.concat(
        [
            raw,
            routed.merge(raw[KEYS].drop_duplicates(), on=KEYS, validate="many_to_one"),
        ],
        ignore_index=True,
    )


def feature_table(raw):
    """Agreement with the worn sensor per feature and method, on the people and clips all methods share."""
    rows = []
    methods = ["baseline", "join_lk", "fine_lk", "exported", "routed"]
    for cohort in ["evaluation", "development"]:
        for (task, cond), g in raw[raw.cohort == cohort].groupby(["task", "condition"]):
            wide = g.pivot(
                index=["subject", "clip_id", *FEATURE_KEYS],
                columns="method",
                values="value",
            ).rename(columns={"standing_cal" if task == "sway" else "lk": "exported"})
            people = (
                wide.reindex(columns=["real", *methods])
                .dropna()
                .reset_index()
                .groupby(["subject", *FEATURE_KEYS])[["real", *methods]]
                .mean()
                .reset_index()
            )
            for key, f in people.groupby(FEATURE_KEYS):
                a = f["real"].to_numpy(float)
                for m in methods:
                    b = f[m].to_numpy(float)
                    score = agreement(a, b)
                    if len(a) and min(np.ptp(a), np.ptp(b)) == 0:
                        score["icc"] = np.nan
                    # Error in the feature's own units, as a share of the typical size of the worn value.
                    size = np.nanmean(np.abs(a)) if len(a) else np.nan
                    rows.append(
                        dict(cohort=cohort, task=task, condition=cond)
                        | dict(zip(FEATURE_KEYS, key))
                        | dict(method=m)
                        | score
                        | dict(
                            relative_error=score["mae"] / size if size > 0 else np.nan
                        )
                    )
    return pd.DataFrame(rows)


def pass_rule(raw, scores):
    """The Step 7 pass rule for the routed model, computed as the Stage 7 gate computes it for the join."""
    rows = []
    slow = scores.query(
        "cohort=='evaluation' and signal=='Accelerometer' and band=='slow'"
    )
    for (task, cond), g in raw.query("cohort=='evaluation'").groupby(
        ["task", "condition"]
    ):
        prior = "standing_cal" if task == "sway" else "lk"
        methods = ["real", "routed", "baseline", "join_lk", "fine_lk", prior]
        wide = g.pivot(
            index=["subject", "clip_id", *FEATURE_KEYS],
            columns="method",
            values="value",
        )
        people = (
            wide.reindex(columns=methods)
            .dropna()
            .reset_index()
            .groupby(["subject", *FEATURE_KEYS])[methods]
            .mean()
            .unstack(FEATURE_KEYS)
        )
        frozen = (
            wide.reindex(columns=["real", "routed", "tracks_frozen"])
            .dropna()
            .reset_index()
            .groupby(["subject", *FEATURE_KEYS])[["real", "routed", "tracks_frozen"]]
            .mean()
            .unstack(FEATURE_KEYS)
        )
        sg = (
            slow[(slow.task == task) & (slow.condition == cond)]
            .groupby(["subject", "method"])
            .waveform_share.median()
            .unstack()
        )
        for other, col, label in [
            ("baseline", "body", "3D body alone"),
            ("fine_lk", "tracks", "tracks alone"),
            ("tracks_frozen", "frozen", "tracks on a still body"),
            ("join_lk", "join", "weighted join (Stage 7)"),
            (prior, "exported", "task-specific route (exported)"),
        ]:
            for metric in ["feature_icc", "slow_acceleration"]:
                if metric == "feature_icc":
                    table = frozen if other == "tracks_frozen" else people
                    if not len(table):
                        continue
                    a, b, c = [
                        table[m].to_numpy(float) for m in ["real", "routed", other]
                    ]
                    ind = np.arange(len(a))

                    def statistic(i):
                        j, k = gate.icc_cols(a[i], b[i]), gate.icc_cols(a[i], c[i])
                        good = np.isfinite(j) & np.isfinite(k)
                        return (
                            np.median(j[good]) - np.median(k[good])
                            if good.any()
                            else np.nan
                        )
                else:
                    v = (sg["routed"] - sg[col]).dropna().to_numpy()
                    ind = np.arange(len(v))

                    def statistic(i):
                        return np.median(v[i])

                rng = np.random.default_rng(
                    zlib.crc32(f"{task}|{cond}|{metric}|{other}".encode())
                )
                change = statistic(ind)
                draws = [statistic(rng.choice(ind, len(ind))) for _ in range(2000)]
                lo, hi = np.nanquantile(draws, [0.025, 0.975])
                rows.append(
                    dict(
                        task=task,
                        condition=cond,
                        metric=metric,
                        against=label,
                        n=len(ind),
                        change=change,
                        lower=lo,
                        upper=hi,
                        worse=hi < 0,
                        better=lo > 0,
                    )
                )
    return pd.DataFrame(rows)


def tables():
    import warnings

    warnings.filterwarnings("ignore")
    units = read_units()
    routes = pd.read_csv(DIR / "routes.csv.gz", dtype={"sensor": str})
    picks = pd.read_csv(DIR / "choice.csv")
    if "has_standing" not in units:
        units["has_standing"] = False  # the two designs without the standing route
    rows = catalog().to_dict("records")
    batch = [read(DIR / "scores" / (r["clip_id"] + ".pkl")) for r in rows]
    scores = pd.concat([b[0] for b in batch if len(b[0])], ignore_index=True)
    feats = pd.concat([b[1] for b in batch if len(b[1])], ignore_index=True)
    log = pd.DataFrame([b[2] for b in batch])
    for name, save in [
        ("signals.pkl", scores.to_pickle),
        ("features.pkl", feats.to_pickle),
    ]:
        part = DIR / ("new_" + name)
        save(part)
        part.replace(DIR / name)
    summarize_signals(scores).to_csv(DIR / "signal_summary.csv", index=False)
    ev = scores[(scores.cohort == "evaluation") & scores.band.isin(REPORT)]
    # 1. The routed signal itself against the other signals.
    person = by_person(ev)
    person.groupby(
        level=["signal", "band", "task", "condition"]
    ).median().reset_index().to_csv(DIR / "waveform.csv", index=False)
    differences(person, "routed", [*PATHS, "join", "exported"]).to_csv(
        DIR / "waveform_differences.csv", index=False
    )
    # 2. The router alone: the score of the pathway each router picks, on the same units (no composing).
    u = units.merge(routes, on=UNIT, validate="one_to_one")
    share = u[["share_" + p for p in PATHS]].to_numpy(float)
    pick = lambda c: share[np.arange(len(u)), u[c].to_numpy(int)]
    names = {
        "route": "router, type chosen inside the training people",
        "route_movement": "router: movement only",
        "route_linear": "router: linear",
        "route_boosted": "router: boosted",
        "route_task": "task-specific choice among the same pathways",
        "route_perfect": "perfect router (needs the worn IMU)",
    }
    long = pd.concat(
        [
            u[[*CLIP_KEYS, "sensor", "signal", "band"]].assign(
                method=m, waveform_share=v
            )
            for m, v in [
                *[(p + " only", share[:, j]) for j, p in enumerate(PATHS)],
                *[(n, pick(c)) for c, n in names.items()],
            ]
        ]
    )
    chosen = by_person(long[long.cohort == "evaluation"])
    chosen.groupby(
        level=["signal", "band", "task", "condition"]
    ).median().reset_index().to_csv(DIR / "router_scores.csv", index=False)
    differences(
        chosen,
        names["route"],
        [
            names["route_task"],
            names["route_movement"],
            names["route_perfect"],
            "body only",
        ],
    ).to_csv(DIR / "router_differences.csv", index=False)
    # How well the score of the picked pathway predicts the score of the composed signal.
    made = (
        scores[(scores.method == "routed") & scores.band.isin(list(SCORED))][
            UNIT + ["waveform_share"]
        ]
        .assign(sensor=lambda d: d.sensor.astype(str))
        .merge(u[UNIT].assign(picked=pick("route")), on=UNIT)
    )
    # 3. What the router did.
    u.groupby(["cohort", "task", "condition", "signal", "band"]).apply(
        lambda g: pd.Series(
            dict(units=len(g), standing_route_exists=g.has_standing.mean())
            | {p: (g.route == j).mean() for j, p in enumerate(PATHS)}
        )
    ).reset_index().to_csv(DIR / "route_shares.csv", index=False)
    u.assign(part=u.sensor.map(PART)).groupby(
        ["cohort", "task", "condition", "signal", "part"]
    ).apply(
        lambda g: pd.Series(
            dict(units=len(g)) | {p: (g.route == j).mean() for j, p in enumerate(PATHS)}
        )
    ).reset_index().to_csv(DIR / "route_shares_by_part.csv", index=False)
    edges = np.log10(
        [1e-5, 0.001, 0.002, 0.004, 0.008, 0.016, 0.032, 0.064, 0.128, 0.256, 10]
    )
    u.assign(
        movement_m=pd.cut(
            u.mv,
            edges,
            labels=[
                f"{10**a * 1000:g}-{10**b * 1000:g} mm"
                for a, b in zip(edges[:-1], edges[1:])
            ],
        )
    ).groupby(["signal", "band", "movement_m"], observed=True).agg(
        units=("route", "size"),
        off_body=("route", lambda r: (r != 0).mean()),
        best_is_off_body=("route_perfect", lambda r: (r != 0).mean()),
    ).reset_index().to_csv(DIR / "route_by_movement.csv", index=False)
    # 4. Features: the standard scoreboard, the same-support table and the pass rule.
    scoreboard(feats, DIR, ("real", "baseline", "lk"))
    raw = clip_features(feats)
    table = feature_table(raw)
    table.to_csv(DIR / "features_by_method.csv", index=False)
    table.assign(
        icc75=table.icc.ge(0.75), icc50=table.icc.ge(0.5), rho70=table.rho.ge(0.7)
    ).groupby(["cohort", "task", "condition", "method"]).agg(
        features=("icc", "size"),
        icc_at_least_075=("icc75", "sum"),
        icc_at_least_05=("icc50", "sum"),
        rank_at_least_07=("rho70", "sum"),
        median_icc=("icc", "median"),
        median_rank=("rho", "median"),
        median_relative_error=("relative_error", "median"),
    ).reset_index().to_csv(DIR / "feature_counts.csv", index=False)
    rule = pass_rule(raw, scores)
    rule.to_csv(DIR / "gate.csv", index=False)
    n_eval = units[units.cohort == "evaluation"].subject.nunique()
    checks = dict(
        units=len(units),
        clips=len(rows),
        clips_with_units=int(units.clip_id.nunique()),
        evaluation_people=int(units[units.cohort == "evaluation"].subject.nunique()),
        development_people=int(units[units.cohort == "development"].subject.nunique()),
        every_unit_routed_once=bool(len(u) == len(units)),
        routers_trained_without_the_routed_person=bool(
            (
                picks.training_people
                == np.where(picks.routed.str.contains(","), n_eval, n_eval - 1)
            ).all()
        ),
        units_off_the_default=int((u.route != 0).sum()),
        signals_kept_whole_because_of_gaps=int(log.skipped.sum()),
        picked_vs_composed_score_median_abs_difference=float(
            (made.waveform_share - made.picked).abs().median()
        ),
        picked_vs_composed_score_correlation=float(
            np.corrcoef(made.waveform_share, made.picked)[0, 1]
        ),
    )
    (DIR / "checks.json").write_text(json.dumps(checks, indent=2) + "\n")
    print(json.dumps(checks, indent=2))
    print(
        rule.groupby(["task", "condition"])
        .agg(
            comparisons=("worse", "size"),
            worse=("worse", "sum"),
            better=("better", "sum"),
        )
        .to_string()
    )


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    DIR.mkdir(parents=True, exist_ok=True)
    every = ["--standing"] * FOUR + ["--pathways", "--route", "--compose", "--tables"]
    steps = [s for s in every if s in sys.argv] or every
    rows = catalog().to_dict("records")
    if "--standing" in steps:
        standing_route(rows)
    if "--pathways" in steps:
        with ProcessPoolExecutor(WORKERS) as pool:
            out = []
            for i, res in enumerate(pool.map(pathways_job, rows)):
                out.append(res)
                if (i + 1) % 40 == 0:
                    print(i + 1, "clips: pathways", flush=True)
        units = unit_table(
            pd.concat([s for s, _ in out if len(s)], ignore_index=True),
            pd.concat([r for _, r in out if len(r)], ignore_index=True),
        )
        part = DIR / "new_units.csv.gz"
        units.to_csv(part, index=False, compression="gzip")
        part.replace(DIR / "units.csv.gz")
        print(
            len(units),
            "units,",
            units.clip_id.nunique(),
            "clips,",
            units.subject.nunique(),
            "people",
            flush=True,
        )
    if "--route" in steps:
        units = read_units()
        protocol = dict(
            written=time.strftime("%Y-%m-%d %H:%M:%S"),
            tracker=TRACKER,
            track_folder=str(
                TRACKS
                or "stored tracks (LK computed on the fly; neural tracks of Stage 3/4-5/9)"
            ),
            design="four pathways, one decision per sensor and signal type (third design, exploratory)"
            if FOUR
            else "one decision per sensor and signal type (second design, exploratory)"
            if WHOLE
            else "one decision per sensor, signal type and band (declared)",
            pathways=PATHS,
            default=PATHS[0],
            signals=SIGNALS,
            loss_bands=SCORED,
            loss="1 - waveform_share, clipped to [0, %g]" % router.CLIP
            + (" + |ln(size ratio)|, clipped to [0, %g]" % router.CLIP) * SIZED,
            decision="one per sensor: predicted loss summed over its signal types"
            if JOINT
            else "one per sensor and signal type"
            if WHOLE
            else "one per sensor, signal type and band",
            inputs=INPUTS,
            router_types=router.KINDS,
            inner_folds=router.FOLDS,
            outer="leave one person out over the evaluation people; development people routed by the router of all evaluation people",
            evaluation_people=sorted(
                units[units.cohort == "evaluation"].subject.unique()
            ),
            development_people=sorted(
                units[units.cohort == "development"].subject.unique()
            ),
            pathway_settings=str(STAGES[7] / "noise_model.json"),
            sha256={
                p.name: sha(p)
                for p in [
                    Path(__file__),
                    Path(router.__file__),
                    STAGES[7] / "noise_model.json",
                    STAGE_CODE[7] / "fuse_body_and_tracks.py",
                    DIR / "units.csv.gz",
                    *(
                        [
                            STAGE_CODE[2] / "estimate_tracking_noise.py",
                            STAGES[2] / "calibration.csv",
                            STAGES[2] / "single_camera_noise_settings.csv",
                            Path(__file__).with_name("standing_inputs.py"),
                        ]
                        if FOUR
                        else []
                    ),
                ]
            },
            commit=subprocess.run(
                ["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ROOT
            ).stdout.strip(),
        )
        (DIR / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
        routes, picks = route_all(units)
        routes.to_csv(DIR / "routes.csv.gz", index=False, compression="gzip")
        picks.to_csv(DIR / "choice.csv", index=False)
        print(
            picks.groupby(["signal", "band"])
            .chosen.value_counts()
            .unstack(fill_value=0)
            .to_string(),
            flush=True,
        )
    if "--compose" in steps:
        routes = pd.read_csv(DIR / "routes.csv.gz", dtype={"sensor": str})
        chosen = {
            c: dict(zip(zip(g.sensor, g.signal, g.band), g.pathway))
            for c, g in routes.groupby("clip_id")
        }
        with ProcessPoolExecutor(WORKERS) as pool:
            for i, (row, res) in enumerate(
                zip(
                    rows,
                    pool.map(
                        compose_job, [(r, chosen.get(r["clip_id"], {})) for r in rows]
                    ),
                )
            ):
                dump(DIR / "scores" / (row["clip_id"] + ".pkl"), res)
                if (i + 1) % 40 == 0:
                    print(i + 1, "clips: routed signal", flush=True)
    if "--tables" in steps:
        tables()


if __name__ == "__main__":
    main()
