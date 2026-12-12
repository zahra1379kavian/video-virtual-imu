"""Separate visual components (icons) for the method overview figure of the report (Layout A: one pipeline strip).

Nothing is assembled here. Every component is one file pair (SVG + 1200 dpi PNG, transparent background) in
/home/zkavian/DL_project_report/icons/. Words are left out of the components on purpose (only mathematical symbols),
so the wording of the pipeline can still change when the figure is put together.

Run of the paper: paper/model.py (four candidates, AllTracker, one routing choice per sensor AND signal type,
loss = share of the worn 0.1-6 Hz waveform not explained, 35 evaluation people, each routed by the other 34).

Everything drawn from data comes from ONE clip, picked by a rule (not by eye):
  standing with eyes closed, evaluation participant, where
    * all 30 routing choices (15 sensors x accelerometer/gyroscope) are learned ones (no "insufficient track support"),
    * the routing model of that participant's fold is the one-input monotone model for both signal types
      (so the learned function can be drawn as a curve),
    * the lumbar accelerometer and gyroscope are both routed to the inverted-pendulum candidate and that candidate is
      also the best one against the worn sensor,
    * at least three cameras see the person,
  and among those the clip whose shares of the four candidates are closest to all eyes-closed evaluation clips.

Real (from the stored outputs of the paper run):
  body mesh            SMPL-X vertices from the GVHMR pose of the middle video frame (motion.npz + SMPLX_NEUTRAL),
                       placed on the stored joints (kinematics.npz) and scaled to the person's height
  sensor sites         the 15 virtual sensor positions of that frame
  camera views         the mesh through a pinhole camera fitted to each view's RTMW landmarks of that frame (drawing only;
                       the method itself uses weak-perspective image axes, which do not line up well enough to draw)
  tracked regions      capsules at the RTMW landmarks of that frame, with the radius and length the tracker uses, inside the
                       square crop the tracker reads; drawn for the camera whose landmarks the body fits best
  site trajectory      AllTracker displacement of the lumbar region, camera motion removed, 0.1-2 Hz (pipeline `integrated`)
  candidate waveforms  lumbar accelerometer and gyroscope of the four candidates and the worn sensor, 0.1-6 Hz,
                       each candidate turned to the worn axes by one rotation fitted on the clip (no gain)
  routing function     the fitted model of that fold: predicted loss change of every candidate against the body-model
                       candidate as a function of the movement of the sensor site on the 3D body
  routing choices      routes.csv.gz of the paper run for that clip
Schematic (drawn, not measured): the four mechanism pictograms, the selector switch, the points inside a tracked region
(the run stores one median displacement per region, not the single points), the sensor glyph.

Names used for the candidates (my proposal for the paper's wording; the files are numbered 1-4 so names can change):
  1 body-model kinematics            b = p'' ,        R = R
  2 residual-corrected kinematics    b = p'' + u'' ,  R = Q R        (u from the reprojection residual of the tracks)
  3 track-driven kinematics          b = u'' ,        R = Q Rbar     (pose held static)
  4 inverted-pendulum tilt           b = 0 ,          R = Rbar Q(theta),  theta = gamma d / h

Run from method1_fixed/:
    OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 ../../../../.venv/bin/python -B main_figures/prepare_method_overview_components.py build   (about 5 min)
    ../../../../.venv/bin/python -B main_figures/prepare_method_overview_components.py draw                                             (about 1 min)
Cache: main_figures/overview_icons/ (data npz, routing table, meta.json, draw_notes.json with scales and sizes).
The drawing code is in draw_method_overview_components.py.
draw_method_overview.py assembles the components into the figure (DL_project_report/figures/fig1_method_overview.svg, .pdf).
"""

from study_paths import FIGURE_OUTPUT

from study_paths import STUDY_STORE

from pathlib import Path
import json
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
WORK = FIGURE_OUTPUT / "overview_components"
DATA = WORK / "overview_icons_data.npz"
ICONS = WORK / "icons"
SMPLX = STUDY_STORE / "checkpoints/body_models/smplx/SMPLX_NEUTRAL.npz"
PATHS = [
    "body",
    "tracks",
    "frozen",
    "tilt",
]  # candidate 1-4, as paper/model.py stores them
SIGNALS = ["Accelerometer", "Gyroscope"]
SENSOR = "6360"  # lumbar
SECONDS = 20.0


def read_design(path):
    import pickle

    with open(path, "rb") as f:
        _, x, losses = pickle.load(f)
    return x, losses


def smplx_body(betas, rotvec):
    """SMPL-X vertices, the 22 body joints and the faces for one pose (model frame, mesh units)."""
    from scipy.spatial.transform import Rotation

    d = np.load(SMPLX, allow_pickle=True)
    v = d["v_template"] + d["shapedirs"][:, :, : len(betas)] @ betas.astype(float)
    J = d["J_regressor"] @ v
    pose = np.zeros((55, 3))
    pose[:22] = rotvec
    pose[25:40] += d["hands_meanl"].reshape(15, 3)
    pose[40:55] += d["hands_meanr"].reshape(
        15, 3
    )  # relaxed hands (GVHMR gives no fingers)
    R = Rotation.from_rotvec(pose).as_matrix()
    v = v + d["posedirs"] @ (R[1:] - np.eye(3)).ravel()
    parents = d["kintree_table"][0].astype(np.int64)
    parents[0] = -1
    G = np.zeros((55, 4, 4))
    for j in range(55):
        T = np.eye(4)
        T[:3, :3] = R[j]
        T[:3, 3] = J[j] - (J[parents[j]] if j else 0)
        G[j] = T if j == 0 else G[parents[j]] @ T
    joints = G[:22, :3, 3].copy()
    for j in range(55):
        G[j, :3, 3] -= G[j, :3, :3] @ J[j]
    T = np.einsum("vj,jab->vab", d["weights"], G)
    return (
        np.einsum("vab,vb->va", T[:, :3, :3], v) + T[:, :3, 3],
        joints,
        d["f"].astype(np.int64),
    )


def kabsch(a, b):
    """Rotation and translation that carry the points a onto b (least squares, no scale)."""
    ca, cb = a.mean(0), b.mean(0)
    u, _, vt = np.linalg.svd((a - ca).T @ (b - cb))
    s = np.diag([1, 1, np.sign(np.linalg.det(vt.T @ u.T))])
    rot = vt.T @ s @ u.T
    return rot, cb - rot @ ca


def build():
    from concurrent.futures import ProcessPoolExecutor
    from types import SimpleNamespace
    import warnings
    import cv2
    import pandas as pd

    warnings.filterwarnings("ignore")
    sys.path.insert(0, str(ROOT / "study"))
    import reconstruct_virtual_imus as m

    p = m.p
    from motion import integrated, INDEX
    from shared.inputs import PARTS, torso_size
    from shared.tracking import centers
    from walking_reconstruction.walking import view_geometry

    assert m.PATHS == PATHS and m.SIGNALS == SIGNALS

    cat = m.catalog(True)
    by = cat.set_index("clip_id")
    routes = pd.read_csv(m.OUT / "routes.csv.gz", dtype={"sensor": str})

    # ---- routing table of every clip (video-only inputs + real loss of every candidate)
    table = WORK / "router_table.pkl"
    if table.exists():
        train, video = pd.read_pickle(table)
    else:
        with ProcessPoolExecutor(10) as pool:
            parts = list(
                pool.map(
                    read_design,
                    [m.OUT / "work" / (c + ".pkl") for c in cat.clip_id],
                    chunksize=8,
                )
            )
        train = pd.concat(
            [x.merge(losses, on="sensor") for x, losses in parts], ignore_index=True
        )
        video = pd.concat(
            [x.assign(signal=s) for x, _ in parts for s in SIGNALS], ignore_index=True
        )
        pd.to_pickle((train, video), table)
    people = sorted(set(cat[cat.cohort == "evaluation"].subject))
    assert len(people) == 35

    # ---- the clip, by the rule in the docstring
    ec = routes[
        (routes.cohort == "evaluation")
        & (routes.task == "sway")
        & (routes.condition == "eyes_closed")
    ]
    share = lambda g: (
        g.groupby("signal")
        .pathway.value_counts(normalize=True)
        .unstack()
        .reindex(index=SIGNALS, columns=PATHS)
        .fillna(0)
        .to_numpy()
    )
    overall = share(ec)
    rows = []
    for cid, g in ec.groupby("clip_id"):
        loss = train[train.clip_id == cid].set_index(["sensor", "signal"])[
            ["L_" + q for q in PATHS]
        ]
        lumbar = all(
            g[(g.sensor == SENSOR) & (g.signal == s)].pathway.iloc[0] == "tilt"
            and (SENSOR, s) in loss.index
            and loss.loc[(SENSOR, s)].idxmin() == "L_tilt"
            for s in SIGNALS
        )
        _, frames = m.cameras(by.loc[cid].to_dict() | dict(clip_id=cid))
        rows.append(
            dict(
                clip_id=cid,
                distance=float(np.abs(share(g) - overall).sum()),
                learned=bool((g.router == "movement").all()) and len(g) == 30,
                lumbar=lumbar,
                views=len(frames),
            )
        )
    rows = pd.DataFrame(rows)
    ok = rows[rows.learned & rows.lumbar & (rows.views >= 3)].sort_values(
        ["distance", "clip_id"]
    )
    clip_id = ok.clip_id.iloc[0]
    row = by.loc[clip_id].to_dict() | dict(clip_id=clip_id)
    mine = ec[ec.clip_id == clip_id]
    choice = {
        s: mine[mine.signal == s]
        .set_index("sensor")
        .pathway.reindex(m.SITES)
        .map(PATHS.index)
        .to_numpy(int)
        for s in SIGNALS
    }
    print(
        "clip",
        clip_id,
        "of",
        len(ok),
        "eligible;",
        {s: np.bincount(c, minlength=4).tolist() for s, c in choice.items()},
    )

    # ---- the routing model of this participant's fold, refitted exactly as paper/model.py route_fold does
    held, training = row["subject"], sorted(set(people) - {row["subject"]})
    grid = np.linspace(train.mv.quantile(0.001), train.mv.quantile(0.999), 600)
    curves, predicted, kinds, mv = {}, {}, {}, {}
    for s in SIGNALS:
        tr = train[(train.signal == s) & train.subject.isin(training)]
        te = (
            video[(video.signal == s) & (video.clip_id == clip_id)]
            .set_index("sensor")
            .reindex(m.SITES)
            .reset_index()
        )
        kind, risk = m.router.choose_kind(tr, m.INPUTS, PATHS)
        predict = m.router.fit(kind, tr, m.INPUTS, PATHS)
        pred = predict(te)
        pred[~te.tilt_supported.to_numpy(bool), PATHS.index("tilt") - 1] = 0.0
        assert kind == "movement" and (m.router.route(pred) == choice[s]).all(), (
            "refit does not reproduce the stored routes"
        )
        curves[s] = predict(pd.DataFrame(dict(mv=grid)))
        predicted[s] = pred
        kinds[s] = kind
        mv[s] = te.mv.to_numpy(float)
    moving = train[train.subject.isin(people) & (train.task != "sway")].mv
    standing = train[train.subject.isin(people) & (train.task == "sway")].mv
    ranges = dict(
        standing=np.quantile(standing, [0.025, 0.5, 0.975]).tolist(),
        moving=np.quantile(moving, [0.025, 0.5, 0.975]).tolist(),
    )

    # ---- waveforms of the lumbar sensor: worn and the four candidates, 0.1-6 Hz, worn axes
    signals, _, losses = p.read(m.OUT / "work" / (clip_id + ".pkl"))
    base, real = p.original(row), p.original(row, "real")
    fs = float(base["fs"])
    waves = {}
    for s in SIGNALS:
        worn = real["sensors"][SENSOR]
        vals = [worn["values"][s], *[signals[q][SENSOR][s] for q in PATHS]]
        support = (
            real["valid"]
            & worn["valid"]
            & base["valid"]
            & base["sensors"][SENSOR]["valid"]
        )
        sl = p.longest(support & np.isfinite(np.stack(vals)).all((0, 2)))
        w = p.band(np.stack([a[sl] for a in vals], axis=1), fs, 0.1, 6.0)
        n = int(SECONDS * fs)
        start = (len(w) - n) // 2
        out = [w[:, 0]]
        for k in range(1, 5):  # one rotation onto the worn axes, no gain
            a, _, b = np.linalg.svd(w[:, k].T @ w[:, 0])
            a[:, -1] *= np.sign(np.linalg.det(a @ b))
            out.append(w[:, k] @ (a @ b))
        waves[s] = np.stack(out)[
            :, start : start + n
        ]  # (worn + 4 candidates, samples, 3 axes)
    gravity = real["sensors"][SENSOR]["values"]["Accelerometer"][
        np.isfinite(real["sensors"][SENSOR]["values"]["Accelerometer"]).all(1)
    ].mean(0)
    real_loss = (
        losses.set_index(["sensor", "signal"])
        .loc[[(SENSOR, s) for s in SIGNALS]]
        .to_numpy(float)
    )

    # ---- body: SMPL-X mesh of the middle video frame on the stored joints, in the person's metres
    raw, kin = m.fusion.body(row)
    scale = row["height_m"] / row["mesh_height_m"]
    with np.load(Path(row["clip"]) / "simulation/motion.npz") as f:
        frame = len(f["times"]) // 2
        t_mid, betas, rotvec = (
            float(f["times"][frame]),
            f["betas"],
            f["rotations"][frame],
        )
    k_mid = int(np.argmin(np.abs(raw["times"] - t_mid)))
    verts, joints, faces = smplx_body(betas, rotvec)
    rot, shift = kabsch(joints, raw["joints"][k_mid])
    residual = float(np.abs(joints @ rot.T + shift - raw["joints"][k_mid]).max())
    assert residual < 0.005, (
        f"mesh joints are {residual:.4f} m away from the stored joints"
    )
    verts = (verts @ rot.T + shift) * scale
    sites = np.stack([kin[s + "_position"][k_mid] for s in m.SITES])
    site_path = kin[SENSOR + "_position"] - np.median(kin[SENSOR + "_position"], axis=0)

    # ---- cameras: fitted image axes, landmarks of that frame, tracked regions, lumbar trajectory
    root, frames = m.cameras(row)
    views = []
    for v in p.view_data(
        row, [SimpleNamespace(**d) for d in frames.to_dict("records")], root
    ):
        r = v["row"]
        geo = view_geometry(row, v, raw)
        if geo is None:
            continue
        i = int(np.argmin(np.abs(v["t"] - t_mid)))
        xy = v["xy"][i]
        reader = cv2.VideoCapture(
            r.source_video, cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1]
        )
        size = [
            reader.get(cv2.CAP_PROP_FRAME_WIDTH),
            reader.get(cv2.CAP_PROP_FRAME_HEIGHT),
        ]
        reader.release()
        # regions exactly as stage_9.tracking.track + stage_0.tracking.seed place them (in the 320-pixel crop), back in image pixels
        with np.load(m.TRACKING / (r.view_id + ".npz")) as src:
            idx, tt, tfs, moved = (
                src["indices"],
                src["times"],
                float(src["fps"]),
                src["alltracker"].astype(float),
            )
        coords = v["xy"][idx]
        span = np.nanmedian(torso_size(coords))
        pts = coords[np.isfinite(coords).all(2)]
        low, high = np.percentile(pts, [0.5, 99.5], axis=0)
        width = int(np.clip(max((high - low).max() * 1.19, 3.45 * span), 128, 3000))
        crop_origin = np.rint((high + low - width) / 2)
        zoom = 320 / width
        origin, vector = centers(xy)
        trunk = np.nan_to_num(torso_size(xy[None])[0] * zoom, nan=100.0)
        radius = (
            np.array([max(6, min(60, trunk * PARTS[s][3])) for s in m.SITES]) / zoom
        )
        length = (
            np.array([0.24 * min(np.linalg.norm(u) * zoom, trunk) for u in vector])
            / zoom
        )
        unit = vector / np.maximum(np.linalg.norm(vector, axis=1, keepdims=True), 1e-9)
        # lumbar trajectory in the image, camera motion removed (pipeline.view_paths)
        shake = np.cumsum(np.nan_to_num(v["background"]), axis=0)[idx]
        step = moved[:, INDEX[SENSOR]] - np.diff(shake, axis=0, prepend=shake[:1])
        good = np.isfinite(step).all(1)
        path = integrated(np.where(good[:, None], step, np.nan), tfs, 2.0)
        views.append(
            dict(
                camera=r.camera,
                axes=geo["axes"],
                pix=float(np.median(geo["factors"])),
                xy=xy,
                size=size,
                crop=[*crop_origin, width],
                origin=origin,
                unit=unit,
                radius=radius,
                length=length,
                track_t=tt,
                track=path,
                height_px=float(r.height_px),
            )
        )
    assert len(views) >= 3
    reference = [v["camera"] for v in views].index(row["reference_camera"])

    meta = dict(
        clip_id=clip_id,
        subject=held,
        eligible_clips=int(len(ok)),
        distance=float(ok.distance.iloc[0]),
        sensor=SENSOR,
        band_hz=[0.1, 6.0],
        seconds=SECONDS,
        sampling_rate_hz=fs,
        cameras=[v["camera"] for v in views],
        reference_camera=row["reference_camera"],
        pixels_per_metre=[v["pix"] for v in views],
        router_kind=kinds,
        training_people=len(training),
        eyes_closed_shares={
            s: overall[i].round(3).tolist() for i, s in enumerate(SIGNALS)
        },
        clip_choices={s: np.bincount(choice[s], minlength=4).tolist() for s in SIGNALS},
        lumbar_movement_mm=float(
            1000 * 10 ** mv["Accelerometer"][m.SITES.index(SENSOR)]
        ),
        lumbar_predicted={
            s: [0.0, *predicted[s][m.SITES.index(SENSOR)].round(4).tolist()]
            for s in SIGNALS
        },
        lumbar_real_loss={
            s: real_loss[i].round(3).tolist() for i, s in enumerate(SIGNALS)
        },
        movement_mm_2_5_50_97_5={
            k: (1000 * 10 ** np.array(v)).round(3).tolist() for k, v in ranges.items()
        },
        worn_gravity_axes=gravity.round(2).tolist(),
        mesh_joint_residual_m=residual,
        height_m=float(row["height_m"]),
        sites=m.SITES,
    )
    WORK.mkdir(parents=True, exist_ok=True)
    arrays = dict(
        verts=verts.astype(np.float32),
        faces=faces.astype(np.int32),
        joints=(raw["joints"][k_mid] * scale).astype(np.float32),
        sites=sites,
        site_path=site_path[::4].astype(np.float32),
        grid=grid,
        reference=reference,
        **{f"curves_{s}": curves[s] for s in SIGNALS},
        **{f"predicted_{s}": predicted[s] for s in SIGNALS},
        **{f"mv_{s}": mv[s] for s in SIGNALS},
        **{f"choice_{s}": choice[s] for s in SIGNALS},
        **{f"waves_{s}": waves[s] for s in SIGNALS},
        t=np.arange(int(SECONDS * fs)) / fs,
    )
    for i, v in enumerate(views):
        for k in (
            "axes",
            "xy",
            "size",
            "crop",
            "origin",
            "unit",
            "radius",
            "length",
            "track_t",
            "track",
        ):
            arrays[f"view{i}_{k}"] = np.asarray(v[k], float)
    np.savez_compressed(DATA, meta=json.dumps(meta), **arrays)
    (WORK / "meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    step = sys.argv[1] if len(sys.argv) > 1 else "draw"
    if step == "build":
        WORK.mkdir(parents=True, exist_ok=True)
        build()
    else:
        from draw_method_overview_components import draw

        draw()
