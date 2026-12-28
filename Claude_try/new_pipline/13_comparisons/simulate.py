"""Rebuild motion variants and run either original simulator at the paper timestamps."""

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache, partial
from pathlib import Path
from unittest.mock import patch

import numpy as np
import resim
import torch
import vimu
from scipy.spatial.transform import Rotation

from study import BODY, PRIVATE, cohort, folder, write_npz


@lru_cache(None)
def smoother():
    sys.path.insert(0, str(PRIVATE / "smoothnet/lib/models"))
    from smoothnet import SmoothNet

    model = SmoothNet(32, 32, hidden_size=512, res_hidden_size=16, num_blocks=1)
    state = torch.load(
        PRIVATE / "106MnTXFLfMlJ2W7Fvw2vAlsUuQFdUe6k.part", map_location="cpu", weights_only=True
    )
    model.load_state_dict(state["state_dict"], strict=True)
    return model.eval()


@torch.inference_mode()
def smooth(m):
    """Apply the same temporal network independently to all channels, in the authors' 6D convention."""
    t = m["translation"]
    n = len(t)
    matrices = Rotation.from_rotvec(m["rotations"].reshape(-1, 3)).as_matrix()
    data = np.column_stack([matrices[:, :, :2].reshape(n, -1), t - t.mean(0)])
    x = torch.tensor(data, dtype=torch.float32)
    pred = smoother()(x.unfold(0, 32, 1)).numpy().transpose(0, 2, 1)
    total = np.zeros_like(data)
    weight = np.zeros((n, 1))
    for k in range(32):
        total[k : k + len(pred)] += pred[:, k]
        weight[k : k + len(pred)] += 1
    sm = total / weight
    a, b = sm[:, :-3].reshape(-1, 3, 2).transpose(2, 0, 1)
    a /= np.linalg.norm(a, axis=-1, keepdims=True)
    b -= np.sum(a * b, axis=-1, keepdims=True) * a
    b /= np.linalg.norm(b, axis=-1, keepdims=True)
    mat = np.stack([a, b, np.cross(a, b)], axis=-1)
    rot = Rotation.from_matrix(mat).as_rotvec().reshape(n, 22, 3)
    return dict(m, rotations=rot, translation=sm[:, -3:] + t.mean(0))


def imusim(clip, motion):
    from imusim.environment.base import Environment
    from imusim.environment.gravity import ConstantGravitationalField
    from imusim.simulation.base import Simulation
    from sensor_reconstruction.baselines.vsmp_imu.method_a import (
        imusim_backend as backend,
    )

    # Filter the same native 30 Hz quaternions and translation as the WIMUSim arm.
    # Invert the study's z-up permutation before calling the y-up adapter.
    k = resim.kinematics({**clip, **{"mot_" + a: b for a, b in motion.items()}}, cutoff=6.0, native=True)
    pos = k["joints"].swapaxes(0, 1) @ resim.WORLD_FROM_SMPL
    glob = resim.WORLD_FROM_SMPL.T @ np.stack([r.as_matrix() for r in k["glob"]], axis=1)
    env = Environment(gravitationalField=ConstantGravitationalField(9.80665))
    with patch("imusim.simulation.base.Simulation", partial(Simulation, seed=2026, environment=env)):
        sensors, bounds = backend.simulate(
            pos, glob, motion["rest"], motion["parents"], motion["times"], clip["video_t"]
        )
    assert bounds[0] <= clip["video_t"][0] and clip["video_t"][-1] <= bounds[1]
    return {
        a: np.stack([sensors[i][b] for i in vimu.SITES])
        for a, b in zip(
            ("acc", "gyr", "quat", "pos"), ("acceleration", "gyroscope", "orientation", "position")
        )
    }


def wimusim(clip, motion, row):
    from compare import readings

    with np.load(Path(row["simulated_imu"]).parent / "kinematics.npz") as d:
        target = d["times"]
    return readings({**clip, **{"mot_" + a: b for a, b in motion.items()}}, 6.0, target)


def one(job):
    name, row = job
    cid = row["clip_id"]
    out = folder(name) / f"{cid}.npz"
    with np.load(vimu.CACHE / out.name) as d:
        c = {k: d[k] for k in ["fs", "video_t", "t"]}
        motion = {k[4:]: d[k] for k in d if k.startswith("mot_")}
    if name in ["wham", "ws", "wsi"]:
        with np.load(PRIVATE / "world" / out.name) as d:
            np.testing.assert_array_equal(motion["times"], d["times"])
            motion = dict(d)
    if name in ["gs", "ws", "wsi"]:
        motion = smooth(motion)
    if name == "hi":
        pre = torch.load(BODY / "htd" / cid / "opt_results.pt", map_location="cpu", weights_only=False)
        np.testing.assert_array_equal(pre["frame_indices"], np.arange(len(motion["times"])))
        p = pre["smpl_params_global_optimized"]
        rotations = torch.cat([p["global_orient"].reshape(-1, 3), p["body_pose"].reshape(-1, 63)], 1)
        motion.update(
            translation=p["transl"].numpy().reshape(-1, 3).astype(float),
            rotations=rotations.numpy().reshape(-1, 22, 3).astype(float),
        )
    signals = imusim(c, motion) if name in ["hi", "wsi"] else wimusim(c, motion, row)
    assert all(
        np.isfinite(v).all() and v.shape == (15, len(c["t"]), 4 if a == "quat" else 3)
        for a, v in signals.items()
    )
    np.testing.assert_allclose(np.linalg.norm(signals["quat"], axis=-1), 1.0, atol=2e-5)
    write_npz(out, **signals)
    return name


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("arms", nargs="+", choices=["gs", "hi", "wham", "ws", "wsi"])
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--limit", type=int)
    p.add_argument("--wait", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(2026)
    rows = cohort().to_dict("records")
    start = last = time.monotonic()
    if set(args.arms) & {"gs", "ws", "wsi"}:
        smoother()
    if set(args.arms) & {"wham", "ws", "gs"}:
        import compare  # noqa: F401  Load before forking the simulation workers.
    with ProcessPoolExecutor(args.workers) as pool:
        while True:
            todo = []
            pending = 0
            for row in rows:
                f = row["clip_id"] + ".npz"
                for name in args.arms:
                    if (folder(name) / f).is_file():
                        continue
                    if name in ["wham", "ws", "wsi"] and not (PRIVATE / "world" / f).is_file():
                        pending += 1
                    else:
                        todo.append((name, row))
            if not todo:
                if not pending or not args.wait:
                    break
                if time.monotonic() - last > 360:
                    raise RuntimeError("WHAM queue stalled")
                time.sleep(5)
                continue
            for i, n in enumerate(pool.map(one, todo[: args.limit]), start=1):
                last = time.monotonic()
                if i % 25 == 0 or i == len(todo) or args.limit:
                    print(f"{i}/{len(todo)} {n} pending={pending} elapsed={last - start:.1f}s", flush=True)
            if args.limit:
                break
