"""WHAM on the paper's exact visual inputs, using the official static-camera forward path."""

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import vimu
import yaml
from scipy.spatial.transform import Rotation

from study import PRIVATE, cohort, write_npz

WHAM = PRIVATE / "wham"
OUTPUT = PRIVATE / "world"
sys.path[:0] = [str(WHAM), str(PRIVATE / "deps")]
from hmr4d.network.hmr2 import HMR2A_CKPT
from hmr4d.network.hmr2.utils.geometry import rot6d_to_rotmat
from lib.data.datasets.dataset_custom import CustomDataset
from lib.models import build_body_model
from lib.models.wham import Network


def load_models():
    global decoder, dataset, network
    os.chdir(WHAM)
    torch.set_num_threads(1)
    torch.manual_seed(2026)
    torch.backends.mkldnn.enabled = False
    # The WHAM demo uses HMR2.0a. Only its first-frame SMPL readout is needed
    # because the retained features are the output of the same transformer.
    state = torch.load(HMR2A_CKPT, map_location="cpu")["state_dict"]
    decoder = {
        k.split("smpl_head.")[1]: v.clone()
        for k, v in state.items()
        if k.startswith(("smpl_head.decpose.", "smpl_head.decshape.", "smpl_head.init_"))
    }
    del state
    dataset = CustomDataset(SimpleNamespace(DEVICE="cpu"), {}, None, 1, 1, 30)
    network = Network(
        build_body_model("cpu"),
        d_feat=1024,
        **yaml.safe_load(Path("configs/yamls/model_base.yaml").read_text()),
    )
    ckpt = torch.load(PRIVATE / "19qkI-a6xuwob9_RFNSPWf1yWErwVVlks.part", map_location="cpu")["model"]
    skip = {
        "smpl.body_pose",
        "smpl.betas",
        "smpl.global_orient",
        "smpl.J_regressor_extra",
        "smpl.J_regressor_eval",
    }
    missing, unexpected = network.load_state_dict(
        {k: v for k, v in ckpt.items() if k not in skip}, strict=False
    )
    assert set(missing) <= skip and not unexpected, (missing, unexpected)
    network.eval()


def inputs(row):
    if isinstance(row.motion_source, str):
        path = PRIVATE / "inputs" / Path(row.motion_source).name
        with np.load(path) as d:
            return [torch.from_numpy(d[k]) for k in ("kp2d", "bbx_xys", "f_imgseq", "K_fullimg")]
    d = Path(row.clip) / "gvhmr"

    def load(name):
        return torch.load(d / name, map_location="cpu")

    return [
        load("preprocess/vitpose.pt"),
        load("preprocess/bbx.pt")["bbx_xys"],
        load("preprocess/vit_features.pt"),
        load("hmr4d_results.pt")["K_fullimg"],
    ]


@torch.inference_mode()
def run(row):
    out = OUTPUT / (row.clip_id + ".npz")
    kp, box, feat, K = inputs(row)
    n = len(feat)
    with np.load(vimu.CACHE / out.name) as clip:
        times = clip["mot_times"]
    assert n == len(kp) == len(box) == len(times)
    np.testing.assert_allclose(np.diff(times), 1 / 30, atol=1e-5)
    assert feat.shape == (n, 1024) and kp.shape == (n, 17, 3)
    assert torch.isfinite(feat).all() and torch.isfinite(kp).all()
    assert (K == K[0]).all()

    def head(layer, initial):
        return (
            torch.nn.functional.linear(feat[:1], decoder[layer + ".weight"], decoder[layer + ".bias"])
            + decoder[initial]
        )

    rot = rot6d_to_rotmat(head("decpose", "init_body_pose")).view(1, 24, 3, 3)
    # WHAM stores square side lengths in units of 200 px.
    box = box.float().clone()
    box[:, 2] /= 200
    dataset.tracking_results = {
        0: {
            "keypoints": kp.numpy(),
            "bbox": box.numpy(),
            "features": feat.float(),
            "init_global_orient": rot[:, :1],
            "init_body_pose": rot[:, 1:],
            "init_betas": head("decshape", "init_betas"),
            "frame_id": np.arange(n),
        }
    }
    dataset.res = K[0, :2, 2].float() * 2
    dataset.intrinsics = K[:1].float()
    dataset.slam_results = np.zeros((n, 7))
    dataset.slam_results[:, 3] = 1
    _, x, init, features, mask, root, angvel, _, kw = dataset.load_data(0)
    assert torch.count_nonzero(angvel) == 0
    pred = network(x, init, features, mask=mask, init_root=root, cam_angvel=angvel, return_y_up=True, **kw)
    rotations = torch.cat([pred["poses_root_world"].reshape(n, 1, 3, 3), pred["poses_body"][:, :21]], 1)
    aa = Rotation.from_matrix(rotations.numpy().reshape(-1, 3, 3)).as_rotvec().reshape(n, 22, 3)
    # Use WHAM's own SMPL identity and the 22 common anatomical joints.
    smpl = network.smpl
    betas = pred["betas"].reshape(n, 10).mean(0)
    rest = (smpl.J_regressor @ (smpl.v_template + smpl.shapedirs @ betas))[:22].numpy().astype(float)
    trans = pred["trans_world"].numpy().reshape(n, 3).astype(float)
    assert np.isfinite(aa).all() and np.isfinite(trans).all() and np.isfinite(rest).all()
    write_npz(
        out,
        times=times,
        translation=trans,
        rotations=aa,
        rest=rest,
        parents=smpl.parents[:22].numpy(),
        betas=betas.numpy(),
    )
    return n


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--wait", action="store_true", help="consume the input queue as encode.py runs")
    args = parser.parse_args()
    rows = [SimpleNamespace(**r) for r in cohort().to_dict("records")]
    load_models()
    start = time.monotonic()
    last = start
    with ProcessPoolExecutor(args.workers) as pool:
        while True:
            done = {p.stem for p in OUTPUT.glob("*.npz")}
            jobs = [
                r
                for r in rows
                if r.clip_id not in done
                and (
                    not isinstance(r.motion_source, str)
                    or (PRIVATE / "inputs" / Path(r.motion_source).name).exists()
                )
            ]
            if jobs:
                for i, n in enumerate(pool.map(run, jobs[: args.limit]), start=1):
                    last = time.monotonic()
                    print(f"{len(done) + i}/969 frames={n} elapsed={last - start:.1f}s", flush=True)
            elif len(done) == 969 or not args.wait:
                break
            elif time.monotonic() - last > 300:
                raise RuntimeError("No new recovered input in 5 min")
            else:
                time.sleep(5)
            if args.limit:
                break
