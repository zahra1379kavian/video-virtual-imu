"""Batch the project's recover.py inference sequence, reusing the loaded checkpoints."""

from paths import GVHMR, SMPL
from conditions import CASES, TIMES, W, H
from sensor_reconstruction import virtual_imu as imu
import os
import sys
import time
import numpy as np
import torch
import hydra
from hmr4d.configs import register_store_gvhmr
from hmr4d.utils.geo.hmr_cam import estimate_K, get_bbx_xys_from_xyxy
from hmr4d.utils.geo_transform import compute_cam_angvel
from hmr4d.utils.net_utils import detach_to_cpu
from hmr4d.utils.preproc import Extractor, VitPoseExtractor


def simulate(folder):
    motion = imu.load_gvhmr(folder / "motion.pt", folder / "timing.npz", str(SMPL))
    t, sites, _, joints = imu.simulate(motion, rate=128, cutoff=6)
    with np.load(SMPL) as model:
        vertices = model["v_template"] + np.einsum(
            "vcd,d->vc", model["shapedirs"][:, :, :10], motion["betas"]
        )
    arrays = {
        k + "_" + field: arr for k, site in sites.items() for field, arr in site.items()
    }
    (folder / "simulation").mkdir(exist_ok=True)
    np.savez(
        folder / "simulation/kinematics.npz",
        times=t,
        joints=joints,
        mesh_height=np.ptp(vertices[:, 1]),
        **arrays,
    )


@torch.no_grad()
def main(start=0, step=1):
    os.chdir(GVHMR)
    torch.manual_seed(1)
    torch.set_num_threads(2)
    register_store_gvhmr()
    with hydra.initialize_config_module(
        version_base="1.3", config_module="hmr4d.configs"
    ):
        cfg = hydra.compose(
            config_name="demo", overrides=["static_cam=True", "video_name=pilot"]
        )
    network = hydra.utils.instantiate(cfg.model, _recursive_=False)
    network.load_pretrained_model(cfg.ckpt_path)
    network = network.eval().cuda()
    pose = VitPoseExtractor()
    appearance = Extractor()
    n = len(TIMES)
    print("Models loaded on", torch.cuda.get_device_name(), flush=True)
    for folder, a, f in CASES[start::step]:
        if (folder / "simulation/kinematics.npz").exists():
            continue
        t0 = time.monotonic()
        if not (folder / "motion.pt").exists():
            video = str(folder / "input.mp4")
            with np.load(folder / "timing.npz") as data:
                boxes = get_bbx_xys_from_xyxy(
                    torch.from_numpy(data["bbx_xyxy"]).float()
                )
            kp = pose.extract(video, boxes)
            features = appearance.extract_video_features(video, boxes)
            assert len(kp) == len(features) == n
            data = dict(
                length=torch.tensor(n),
                bbx_xys=boxes,
                kp2d=kp,
                K_fullimg=estimate_K(W, H).repeat(n, 1, 1),
                cam_angvel=compute_cam_angvel(torch.eye(3).repeat(n, 1, 1)),
                f_imgseq=features,
            )
            pred = detach_to_cpu(network.predict(data, static_cam=True))
            torch.save(pred, folder / "motion.pt")
        simulate(folder)
        print(
            "Completed", folder.name, round(time.monotonic() - t0, 1), "s", flush=True
        )


if __name__ == "__main__":
    main(*map(int, sys.argv[1:]))
