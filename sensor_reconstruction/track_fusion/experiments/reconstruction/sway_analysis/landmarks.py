"""Run RTMW-L on one fixed person box per rendered scene, with project pose QC."""

from study_paths import REPOSITORY
from conditions import CASES, TIMES, W, H
import sys

sys.path.insert(0, str(REPOSITORY / "preprocessing"))
import run_pose_pipeline as pp
from pose_runtime import Compose, pseudo_collate
from sensor_reconstruction.pilot import person_boxes
import h5py
import torch
import numpy as np


@torch.inference_mode()
def main():
    pp.cv2.setNumThreads(1)
    torch.set_num_threads(2)
    pp.register_mmpose_modules()
    model = pp.init_pose_model(
        str(pp.package_config("mmpose", pp.POSE_CONFIG)),
        str(pp.POSE_CHECKPOINT),
        device="cuda:0",
    )
    model.test_cfg["flip_test"] = False
    names = [model.dataset_meta["keypoint_id2name"][i] for i in range(133)]
    pipeline = Compose(model.cfg.test_dataloader.dataset.pipeline)
    box = np.array([[353, 47, 607, 680]], np.float32)
    for folder, a, f in CASES:
        if (folder / "timing.npz").exists():
            continue
        print("RTMW", folder.name, flush=True)
        assert (folder / "scene.json").exists()
        batch, results = [], []
        for i, t, image in pp.decoded_frames(folder / "input.mp4"):
            assert abs(t - TIMES[i]) < 1e-6
            batch.append(
                pipeline(
                    dict(
                        img=image,
                        bbox=box.copy(),
                        bbox_score=np.ones(1, np.float32),
                        **model.dataset_meta,
                    )
                )
            )
            if len(batch) == 24 or i == len(TIMES) - 1:
                results.extend(
                    o.pred_instances for o in model.test_step(pseudo_collate(batch))
                )
                batch = []
        assert len(results) == len(TIMES)
        xy = np.stack([o.keypoints[0] for o in results])
        scores = np.stack([o.keypoints_visible[0] for o in results])
        flags = pp.quality_flags(
            xy, scores, np.repeat(box, len(xy), axis=0), W, H, names, 0.30
        )
        pp.write_clean_pose(
            folder / "pose.h5", xy, TIMES, np.zeros(len(xy), int), flags, names
        )
        with h5py.File(folder / "pose.h5") as h:
            coords = h["keypoints/clean_xy"][:, :23]
        print(
            "usable joints per frame",
            np.isfinite(coords).all(2).sum(1).min(),
            flush=True,
        )
        np.savez(
            folder / "timing.npz", model_timestamps=TIMES, bbx_xyxy=person_boxes(coords)
        )


if __name__ == "__main__":
    main()
