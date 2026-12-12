#!/usr/bin/env python3
"""Compare the pipeline's model forwards on CPU and Apple MPS using identical inputs."""

import argparse
import json
import os
import platform
import statistics
import time
from pathlib import Path

import numpy as np
import torch


class DetectorForward(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, inputs):
        scores, boxes = self.model.bbox_head(self.model.extract_feat(inputs))
        return tuple(scores + boxes)


def prepare_bundle(folder, video, threads):
    import cv2
    from mmcv.transforms import Compose
    from mmengine.dataset import pseudo_collate
    from mmdet.utils import get_test_pipeline_cfg
    import run_pose_pipeline as pipeline
    from pose_runtime import PoseForward

    cv2.setNumThreads(1)
    torch.set_num_threads(threads)
    detector = pipeline.init_detector_model(pipeline.package_config("mmdet", "configs/rtmdet/rtmdet_m_8xb32-300e_coco.py"), "cpu", 1280)
    pipeline.register_mmpose_modules()
    pose = pipeline.init_pose_model(str(pipeline.package_config("mmpose", pipeline.POSE_CONFIG)), str(pipeline.POSE_CHECKPOINT), device="cpu")
    pose.test_cfg["flip_test"] = False
    inputs, frame_indices = {}, []
    test_pipeline = get_test_pipeline_cfg(detector.cfg)
    test_pipeline[0].type = "mmdet.LoadImageFromNDArray"
    with pipeline.DefaultScope.overwrite_default_scope("mmdet"):
        detector_pipeline = Compose(test_pipeline)
    with pipeline.DefaultScope.overwrite_default_scope("mmpose"):
        pose_pipeline = Compose(pose.cfg.test_dataloader.dataset.pipeline)
    for index, timestamp, image in pipeline.decoded_frames(video):
        if index not in [0, 150, 300]:
            continue
        with pipeline.DefaultScope.overwrite_default_scope("mmdet"):
            item = detector_pipeline(dict(img=image, img_id=index))
            batch = dict(inputs=[item["inputs"]], data_samples=[item["data_samples"]])
            prepared = detector.data_preprocessor(batch, training=False)
            inputs[f"detector_{len(frame_indices)}"] = prepared["inputs"].numpy()
            detections = pipeline.person_detections(pipeline.inference_detector(detector, image))
        box = detections[np.argmax(detections[:, 4]), :4] if len(detections) else np.asarray([0, 0, image.shape[1] - 1, image.shape[0] - 1], dtype=np.float32)
        box = np.clip(box, [0, 0, 0, 0], [image.shape[1] - 1, image.shape[0] - 1, image.shape[1] - 1, image.shape[0] - 1]).astype(np.float32)
        with pipeline.DefaultScope.overwrite_default_scope("mmpose"):
            item = pose_pipeline(dict(img=image, bbox=box[None], bbox_score=np.ones(1, dtype=np.float32), **pose.dataset_meta))
            prepared = pose.data_preprocessor(pseudo_collate([item]), training=False)
            inputs[f"pose_{len(frame_indices)}"] = prepared["inputs"].numpy()
        frame_indices.append(index)
        print(f"Prepared frame {index} at {timestamp:.3f}s", flush=True)
        if index == 300:
            break
    references = {}
    for name, wrapper in [("detector", DetectorForward(detector)), ("pose", PoseForward(pose))]:
        example = torch.from_numpy(inputs[f"{name}_0"])
        print(f"Exporting {name} with input {tuple(example.shape)}", flush=True)
        with torch.inference_mode():
            expected = wrapper(example)
            traced = torch.jit.trace(wrapper.eval(), example, strict=False, check_trace=False)
            actual = traced(example)
            torch.testing.assert_close(actual, expected, rtol=1e-3, atol=1e-3)
        traced.save(str(folder / f"{name}.pt"))
        for index, output in enumerate(expected):
            references[f"{name}_{index}"] = output.numpy()
    np.savez_compressed(folder / "inputs.npz", **inputs)
    np.savez_compressed(folder / "references.npz", **references)
    checkpoints = [pipeline.DETECTOR_CHECKPOINT, pipeline.POSE_CHECKPOINT]
    manifest = dict(source_video=str(video), frame_indices=frame_indices, detector_input=1280, pose_input=[288, 384], torch_version=torch.__version__, checkpoints={path.name: pipeline.sha256(path) for path in checkpoints})
    manifest["scope"] = "Model forwards only; excludes decode, preprocessing, detection NMS, tracking, pose decoding, overlay and file transfer."
    manifest["output_tolerance"] = dict(rtol=1e-3, atol=1e-3)
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def synchronize(device):
    if device == "mps":
        torch.mps.synchronize()


def benchmark(folder, devices, threads, trials, output):
    manifest = json.loads((folder / "manifest.json").read_text())
    print(manifest["scope"], flush=True)
    report = dict(host=platform.node(), platform=platform.platform(), architecture=platform.machine(), torch_version=torch.__version__, python_version=platform.python_version(), logical_cpus=os.cpu_count(), load_average=os.getloadavg(), manifest=manifest, measurements=[], errors=[])
    with np.load(folder / "inputs.npz") as stored:
        inputs = {name: torch.from_numpy(stored[name]) for name in stored.files}
    with np.load(folder / "references.npz") as stored:
        references = {name: stored[name] for name in stored.files}
    for device in devices:
        if device == "mps" and not torch.backends.mps.is_available():
            report["errors"].append(dict(device=device, error="Apple MPS is unavailable in this Python environment."))
            continue
        for count in threads:
            torch.set_num_threads(count)
            for name in ["detector", "pose"]:
                print(f"Benchmarking {name} on {device} with {count} CPU threads", flush=True)
                try:
                    model = torch.jit.load(str(folder / f"{name}.pt"), map_location="cpu").eval().to(device)
                    samples = [inputs[f"{name}_{index}"].to(device) for index in range(len(manifest["frame_indices"]))]
                    durations = []
                    with torch.inference_mode():
                        actual = model(samples[0])
                        synchronize(device)
                        checks, arrays = [], {}
                        for index, value in enumerate(actual):
                            expected = references[f"{name}_{index}"]
                            array = value.cpu().numpy()
                            matches = np.isclose(array, expected, **manifest["output_tolerance"])
                            checks.append(dict(output=index, max_abs_error=float(np.max(np.abs(array - expected))), mismatch_count=int(np.sum(~matches)), elements=int(matches.size)))
                            arrays[f"{name}_{index}"] = array
                        if count == threads[0]:
                            np.savez_compressed(folder / f"{name}-{device}-outputs.npz", **arrays)
                        model(samples[0])
                        synchronize(device)
                        for _ in range(trials):
                            for sample in samples:
                                synchronize(device)
                                started = time.perf_counter()
                                actual = model(sample)
                                synchronize(device)
                                durations.append(time.perf_counter() - started)
                    matches = all(check["mismatch_count"] == 0 for check in checks)
                    result = dict(model=name, device=device, cpu_threads=count, samples=len(durations), median_seconds=statistics.median(durations), mean_seconds=statistics.mean(durations), output_max_abs_error=max(check["max_abs_error"] for check in checks), outputs_match=matches, output_checks=checks)
                    report["measurements"].append(result)
                    print(json.dumps(result), flush=True)
                except (RuntimeError, NotImplementedError, AssertionError) as error:
                    failure = dict(model=name, device=device, cpu_threads=count, error=f"{type(error).__name__}: {error}")
                    report["errors"].append(failure)
                    print(json.dumps(failure), flush=True)
                if device == "mps":
                    torch.mps.empty_cache()
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Saved {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=Path("/tmp/fall_pose_device_benchmark"))
    parser.add_argument("--prepare", action="store_true", help="Export models and sample inputs using the existing server environment")
    parser.add_argument("--video", type=Path)
    parser.add_argument("--devices", nargs="+", choices=["cpu", "mps"], default=["cpu", "mps"])
    parser.add_argument("--threads", nargs="+", type=int, default=[4, 8])
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    args.bundle.mkdir(mode=0o700, parents=True, exist_ok=True)
    torch.set_num_threads(args.threads[0])
    torch.set_num_interop_threads(1)
    if args.prepare:
        import run_pose_pipeline as pipeline
        video = args.video or pipeline.DEFAULT_PREPROCESSED / "Sub029/ch2/TUG.mp4"
        with torch.inference_mode():
            prepare_bundle(args.bundle, video, args.threads[0])
    output = args.output or args.bundle / f"{platform.system().lower()}-results.json"
    benchmark(args.bundle, args.devices, args.threads, args.trials, output)


if __name__ == "__main__":
    main()
