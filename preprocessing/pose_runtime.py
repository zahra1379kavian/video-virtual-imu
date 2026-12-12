"""Runtime helpers that preserve the model crops, weights and decoders."""

from pathlib import Path

import numpy as np
import torch
from mmcv.transforms import Compose
from mmengine.dataset import pseudo_collate
from mmengine.registry import DefaultScope
from mmpose.models.utils.tta import flip_vectors


class PoseForward(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, inputs):
        return self.model.head(self.model.extract_feat(inputs))


def cpu_detector_postprocess(model):
    postprocess = model.bbox_head._bbox_post_process

    def process(results, *args, **kwargs):
        return postprocess(results.cpu(), *args, **kwargs)

    model.bbox_head._bbox_post_process = process


def enable_onnx(model, path, threads):
    import onnxruntime as ort

    path = Path(path)
    if not path.is_file():
        width, height = model.head.input_size
        with torch.inference_mode():
            torch.onnx.export(PoseForward(model), torch.zeros(1, 3, height, width), str(path), opset_version=17,
                              input_names=["input"], output_names=["simcc_x", "simcc_y"],
                              dynamic_axes={"input": {0: "batch"}, "simcc_x": {0: "batch"}, "simcc_y": {0: "batch"}})
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    model.onnx_session = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
    model.onnx_path = path


def infer_pose(model, image, boxes):
    with DefaultScope.overwrite_default_scope("mmpose"):
        if not hasattr(model, "pose_pipeline"):
            model.pose_pipeline = Compose(model.cfg.test_dataloader.dataset.pipeline)
        data = []
        for box in boxes:
            item = {"img": image, "bbox": box[None], "bbox_score": np.ones(1, dtype=np.float32), **model.dataset_meta}
            data.append(model.pose_pipeline(item))
        batch = pseudo_collate(data)
        with torch.inference_mode():
            if not hasattr(model, "onnx_session"):
                return model.test_step(batch)
            prepared = model.data_preprocessor(batch, training=False)
            inputs = prepared["inputs"].numpy()
            outputs = model.onnx_session.run(None, {"input": inputs})
            logits = [torch.from_numpy(array) for array in outputs]
            if model.test_cfg.get("flip_test", False):
                flipped = model.onnx_session.run(None, {"input": inputs[..., ::-1].copy()})
                flipped = flip_vectors(torch.from_numpy(flipped[0]), torch.from_numpy(flipped[1]), model.dataset_meta["flip_indices"])
                logits = [(original + mirror) * .5 for original, mirror in zip(logits, flipped)]
            predictions = model.head.decode(tuple(logits))
            return model.add_pred_to_datasample(predictions, None, prepared["data_samples"])
