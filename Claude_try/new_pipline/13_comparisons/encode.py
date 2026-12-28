"""Rebuild the exact visual inputs to the temporal model on the recovered clips.

The native clips already have ViT tokens. Intercept the original recovery routine
at the input to GVHMR. No GVHMR prediction or wearable reading enters WHAM.
"""

import argparse
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock

import gvhmr_raw as raw
import numpy as np
import torch
import vimu

HERE = Path(__file__).resolve().parent
CACHE = HERE / "private" / "inputs"
LOCK = Lock()


class Captured(Exception):
    """Terminate the recovery call at the model boundary."""


class SaveInputs:
    def __init__(self, output):
        self.output = output

    def predict(self, data, static_cam):
        assert static_cam
        payload = {k: data[k].cpu().numpy() for k in ["kp2d", "bbx_xys", "f_imgseq", "K_fullimg"]}
        assert all(np.isfinite(x).all() and len(x) == data["length"] for x in payload.values())
        temp = self.output.with_suffix(".tmp.npz")
        np.savez(temp, **payload)
        temp.replace(self.output)
        raise Captured


class Encoder:
    def __init__(self, amp):
        self.model = raw.mm.Extractor(tqdm_leave=False).extractor
        self.amp = amp
        self.checked = False

    @torch.inference_mode()
    def extract_video_features(self, batch, boxes):
        with LOCK:
            x = batch.cuda()

            def forward(amp):
                with torch.autocast("cuda", enabled=amp):
                    return self.model({"img": x}).float()

            if not self.checked:
                for mode in [False, True]:
                    forward(mode)
                    torch.cuda.synchronize()
                    start = time.monotonic()
                    y = forward(mode)
                    torch.cuda.synchronize()
                    if not mode:
                        fp32 = y
                    print(
                        "AMP",
                        mode,
                        "frames/s",
                        len(x) / (time.monotonic() - start),
                        "min cosine to FP32",
                        torch.cosine_similarity(fp32, y).min().item(),
                        flush=True,
                    )
                self.checked = True
            return forward(self.amp).cpu()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("worker", type=int)
    parser.add_argument("workers", type=int)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--amp", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    raw.mm.cv2.setNumThreads(1)
    torch.manual_seed(2026)
    os.chdir(raw.r.FROZEN / "reconstruct_sensors_by_camera/vendor/GVHMR")
    jobs = raw.jobs()[0]
    evals = vimu.catalog("evaluation")
    required = set(
        evals[
            evals.clip_id.isin(p.stem for p in (HERE.parent / "01b_body/private/htdref").glob("*.npz"))
        ].motion_source.dropna()
    )
    assert {m for m, _ in jobs} == required and len(required) == 747
    CACHE.mkdir(parents=True, exist_ok=True)
    encoder = Encoder(args.amp)
    jobs = jobs[args.worker :: args.workers][: args.limit]

    def run(pair):
        motion, row = pair
        dest = CACHE / Path(motion).name
        if dest.exists():
            return "cached"
        try:
            raw.mm.predict(row, encoder, SaveInputs(dest), None)
        except Captured:
            return "ok"
        raise AssertionError("model boundary not reached")

    start = time.monotonic()
    with ThreadPoolExecutor(3) as pool:
        for i, result in enumerate(pool.map(run, jobs), start=1):
            print(f"{i}/{len(jobs)} {result} {time.monotonic() - start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
