import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import av
import numpy as np

if __package__:
    from .alignment_provenance import nearest_frame, read_clip_provenance
else:
    from alignment_provenance import nearest_frame, read_clip_provenance


def write_frames(path, frames):
    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), "w") as container:
        stream = container.add_stream("libx264", rate=10)
        stream.width, stream.height, stream.pix_fmt = 96, 64, "yuv420p"
        stream.options = {"crf": "10", "preset": "ultrafast"}
        for pixels in frames:
            frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


class ProvenanceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.data = self.root / "preprocessed"
        self.video = self.data / "Sub001/ch1/Walking.mp4"
        self.source = self.root / "N882A6/Sub001/Video/ch1_part1.mp4"
        self.timing = self.root / "timing.txt"
        yy, xx = np.indices((64, 96))
        self.frames = [np.repeat(((xx * 2 + yy + index * 9) % 256).astype(np.uint8)[..., None], 3, axis=2) for index in range(100)]
        write_frames(self.source, self.frames)
        write_frames(self.video, self.frames[20:70])
        self.timing.write_text("001,all,Walking,00:02,00:07,N882A6/Sub001/Video/ch*_part1.mp4\n")

    def test_transcoded_frames_establish_the_same_camera_source_origin(self):
        report = read_clip_provenance(self.video, self.data, self.timing)
        self.assertEqual(report["status"], "auto_verified_clip_source", report)
        self.assertEqual(report["source_file"], str(self.source))
        self.assertEqual(report["source_start_s"], 2)
        self.assertEqual(len(report["verification_samples"]), 3)
        for sample in report["verification_samples"]:
            self.assertAlmostEqual(sample["source_s"] - sample["clip_s"], 2)

    def test_incorrect_timing_record_is_rejected_even_when_duration_matches(self):
        self.timing.write_text("001,all,Walking,00:03,00:08,N882A6/Sub001/Video/ch*_part1.mp4\n")
        report = read_clip_provenance(self.video, self.data, self.timing)
        self.assertEqual(report["status"], "unresolved")
        self.assertIn("pixels do not match", " ".join(report["reasons"]))

    def test_source_seek_state_does_not_leak_between_sampled_frames(self):
        seeks = {}

        def seek_once(container, target):
            if Path(container.name) == self.source:
                seeks[container] = seeks.get(container, 0) + 1
                if seeks[container] > 1:
                    target += 10
            return nearest_frame(container, target)

        with patch(f"{read_clip_provenance.__module__}.nearest_frame", side_effect=seek_once):
            report = read_clip_provenance(self.video, self.data, self.timing)
        self.assertEqual(report["status"], "auto_verified_clip_source", report)
        self.assertEqual(len(report["verification_samples"]), 3)
        for sample in report["verification_samples"]:
            self.assertAlmostEqual(sample["source_s"] - sample["clip_s"], 2)

    def test_source_must_cover_all_sampled_timestamps(self):
        write_frames(self.source, self.frames[:40])
        report = read_clip_provenance(self.video, self.data, self.timing)
        self.assertEqual(report["status"], "unresolved")
        self.assertIn("source does not cover", " ".join(report["reasons"]))

    def test_concatenated_clips_cannot_supply_a_continuous_source_map(self):
        self.timing.write_text(self.timing.read_text() * 2)
        report = read_clip_provenance(self.video, self.data, self.timing)
        self.assertEqual(report["status"], "unresolved")
        self.assertIn("concatenated", " ".join(report["reasons"]))

    def test_other_camera_is_not_accepted_as_the_source(self):
        self.source.rename(self.source.with_name("ch2_part1.mp4"))
        report = read_clip_provenance(self.video, self.data, self.timing)
        self.assertEqual(report["status"], "unresolved")
        self.assertIn("this camera", " ".join(report["reasons"]))

    def test_static_content_cannot_verify_a_timing_record(self):
        frames = [np.zeros((64, 96, 3), np.uint8)] * 100
        write_frames(self.source, frames)
        write_frames(self.video, frames[20:70])
        report = read_clip_provenance(self.video, self.data, self.timing)
        self.assertEqual(report["status"], "unresolved")
        self.assertIn("too static", " ".join(report["reasons"]))


if __name__ == "__main__":
    unittest.main()
