"""Pass the synthetic clips through the project's full standing tracker."""

from paths import WORK
from conditions import CASES, TIMES
from types import SimpleNamespace
import track_recordings as track
from shared import tracking as background


def row(folder):
    return SimpleNamespace(
        view_id=folder.name,
        pose=str(folder / "pose.h5"),
        source_video=str(folder / "input.mp4"),
        camera_offset_s=0.0,
        camera_start_s=0.0,
        camera_end_s=TIMES[-1],
        clock_uncertainty_s=0.0,
        camera="frontal",
    )


def main():
    track.torch.set_num_threads(1)
    track.cv2.setNumThreads(1)
    (WORK / "tracks").mkdir(parents=True, exist_ok=True)
    (WORK / "alltracker").mkdir(exist_ok=True)
    dense = track.tracking.load_model(
        track.STORAGE / "upstream/alltracker",
        track.STORAGE / "upstream/checkpoints/alltracker.pth",
        "cuda:0",
    )
    for folder, _, _ in CASES:
        view = row(folder)
        print(background.track((view, WORK)), flush=True)
        dest = WORK / "alltracker" / (view.view_id + ".npz")
        if not dest.exists():
            track.tracking.track(
                view, dest, None, dense, "cuda:0", list(track.PARTS), WORK
            )
        print("Completed", folder.name, flush=True)


if __name__ == "__main__":
    main()
