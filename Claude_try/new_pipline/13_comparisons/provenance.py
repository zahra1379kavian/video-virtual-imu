"""Record non-identifying checksums for the analyzed sample, dependencies and aggregate tables."""

import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
from importlib import metadata
from pathlib import Path


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(8 << 20), b""):
            value.update(chunk)
    return value.hexdigest()


def runtime(label):
    versions = {"Python": platform.python_version()}
    for name in [
        "torch",
        "numpy",
        "scipy",
        "pandas",
        "matplotlib",
        "pybullet",
        "timm",
        "opencv-python",
        "smplx",
        "wimusim",
        "imusim",
    ]:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    if label == "gvhmr":
        from hmr4d.network.hmr2 import HMR2A_CKPT

        versions["HMR2a_sha256"] = digest(Path(HMR2A_CKPT))
        versions["WIMUSim_sha256"] = digest(
            Path(os.environ["VIRTUAL_IMU_VENDOR"]) / "WIMUSim/wimusim/wimusim.py"
        )
    return versions


def revision(path):
    return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()


def write(gp, vp):
    import features

    from study import FOLLOW, HERE, OUT, PRIVATE, cohort

    root = HERE.parents[2]
    lib = root / "Claude_try/lib"
    data = cohort()
    src = [
        *HERE.glob("*.py"),
        *HERE.glob("*.sh"),
        HERE / "PROTOCOL.md",
        *(
            FOLLOW / n
            for n in [
                "quiet.py",
                "quiet_cont.py",
                "gvhmr_raw.py",
                "score.py",
                "extract.py",
                "paper_figures/layout.py",
                "paper_figures/labels.py",
            ]
        ),
        *(
            HERE.parent / n
            for n in [
                "env.sh",
                "01b_body/compare.py",
                "03b_uncertainty/test.py",
                "11_evaluation/clinical.py",
            ]
        ),
        *(lib / n for n in ["vimu.py", "features.py", "resim.py", "tracks.py", "sync.py", "sway.py"]),
        root / "sensor_reconstruction/baselines/vsmp_imu/method_a/imusim_backend.py",
        root / "sensor_reconstruction/baselines/gvhmr_wimusim/pipeline/virtual_imu.py",
        root / "sensor_reconstruction/evaluation/route_comparison/sensor_layout.py",
        root
        / "sensor_reconstruction/track_fusion/validation/landmark_tracking/coverage_checks/clip_recovery/recover_motion.py",
    ]
    manifest = {
        "checkout_at_verification": revision(root),
        "python_environments": {
            label: json.loads(subprocess.check_output([exe, __file__, label], text=True).splitlines()[-1])
            for label, exe in [("gvhmr", gp), ("vsmp", vp), ("measurement", sys.executable)]
        },
        "devices": {
            "visual_encoding": "CUDA, two workers, FP32",
            "gpu_inventory": subprocess.check_output(
                ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"], text=True
            ).splitlines()
            if shutil.which("nvidia-smi")
            else [],
            "other_stages": "CPU",
        },
        "seeds": {"models": 2026, "clinical_and_simultaneous": 94, "waveform_pairs": 5},
        "models": {n: revision(PRIVATE / n) for n in ("wham", "smoothnet")},
        "evaluation": {
            "people": data.subject.nunique(),
            "clips": len(data),
            "sorted_clip_list_sha256": hashlib.sha256("\n".join(sorted(data.clip_id)).encode()).hexdigest(),
        },
        "inputs_sha256": {
            p.name: digest(p)
            for p in [
                Path(features.FAMILIES),
                FOLLOW / "private/all_waves.pkl",
                *PRIVATE.glob("*.part"),
                *(
                    FOLLOW / n
                    for n in [
                        "all_entries.csv",
                        "all_groups.csv",
                        "all_contrasts.csv",
                        "all_waves.csv",
                        "all_waves_task.csv",
                        "all_waves_contrasts.csv",
                    ]
                ),
            ]
        },
        "sources_sha256": {str(p.relative_to(root)): digest(p) for p in src},
        "aggregates_sha256": {str(p.relative_to(OUT)): digest(p) for p in OUT.glob("*/*.csv")},
    }
    (OUT / "provenance.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    if len(sys.argv) == 2:
        print(json.dumps(runtime(sys.argv[1])))
    else:
        write(*sys.argv[1:])
