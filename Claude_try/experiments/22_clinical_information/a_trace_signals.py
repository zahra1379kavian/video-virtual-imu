"""Experiment 22, step a. Which signal files are behind each fall figure, and are they still the files on disk?

Figure                          Claude_try/figures/fall_combined/<set>/prior2_auc_by_test.png
  <- combined_tests.py          reads <results>/main_run/summary.csv (six per-test rows) and, for the pooled row, the
                                arrays returned by the project's inputs.load()
  <- inputs.load()              <local>/embeddings_imu_all15.csv, <local>/subject_features.csv, <local>/feature_catalog.csv,
                                each checked against the checksums in <local>/manifest.json
  <- prepare.py                 wrote those files from <root>/<subject>/<task>/<condition>/<clip>.h5, after checking every
                                file against the checksum in <root>/../verified_signal_files.csv; the manifest keeps the
                                root and the checksum of that inventory
This script walks the chain backwards and recomputes every checksum. Nothing is written except one table.

    ~/fall_project/.venv/bin/python a_trace_signals.py
"""
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path

import pandas as pd

CLAUDE_TRY = Path(__file__).resolve().parents[2]
PROJECT = Path.home() / "fall_project/classification_predictio_task"
SETS = {
    "a40v2_oe": dict(name="Round-two pipeline (a40v2_oe)", local=CLAUDE_TRY / "private/fall/a40v2_oe/local",
                     results=CLAUDE_TRY / "private/fall/a40v2_oe/results/main_run",
                     root=CLAUDE_TRY / "private/fall/a40v2_oe/virtual_imu"),
    "gvhmr_wimusim": dict(name="Baseline (GVHMR + WIMUSim)", local=PROJECT / "algorithms/Claude_suggestion_FPF/virtual_IMU/local/gvhmr_wimusim",
                          results=PROJECT / "results/Claude_suggestion_FPF/virtual_IMU/gvhmr_wimusim/main_run",
                          root=Path("/Data/zkavian/reconstruct_sensors_by_camera/outputs/gvhmr_wimusim/virtual_imu")),
}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    rows = []
    for key, s in SETS.items():
        manifest = json.loads((s["local"] / "manifest.json").read_text())
        protocol = json.loads((s["results"] / "protocol.json").read_text())
        assert Path(manifest["root"]) == s["root"], (manifest["root"], s["root"])
        assert protocol["virtual_inputs"] == manifest, "the finished run was made from another cache"
        for name, digest in manifest["files"].items():
            assert sha256(s["local"] / name) == digest, name
        for name, digest in manifest["input_sha256"].items():
            assert sha256(s["root"].parent / name) == digest, name
        inventory = pd.read_csv(s["root"].parent / "verified_signal_files.csv")
        catalog = pd.read_csv(s["root"].parent / "virtual_imu_catalog.csv")
        paths = [s["root"] / r.subject / r.task / r.condition / (r.clip_id + ".h5") for r in inventory.itertuples()]
        assert set(paths) == set(s["root"].rglob("*.h5")) and set(catalog.clip_id) == set(inventory.clip_id)
        with ProcessPoolExecutor(16) as pool:
            digests = list(pool.map(sha256, paths, chunksize=16))
        same = [a == b for a, b in zip(digests, inventory.sha256)]
        print(f"{s['name']}: {len(paths)} signal files, {sum(same)} identical to the inventory used for the figure; "
              f"{inventory.subject.nunique()} people; reconstruction = {manifest['reconstruction']}")
        assert all(same)
        for path, r, digest in zip(paths, inventory.itertuples(), digests):
            rows.append(dict(set=key, subject=r.subject, task=r.task, condition=r.condition, clip_id=r.clip_id, samples=r.samples, file=str(path), sha256=digest))
    table = pd.DataFrame(rows)
    out = CLAUDE_TRY / "private/clinical_information"
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "signal_files.csv", index=False)
    wide = table.pivot(index="clip_id", columns="set", values="samples")
    assert wide.notna().all().all() and (wide["a40v2_oe"] == wide["gvhmr_wimusim"]).all(), "the two sets do not hold the same clips"
    print("same", len(wide), "clips and the same number of samples per clip in both sets")
    print(table.groupby(["set", "task", "condition"]).agg(clips=("clip_id", "size"), people=("subject", "nunique")).unstack(0).to_string())


if __name__ == "__main__":
    main()
