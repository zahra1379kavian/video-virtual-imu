"""Finish the paper analysis as the two GPU workers make camera tracks available."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import subprocess
import sys
import time
import warnings

import numpy as np
import pandas as pd
import reconstruct_virtual_imus as m


def save_manifest(receipts, selection, extended, root):
    original = m.catalog().set_index("clip_id", drop=False)
    included = list(selection)
    decisions = []
    for item in extended.itertuples():
        rows = receipts[item.clip_id]["clips"]
        before = original.loc[item.supersedes.split("|")].to_dict("records")
        older = np.unique(np.concatenate([m.p.original(r)["time_us"] for r in before]))
        newer = (
            np.unique(np.concatenate([m.p.original(r)["time_us"] for r in rows]))
            if rows
            else np.array([])
        )
        accepted = len(newer) > len(older) and np.isin(older, newer).all()
        decisions.append(
            dict(
                clip_id=item.clip_id,
                supersedes=item.supersedes,
                previous_samples=len(older),
                extended_samples=len(newer),
                accepted=accepted,
            )
        )
        if accepted:
            included.append(item.clip_id)
    pd.DataFrame(decisions).to_csv(root / "extension_decisions.csv", index=False)
    for key, filename in [("clips", "catalog.csv"), ("views", "manifest.csv")]:
        table = pd.DataFrame([r for name in included for r in receipts[name][key]])
        table.to_csv(root / filename, index=False)


def prepare_bouts(workers):
    root = m.REC / "bouts"
    selection = pd.read_csv(root / "selection.csv").clip_id.tolist()
    extended = pd.read_csv(root / "extended.csv")
    selected = selection + extended.clip_id.tolist()
    receipts = {}
    pending = {}
    completed = 0
    with ProcessPoolExecutor(workers) as pool:
        while len(receipts) < len(selected) or pending:
            for name in selected:
                path = root / "receipts" / (name + ".json")
                if name in receipts or not path.exists():
                    continue
                rec = json.loads(path.read_text())
                receipts[name] = rec
                for row in rec["clips"]:
                    pending[row["clip_id"]] = row
            ready = []
            for name, row in list(pending.items()):
                if (m.OUT / "work" / (name + ".pkl")).exists():
                    del pending[name]
                    continue
                try:
                    m.cameras(row)
                except FileNotFoundError:
                    continue
                ready.append(row)
            if ready:
                list(pool.map(m.clip_paths, ready))
                for row in ready:
                    del pending[row["clip_id"]]
                completed += len(ready)
                print(
                    len(receipts),
                    "of",
                    len(selected),
                    "motion receipts,",
                    completed,
                    "new candidate sets",
                    flush=True,
                )
            elif len(receipts) < len(selected) or pending:
                time.sleep(25)
    save_manifest(receipts, selection, extended, root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    prepare_bouts(args.workers)
    for step in ("paths", "route", "extract"):
        print(step, flush=True)
        subprocess.run(
            [
                sys.executable,
                "-Bu",
                "reconstruct_virtual_imus.py",
                step,
                "--workers",
                str(args.workers),
            ],
            cwd=m.HERE,
            check=True,
        )
    for script in ("summarize_feature_agreement.py", "verify_study_outputs.py"):
        subprocess.run([sys.executable, "-Bu", script], cwd=m.HERE, check=True)


if __name__ == "__main__":
    main()
