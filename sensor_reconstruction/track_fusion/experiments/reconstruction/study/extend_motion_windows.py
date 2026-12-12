"""Recover the visible lead-in and ending of previously truncated recorded events."""

from concurrent.futures import ThreadPoolExecutor
import pandas as pd

import recover_motion_bouts as b
import reconstruct_virtual_imus as m


def choose():
    visits = pd.read_csv(b.r.ROOTS["evaluation"] / "task_inventory.csv")
    visits = visits[visits.task.isin(["turn_360", "sit_to_stand", "tug"])]
    baseline = m.catalog().query("cohort=='evaluation'")
    extra = pd.read_csv(b.ROOT / "selection.csv")
    selected = []
    with ThreadPoolExecutor(6) as pool:
        for spans in pool.map(b.scan, visits.itertuples()):
            options = []
            for v in spans:
                old = baseline[
                    (baseline.subject == v["subject"]) & (baseline.task == v["task"])
                ]
                other = extra[
                    (extra.subject == v["subject"]) & (extra.task == v["task"])
                ]
                a, z = v["start_ref"] + 0.25, v["end_ref"] - 0.25
                covered = old[(old.paired_start_s <= z) & (old.paired_end_s >= a)]
                if covered.empty or (covered.camera != v["camera"]).any():
                    continue
                if ((other.start_ref < z) & (other.end_ref > a)).any():
                    continue
                if covered.paired_start_s.min() < a or covered.paired_end_s.max() > z:
                    continue
                gain = z - a - (covered.paired_end_s - covered.paired_start_s).sum()
                if gain >= 0.5:
                    name = f"bout_extended_{v['subject']}_{v['task']}_{v['camera']}_{v['start_ref']:.3f}"
                    row = v | dict(
                        clip_id=name,
                        start=v["start_ref"] - v["offset"],
                        end=v["end_ref"] - v["offset"],
                        cohort="evaluation",
                        supersedes="|".join(covered.clip_id),
                    )
                    options.append((gain, row))
            used = set()
            for _, row in sorted(options, key=lambda item: -item[0]):
                previous = set(row["supersedes"].split("|"))
                if not used.intersection(previous):
                    selected.append(row)
                    used.update(previous)
    table = pd.DataFrame(selected)
    table.to_csv(b.ROOT / "extended.csv", index=False)
    print(table.groupby("task").size().to_string(), flush=True)


if __name__ == "__main__":
    choose()
