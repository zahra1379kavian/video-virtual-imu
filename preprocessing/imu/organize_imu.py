#!/usr/bin/env python3
"""Organize each subject's de-identified IMU folder and build clean feature tables.

Step 2 of PREPROCESSING_README.md. Run it after deidentify.py has finished.

Before (flat, as deidentify.py writes it):
    <preprocessed>/SubXXX/imu/rawData/*.h5
    <preprocessed>/SubXXX/imu/<task>_trials.csv, *_Trial.csv, *_DTSv3.csv, *.verbose.csv,
                              *_Joint_Angles.csv, *_Analysis.h5, SubjectMetadata.xml, ...

After:
    <preprocessed>/SubXXX/imu/rawData/           raw .h5 - untouched
    <preprocessed>/SubXXX/imu/<task>.csv         clean features, 1 row per trial (5 files)
    <preprocessed>/SubXXX/imu/vendor/            every other export file, moved here unchanged
    <preprocessed>/imu_all_subjects/<task>.csv   the same rows for every subject
    <preprocessed>/imu_all_subjects/columns.csv  clean column name -> vendor name + unit

What "clean" means here:
    * junk metadata columns dropped (format tag, analysis log, analysis version)
    * vendor column names turned into short snake_case names, units moved to columns.csv
    * only the metrics listed in KEEP below are kept (edit that dict to change it)
    * condition labels replaced by the confirmed protocol (see PREPROCESSING_README.md
      section 0); the raw label is kept in `condition_raw`
    * trial `status` and subject `height_cm` joined in from SubjectMetadata.xml

Nothing in rawData/ or vendor/ is ever modified. The clean CSVs are cheap and
deterministic, so they are always rewritten. The script refuses to run while
deidentify.py is running, and skips a subject whose imu/ files changed in the
last two minutes, so it never moves a file that is still being written.
"""

from __future__ import annotations

import argparse
import csv
import os
import re
import shutil
import subprocess
import sys
import time
from collections import OrderedDict
from pathlib import Path
from xml.etree import ElementTree as ET

DEFAULT_DATASET = Path(
    "/mnt/TeamShare/Data_Masterfile/H20-00572_All-Dressed/"
    "Zahra-Thesis-Data/fall_datasets"
)

# Vendor task name -> short key used for file names and KEEP below.
TASKS = {
    "Sit to Stand": "sit_to_stand",
    "TUG": "tug",
    "360 Degree Turn": "turn_360",
    "Sway": "sway",
    "MLK Walk": "walk",
}
CLEAN_FILES = {f"{k}.csv" for k in TASKS.values()}
KEEP_DIRS = {"rawData", "vendor"}
ALL_DIR_NAME = "imu_all_subjects"
RECENT_SECONDS = 120

# ---------------------------------------------------------------------------
# EDIT HERE: which metrics to keep, per task.
#
# Each entry is a list of regular expressions. A vendor column is kept if its
# base name (the column header with a trailing "[mean]" / "[std]" removed)
# matches ANY pattern. ".*" keeps everything for that task.
# ---------------------------------------------------------------------------
KEEP = {
    "sit_to_stand": [r".*"],   # 9 metrics: duration, lean angle, timing, counts
    "tug":          [r".*"],   # 14 metrics: stand-up, walk, turn, sit-down
    "turn_360":     [r".*"],   # 5 metrics: angle, duration, velocity, count
    "sway":         [r".*"],   # 33 metrics: ellipse, RMS, velocity, jerk, frequency
    "walk":         [r".*"],   # 458 metrics: keep everything
}

# For columns whose base name matches one of these, keep "[mean]" but drop "[std]".
DROP_STD_FOR: list[str] = []   # e.g. [r"Asymmetry"] to keep only the mean of asymmetry columns

# Vendor metadata column -> clean name. Anything not listed here and not a metric
# is dropped (that covers "CSV.5 | Subject Group", "Analysis Log", "Analysis Version").
META = OrderedDict([
    ("Subject Public ID", "subject_public_id"),
    ("Age", "age"),
    ("Record Date/Time", "record_time"),
    ("Condition", "condition_raw"),
    ("File Name", "h5_file"),
    ("Trial Notes", "notes"),
])
META_DROP_PREFIXES = ("CSV.", "Analysis Log", "Analysis Version")

STAT_RE = re.compile(r"^(?P<base>.*?)\s*\[(?P<stat>mean|std)\]\s*$")
UNIT_RE = re.compile(r"\(([^()]*)\)\s*$")


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def split_stat(header: str) -> tuple[str, str | None]:
    """'X (deg) [mean]' -> ('X (deg)', 'mean');  'X (deg)' -> ('X (deg)', None)."""
    m = STAT_RE.match(header)
    return (m.group("base"), m.group("stat")) if m else (header, None)


def clean_name(header: str) -> tuple[str, str]:
    """Vendor header -> (snake_case name without unit, unit string)."""
    base, stat = split_stat(header)
    um = UNIT_RE.search(base)
    unit = um.group(1).strip() if um else ""
    name = base[: um.start()].strip() if um else base
    name = re.sub(r"^Gait - ", "", name)
    name = re.sub(r"^Postural Sway - ", "sway - ", name)
    name = name.replace("Anticipatory Postural Adjustment", "apa")
    name = re.sub(r"[^0-9a-zA-Z]+", "_", name).strip("_").lower()
    if stat:
        name += f"_{stat}"
    return name, unit


def wanted(task_key: str, header: str) -> bool:
    base, stat = split_stat(header)
    if not any(re.search(p, base) for p in KEEP[task_key]):
        return False
    if stat == "std" and any(re.search(p, base) for p in DROP_STD_FOR):
        return False
    return True


def normalize_condition(task_key: str, raw: str) -> dict[str, str]:
    """Replace the vendor label with the confirmed protocol (README section 0)."""
    r = raw.lower()
    if task_key == "sway":
        eyes = "eyes_closed" if "closed" in r else "eyes_open" if "open" in r else "unknown"
        # Protocol: everyone stood on firm ground. The "Foam" label on 002-004 is wrong.
        return {"condition": eyes, "surface": "firm"}
    if task_key == "tug":
        # Protocol: 3 m walkway. The file says "6m Walkway".
        return {"condition": "3m_walkway"}
    if task_key == "walk":
        return {"condition": "6min" if "6-minute" in r else re.sub(r"\W+", "_", r).strip("_")}
    return {"condition": re.sub(r"\W+", "_", r).strip("_")}   # "5x", "1x"


def read_xml(imu_dir: Path) -> tuple[dict[str, str], str]:
    """-> ({h5 file name: status}, height_cm)."""
    xml = vendor_path(imu_dir, "SubjectMetadata.xml")
    if not xml.exists():
        return {}, ""
    root = ET.parse(xml).getroot()
    ss = root.find(".//studySubject")
    height = ss.get("height", "") if ss is not None else ""
    status = {t.get("fileName", ""): t.get("status", "") for t in root.iter("trial")}
    return status, height


def read_wide(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with open(path, encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.reader(fh))
    if not rows:
        return [], []
    header = [h.strip() for h in rows[0]]
    out = []
    for r in rows[1:]:
        if not any(c.strip() for c in r):
            continue
        r = r + [""] * (len(header) - len(r))
        out.append(dict(zip(header, r)))
    return header, out



def vendor_path(imu_dir: Path, name: str) -> Path:
    """Vendor file location: imu/vendor/<name> once organized, imu/<name> before."""
    v = imu_dir / "vendor" / name
    return v if v.exists() else imu_dir / name


def deid_running() -> bool:
    """True if a python process is executing deidentify.py (ignores shells/greps that merely mention it)."""
    out = subprocess.run(["ps", "-eo", "pid=,args="], capture_output=True, text=True)
    for line in out.stdout.splitlines():
        pid, _, args = line.strip().partition(" ")
        if pid.isdigit() and int(pid) != os.getpid() and re.match(r"^\S*python[0-9.]*\s+\S*deidentify\.py\b", args):
            return True
    return False


def recently_modified(imu_dir: Path, seconds: int = RECENT_SECONDS) -> bool:
    now = time.time()
    for p in imu_dir.rglob("*"):
        try:
            if p.is_file() and now - p.stat().st_mtime < seconds:
                return True
        except OSError:
            pass
    return False


def organize_subject(sdir: Path, dry: bool) -> list[str]:
    """Move every non-raw, non-clean export file into imu/vendor/. -> names moved."""
    imu = sdir / "imu"
    vendor = imu / "vendor"
    moved = []
    for p in sorted(imu.iterdir()):
        if p.name in KEEP_DIRS or p.name in CLEAN_FILES:
            continue
        moved.append(p.name)
        if not dry:
            vendor.mkdir(exist_ok=True)
            shutil.move(str(p), str(vendor / p.name))
    legacy = sdir / "imu_clean"          # output folder of an earlier version of this tool
    if legacy.is_dir():
        moved.append("imu_clean/ (removed, regenerated as imu/<task>.csv)")
        if not dry:
            shutil.rmtree(legacy)
    return moved


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def clean_task(subject: str, imu_dir: Path, vendor_task: str, task_key: str,
               status_by_file: dict[str, str], height: str,
               columns_seen: "OrderedDict[str, tuple[str, str, str]]"):
    """-> (clean header, clean rows) or (None, None) if the file is missing."""
    src = vendor_path(imu_dir, f"{vendor_task}_trials.csv")
    if not src.exists():
        return None, None
    header, rows = read_wide(src)

    # decide the metric columns and their clean names, in vendor order
    metric_cols: list[tuple[str, str]] = []   # (vendor, clean)
    for h in header:
        if h in META or h.startswith(META_DROP_PREFIXES):
            continue
        if not wanted(task_key, h):
            continue
        name, unit = clean_name(h)
        metric_cols.append((h, name))
        key = (task_key, name)
        if key not in columns_seen:
            columns_seen[key] = (task_key, name, h, unit)
    names = [n for _, n in metric_cols]
    if len(set(names)) != len(names):
        dup = sorted({n for n in names if names.count(n) > 1})
        sys.exit(f"{subject} {vendor_task}: clean names collide: {dup}")

    front = ["subject", "task", "record_time", "condition"]
    if task_key == "sway":
        front.append("surface")
    front += ["condition_raw", "status", "h5_file", "age", "height_cm", "notes"]
    clean_header = front + names

    clean_rows = []
    for r in rows:
        h5 = r.get("File Name", "").strip()
        cond = normalize_condition(task_key, r.get("Condition", ""))
        row = {
            "subject": subject,
            "task": task_key,
            "record_time": r.get("Record Date/Time", "").strip(),
            "condition": cond["condition"],
            "surface": cond.get("surface", ""),
            "condition_raw": r.get("Condition", "").strip(),
            "status": status_by_file.get(h5, ""),
            "h5_file": h5,
            "age": r.get("Age", "").strip(),
            "height_cm": height,
            "notes": r.get("Trial Notes", "").strip(),
        }
        pid = re.sub(r"\D", "", r.get("Subject Public ID", ""))   # vendor writes "002*" sometimes
        if pid and int(pid) != int(subject[3:]):
            print(f"  WARNING {subject} {vendor_task}: file says subject {pid!r}", file=sys.stderr)
        for vendor, name in metric_cols:
            row[name] = r.get(vendor, "").strip()
        clean_rows.append([row.get(c, "") for c in clean_header])
    return clean_header, clean_rows


def write_csv(path: Path, header: list[str], rows: list[list[str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", type=Path, default=DEFAULT_DATASET,
                    help="Dataset root (default: %(default)s).")
    ap.add_argument("--preprocessed", type=Path, default=None,
                    help="Folder holding SubXXX/imu/ (default: <dataset>/preprocessed).")
    ap.add_argument("--subjects", nargs="*", default=None,
                    help="Only these subjects, e.g. 005 Sub006. Default: all with an imu/ folder.")
    ap.add_argument("--dry-run", action="store_true", help="Report what would be moved/written; change nothing.")
    ap.add_argument("--force", action="store_true",
                    help="Run even if deidentify.py is running or files were modified recently.")
    args = ap.parse_args()

    if deid_running() and not args.dry_run and not args.force:
        sys.exit("deidentify.py is still running - wait for it to finish (or pass --force).")

    pre = args.preprocessed or (args.dataset / "preprocessed")
    if not pre.is_dir():
        sys.exit(f"not a directory: {pre}")

    def norm(s: str) -> str:
        d = re.sub(r"\D", "", s)
        return f"Sub{int(d):03d}" if d else s

    want = {norm(s) for s in args.subjects} if args.subjects else None
    subjects = sorted(p for p in pre.glob("Sub*") if p.is_dir())
    pending = [p.name for p in subjects if not (p / "imu").is_dir()]
    subjects = [p for p in subjects if (p / "imu").is_dir() and (want is None or p.name in want)]

    print(f"preprocessed : {pre}")
    print(f"subjects     : {len(subjects)} with imu/  ({', '.join(p.name for p in subjects)})")
    if pending:
        print(f"not yet de-identified (no imu/ folder, skipped): {', '.join(pending)}")
    if args.dry_run:
        print("DRY RUN - nothing will be written")

    columns_seen: "OrderedDict[tuple[str, str], tuple[str, str, str, str]]" = OrderedDict()
    combined: dict[str, tuple["OrderedDict[str, None]", list[dict[str, str]]]] = {
        k: (OrderedDict(), []) for k in TASKS.values()
    }
    n_files = 0

    for sdir in subjects:
        subject = sdir.name
        imu_dir = sdir / "imu"
        if recently_modified(imu_dir) and not args.force:
            print(f"{subject}: files changed in the last {RECENT_SECONDS}s - still being written? skipped")
            continue
        moved = organize_subject(sdir, args.dry_run)
        status_by_file, height = read_xml(imu_dir)
        out_dir = imu_dir
        summary = [f"{len(moved)} file(s) -> vendor/"] if moved else ["already organized"]
        for vendor_task, task_key in TASKS.items():
            header, rows = clean_task(subject, imu_dir, vendor_task, task_key,
                                      status_by_file, height, columns_seen)
            if header is None:
                summary.append(f"{task_key}: MISSING")
                continue
            src_header = read_wide(vendor_path(imu_dir, f"{vendor_task}_trials.csv"))[0]
            n_src = sum(1 for h in src_header if h not in META and not h.startswith(META_DROP_PREFIXES))
            n_kept = len(header) - header.index("notes") - 1
            summary.append(f"{task_key}: {len(rows)} row(s), {n_kept}/{n_src} metrics")
            if not args.dry_run:
                write_csv(out_dir / f"{task_key}.csv", header, rows)
                n_files += 1
            cols, acc = combined[task_key]
            for h in header:
                cols.setdefault(h, None)
            acc.extend(dict(zip(header, r)) for r in rows)
        print(f"{subject}: " + " | ".join(summary))

    # combined tables + column dictionary
    all_dir = pre / ALL_DIR_NAME
    legacy_all = pre / "imu_clean_all"
    if legacy_all.is_dir():
        print(f"removing {legacy_all.name}/ (earlier output, replaced by {ALL_DIR_NAME}/)")
        if not args.dry_run:
            shutil.rmtree(legacy_all)
    if not args.dry_run:
        for task_key, (cols, acc) in combined.items():
            if not acc:
                continue
            header = list(cols)
            write_csv(all_dir / f"{task_key}.csv", header, [[r.get(c, "") for c in header] for r in acc])
        write_csv(all_dir / "columns.csv", ["task", "clean_name", "vendor_name", "unit"],
                  [list(v) for v in columns_seen.values()])
        print(f"\nwrote {n_files} per-subject files as {pre}/SubXXX/imu/<task>.csv")
        print(f"wrote combined tables + columns.csv under {all_dir}/")
    else:
        for task_key, (cols, acc) in combined.items():
            print(f"  combined {task_key}: {len(acc)} rows x {len(cols)} cols")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
