#!/usr/bin/env python3
"""One-screen status of the running jobs: what is done, how fast, what is left, and the newest outputs.

    python3 jobs/status.py                 evaluation run (default)
    python3 jobs/status.py --scope dev
    watch -n 60 python3 jobs/status.py     refresh every minute

Reads only files (logs, output folders); it never touches a running job. Standard library only.
"""
from study_paths import STUDY_STORE

import argparse
import json
import re
import statistics
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOGS = ROOT / 'jobs/logs'
OUT = (STUDY_STORE / 'outputs/routes_20261110')
SEEDS = 5


def run(command):
    try:
        return subprocess.run(command, shell=True, capture_output=True, text=True, timeout=15).stdout.strip()
    except Exception:
        return ''


def count(folder, pattern):
    folder = Path(folder)
    return sum(1 for _ in folder.glob(pattern)) if folder.exists() else 0


def extracted(route, scope):
    """Units extracted for one route: from the extraction receipts when a step has finished (fast), otherwise by
    counting result files in the unit folders (slow on a full run: tens of thousands of folders)."""
    base = OUT / route / scope
    receipts = sorted(base.glob('extraction*.json'))
    if receipts:
        done = 0
        for path in receipts:
            try:
                done += sum(r['status'] != 'failed' for r in json.loads(path.read_text()))
            except Exception:
                pass
        return done
    return count(base / 'units', '**/comparison/report.json')


def lines(path):
    path = Path(path)
    return path.read_text(errors='ignore').splitlines() if path.is_file() else []


def pace(log_names, pattern=r'^\[(\d+)/(\d+)\].*? (\d+) s\s*$'):
    """Median seconds per unit from the progress lines of one or more logs."""
    seconds = []
    for name in log_names:
        for line in lines(LOGS / name):
            match = re.match(pattern, line)
            if match:
                seconds.append(float(match.group(3)))
    return statistics.median(seconds[-60:]) if seconds else None


def manifest_counts(scope):
    def rows(name):
        return max(len(lines(ROOT / 'results/manifest' / f'{name}.csv')) - 1, 0), lines(ROOT / 'results/manifest' / f'{name}.csv')
    out = {}
    for name in ['clips', 'a_pieces', 'b_windows']:
        total, content = rows(name)
        out[name] = sum(1 for line in content[1:] if line.startswith(scope + ','))
    return out


def hours(seconds):
    if seconds is None:
        return '?'
    return f'{seconds / 3600:.1f} h' if seconds >= 3600 else f'{seconds / 60:.0f} min'


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--scope', choices=['dev', 'eval'], default='eval')
    scope = parser.parse_args().scope
    n = manifest_counts(scope)
    clips, pieces = n['clips'], n['a_pieces']
    a, b = OUT / 'A' / scope, OUT / 'B' / scope
    windows = sum(len(lines(p)) for p in (b / 'qwen').glob('*/kimodo_window_prompt_catalog.jsonl')) if (b / 'qwen').exists() else 0
    windows_total = len(lines(b / 'anchors/kimodo_anchor_catalog.jsonl')) or n['b_windows']
    described_clips = count(b / 'qwen', '*/kimodo_window_prompt_catalog.jsonl')

    hy_remote = (LOGS / 'sockeye_hymotion.enabled').is_file()      # Method A motions are generated on Sockeye
    ki_remote = (LOGS / 'sockeye_kimodo.enabled').is_file()        # 4 of the 5 Kimodo seeds are generated on Sockeye
    de_remote = (LOGS / 'sockeye_describe.enabled').is_file()      # Method B's sentences are written on Sockeye (8 jobs, 2 GPUs each)
    # step, done, total, seconds per unit (measured or from the development run), parallel processes, where it runs
    steps = [
        ('A  describe pieces (Qwen3-VL, both GPUs)', count(a / 'smp', '*.json'), pieces, pace([f'a_describe_{scope}.log']) or 110, 1, 'GPU'),
        ('A  motions (HY-Motion, on Sockeye)' if hy_remote else 'A  motions (HY-Motion, 1 process per GPU)', count(a / 'motion', '*.npz'), pieces,
         pace([f'a_motion_A_{scope}_0.log', f'a_motion_A_{scope}_1.log']) or 34, 6 if hy_remote else 2, 'SOCKEYE' if hy_remote else 'GPU'),
        ('A  IMUSim (pieces + clips, CPU)', count(a / 'imu/pieces', '*.npz') + count(a / 'imu/clips', '*.npz'), pieces + clips, 0.5, 1, 'CPU'),
        ('A  grounding, 5 folds (CPU)', count(a / 'grounded', 'fold_*/clips/*.npz'), clips * 5, 4.0, 1, 'CPU'),
        ('A-known grounding, 5 folds (CPU)', count(OUT / 'A-known' / scope / 'grounded', 'fold_*/clips/*.npz'), clips * 5, 4.0, 1, 'CPU'),
        ('A  feature extraction, all A routes (CPU)', sum(extracted(r, scope) for r in ['A-camera', 'A', 'A-known']),
         (clips + pieces) * SEEDS + 2 * (clips * 5 + pieces) * SEEDS, 0.1, 1, 'CPU'),
        ('B  pose (ViTPose + MotionBERT, 4 processes per GPU)', count(b / 'pose', '*/*/*/b1_receipt.json'), clips, 80, 5, 'GPU'),
        ('B  window sentences (Qwen3-VL, on Sockeye)' if de_remote else 'B  window sentences (Qwen3-VL, both GPUs)',
         windows if described_clips < clips else windows_total, windows_total, 22, 7 if de_remote else 1, 'GPU'),
        ('B  Kimodo windows (1 seed here, 4 on Sockeye)' if ki_remote else 'B  Kimodo windows x 5 seeds (1 process per GPU)',
         sum(len(lines(p)) for p in (b / 'kimodo').glob('seed_*/*/kimodo_generation_manifest.jsonl')) if (b / 'kimodo').exists() else 0,
         windows_total * SEEDS, 4.5, 10 if ki_remote else 2, 'GPU'),
        ('B  joined version (1 seed here, 4 on Sockeye)' if ki_remote else 'B  joined version, clips x 5 seeds (1 process per GPU)',
         count(b / 'kimodo_joined', 'seed_*/*/generation_config.json'), clips * SEEDS, 17, 10 if ki_remote else 2, 'GPU'),
        ('B  raw virtual IMU (CPU)', count(b / 'imu_raw', '*/seed_*/*.npz'), (windows_total + clips) * SEEDS, 0.15, 1, 'CPU'),
        ('B  variants B / B-folds (CPU)', count(b / 'fitted', 'fold_*/clips/*.npz'), clips * 5, 1.5, 1, 'CPU'),
        ('B  feature extraction, all B routes (CPU)', sum(extracted(r, scope) for r in ['B-camera', 'B', 'B-folds']),
         (clips + windows_total) * SEEDS + 2 * (clips * 5 + windows_total) * SEEDS, 0.1, 1, 'CPU'),
    ]

    print(f'=== VSMP_IMU job status, {scope} run, {time.strftime("%a %d %b %H:%M")} ===')
    sessions = run('tmux ls 2>/dev/null | cut -d: -f1 | tr "\\n" " "')
    print(f'tmux sessions : {sessions or "none running"}')
    gpu = run('nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits')
    for line in gpu.splitlines():
        i, used, total, util = [x.strip() for x in line.split(',')]
        print(f'GPU {i}         : {int(used) / 1024:.1f} / {int(total) / 1024:.1f} GB, {util} % busy')
    expiry = run("klist 2>/dev/null | sed -n 5p | awk '{print $3, $4}'")
    share = 'reachable' if Path('/mnt/TeamShare/Data_Masterfile').exists() else 'NOT reachable (run kinit)'
    print(f'TeamShare     : {share}; Kerberos ticket valid until {expiry or "?"}')
    print()
    print(f'{"step":54s} {"done":>13s} {"left":>9s}')
    remaining_gpu = remaining_cpu = 0.0
    for name, done, total, seconds, parallel, kind in steps:
        done = min(done, total)
        left = (total - done) * seconds / parallel
        if kind == 'GPU':
            remaining_gpu += left
        elif kind == 'CPU':
            remaining_cpu += left
        state = 'done' if done >= total and total else hours(left)
        bar = '#' * int(20 * done / total) if total else ''
        print(f'{name:54s} {done:6d}/{total:<6d} {state:>9s}  {bar}')
    report_done = (LOGS / f'{scope}_report.done').is_file()
    print(f'{"Report (tables, figures, REPORT_" + scope + ".md)":54s} {"done" if report_done else "waits for both chains":>23s}')
    print()
    finish = time.time() + remaining_gpu + 1.25 * 3600 * (remaining_gpu > 0)
    print(f'GPU work left : {hours(remaining_gpu)} (steps run one after the other); CPU steps overlap with it')
    if remaining_gpu > 0:
        print(f'Expected end  : about {time.strftime("%a %H:%M", time.localtime(finish))} (GPU steps + about 1.25 h of CPU steps and report at the end)')
    socket = run('ssh -O check sockeye 2>&1')
    connected = 'Master running' in socket
    queue = run("ssh -o BatchMode=yes -o ConnectTimeout=8 sockeye \"squeue -h -u \\$USER -o '%j %T' | sort | uniq -c | tr '\\n' ';'\"") if connected else ''
    made = len(lines(a / 'sockeye/generated_on_sockeye.txt'))
    print(f'Sockeye       : {"connected" if connected else "NOT connected: run  ssh sockeye  on this server (password + Duo)"}'
          f'; jobs there: {" ".join(queue.split()) or "none"}; Method A motions made there: {made}, descriptions: {len(lines(a / "sockeye/described_on_sockeye.txt"))}')
    for name in ['sockeye_describe_a.log', 'sockeye_hymotion.log', 'sockeye_describe.log', 'sockeye_kimodo.log']:
        last = lines(LOGS / name)[-1:] if (LOGS / name).is_file() else []
        if last:
            print(f'  {name:23s}: {last[0][:150]}')

    problems = []
    for log in sorted(LOGS.glob(f'*{scope}*.log')):
        text = log.read_text(errors='ignore')
        failed = len(re.findall(r'FAILED|Traceback \(most recent call last\)|CUDA out of memory', text))
        if failed:
            problems.append(f'{log.name}: {failed}')
    print(f'Problems in logs: {", ".join(problems) if problems else "none"}')

    newest = sorted((a / 'smp').glob('*.json'), key=lambda p: p.stat().st_mtime)[-3:] if (a / 'smp').exists() else []
    if newest:
        print()
        print('Newest descriptions (Method A, first of the 5 answers):')
        for path in newest:
            try:
                record = json.loads(path.read_text())
                answer = record['answers'][0]
                label = re.search(r'"activity_label"\s*:\s*"([^"]*)"', answer)
                steps_found = re.search(r'"primitive_sequence"\s*:\s*\[([^\]]*)\]', answer)
                print(f'  {record["part_id"][:46]:46s} {record["seconds"]:5.0f} s | {label.group(1) if label else "?"} | {" > ".join(re.findall(chr(34) + "([^" + chr(34) + "]+)" + chr(34), steps_found.group(1))) if steps_found else ""}'[:170])
            except Exception as error:
                print(f'  {path.name}: could not read ({error})')
    catalogs = sorted((b / 'qwen').glob('*/kimodo_window_prompt_catalog.jsonl'), key=lambda p: p.stat().st_mtime)[-2:] if (b / 'qwen').exists() else []
    if catalogs:
        print('Newest window sentences (Method B):')
        for path in catalogs:
            for line in lines(path)[:2]:
                entry = json.loads(line)
                print(f'  {entry["prompt_id"][-34:]:34s} | {entry["prompt_text"]}'[:170])
    print()
    print('Logs: jobs/logs/   Heavy outputs: outputs/<route>/' + scope + '/   Tables and figures: results/, figures/')


if __name__ == '__main__':
    main()
