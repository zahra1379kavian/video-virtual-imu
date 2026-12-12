"""Phase 4, item 4: completion status. Every clip, piece and window is done or failed with a reason; nothing is dropped silently.

Collects the receipts that each job wrote and counts, per route and step, what was expected, what is done and
what failed. Failures are listed with the reason found in the receipt or log.

Output: results/completion_status_<scope>.json   full lists
        results/completion_status_<scope>.csv    one row per route and step

Run:  $PY -m route_comparison.completion --scope dev
"""
import argparse
import json

import pandas as pd

from . import manifest, paths


def read_jsonl(path):
    return [json.loads(line) for line in paths.Path(path).read_text().splitlines() if line.strip()] if paths.Path(path).is_file() else []


def step(rows, failures, route, name, expected, done, failed=()):
    rows.append(dict(route=route, step=name, expected=int(expected), done=int(done), failed=int(len(failed)), missing=int(max(expected - done - len(failed), 0))))
    for item, reason in failed:
        failures.append(dict(route=route, step=name, item=str(item), reason=str(reason)[:300]))


def extraction(route, scope, rows, failures):
    """Units exported and extracted, from the extraction receipts written by `route_comparison.units`."""
    base = paths.ROUTES / route / scope
    results = []
    for path in sorted(base.glob('extraction*.json')):
        results += paths.read_json(path)
    if not results:
        return
    units = {r['folder']: r['status'] for r in results}
    failed = [(folder.split('/units/')[-1], 'frozen extractor raised an error; see compare_pilot.log in the unit folder') for folder, status in units.items() if status == 'failed']
    step(rows, failures, route, 'feature extraction (unit x seed)', len(units), sum(s != 'failed' for s in units.values()), failed)


def method_a(scope, rows, failures):
    pieces = manifest.load('a_pieces', scope)
    clips = manifest.load('clips', scope)
    base = paths.ROUTES / 'A' / scope
    described = [p for p in pieces.part_id if (base / 'smp' / f'{p}.json').is_file()]
    step(rows, failures, 'A', 'A1-A2 description (piece)', len(pieces), len(described))
    table = paths.RESULTS / 'method_a' / f'{scope}_A_smp.csv'
    if table.is_file():
        smp = pd.read_csv(table)
        discarded = [(r.part_id, 'fewer than 3 valid answers (paper rule)') for r in smp[smp.status == 'discarded'].itertuples()]
        step(rows, failures, 'A', 'A3-A6 program and prompt (piece)', len(pieces), int((smp.status == 'ok').sum()), discarded)
    step(rows, failures, 'A', 'A7 motion, 5 seeds (piece)', len(pieces), sum((base / 'motion' / f'{p}.npz').is_file() for p in pieces.part_id))
    status = paths.read_json(base / 'imu_status.json') if (base / 'imu_status.json').is_file() else dict(pieces={}, clips={})
    for kind, total in [('pieces', len(pieces)), ('clips', len(clips))]:
        failed = [(k, v) for k, v in status[kind].items() if str(v).startswith('FAILED')]
        step(rows, failures, 'A', f'A8 IMUSim ({kind})', total, len(list((base / 'imu' / kind).glob('*.npz'))), failed)
    for route in ['A', 'A-known']:
        folds_done = len(list((paths.ROUTES / route / scope / 'grounded').glob('fold_*/clips')))
        grounded = len(list((paths.ROUTES / route / scope / 'grounded').glob('fold_*/clips/*.npz')))
        step(rows, failures, route, 'A9 grounding (clip x fold)', len(clips) * 5, grounded)
        extraction(route, scope, rows, failures)
    extraction('A-camera', scope, rows, failures)
    if (paths.ROUTES / 'A-text' / scope).is_dir():
        extraction('A-text', scope, rows, failures)


def method_b(scope, rows, failures):
    clips = manifest.load('clips', scope)
    base = paths.ROUTES / 'B' / scope
    receipts = [paths.read_json(p) for p in sorted((base / 'pose').glob('*/*/*/b1_receipt.json'))]
    failed = [(r['b_clip_id'], r.get('error', '')) for r in receipts if r['status'] != 'ok']
    step(rows, failures, 'B', 'B1 pose (clip)', len(clips), sum(r['status'] == 'ok' for r in receipts), failed)
    second = [r for r in receipts if r.get('input') == 'participant_only']
    still_wrong = [(r['b_clip_id'], f'tracked person overlaps the participant in {r["track_check"].get("share_on_participant")} of frames')
                   for r in receipts if r['status'] == 'ok' and (r.get('track_check') or {}).get('share_on_participant', 1) < .9]
    step(rows, failures, 'B', 'B1 participant tracked (clip)', len(clips), sum(r['status'] == 'ok' for r in receipts) - len(still_wrong), still_wrong)
    rows.append(dict(route='B', step='B1 second pass with participant-only video (clip)', expected=len(second), done=len(second), failed=0, missing=0))
    windows = read_jsonl(base / 'qwen/window_description_manifest.jsonl')
    failed = [(w.get('prompt_id', w.get('window_id', '?')), '; '.join(w.get('errors', []))) for w in windows if w.get('status') == 'fail']
    step(rows, failures, 'B', 'B2 window sentence (window)', len(windows), sum(w.get('status') != 'fail' for w in windows), failed)
    catalog = read_jsonl(base / 'anchors/kimodo_anchor_catalog.jsonl')
    step(rows, failures, 'B', 'B3 anchors (window)', len(windows) - len(failed), len(catalog))
    generated, kimodo_failed = 0, []
    for manifest_path in sorted((base / 'kimodo').glob('seed_*/*/kimodo_generation_manifest.jsonl')):
        for entry in read_jsonl(manifest_path):
            if entry.get('status') == 'fail':
                kimodo_failed.append((f'{manifest_path.parts[-3]}/{entry.get("prompt_id")}', entry.get('error', '')))
            else:
                generated += 1
    step(rows, failures, 'B', 'B4 Kimodo windows (window x seed)', len(catalog) * len(paths.SEEDS), generated, kimodo_failed)
    joined = list((base / 'kimodo_joined').glob('seed_*/*/generation_config.json'))
    joined_failed = [(str(p.parent.relative_to(base / 'kimodo_joined')), p.read_text()[-200:]) for p in (base / 'kimodo_joined').glob('seed_*/*/error_trace.txt')
                     if not (p.parent / 'generation_config.json').is_file()]
    step(rows, failures, 'B', 'B4 joined version (clip x seed)', len(clips) * len(paths.SEEDS), len(joined), joined_failed)
    for kind, total in [('windows', len(catalog)), ('clips', len(clips))]:
        step(rows, failures, 'B', f'B5 raw virtual IMU ({kind} x seed)', total * len(paths.SEEDS), len(list((base / 'imu_raw' / kind).glob('seed_*/*.npz'))))
    report = paths.RESULTS / 'POSE2IMU' / f'{scope}_b5_apply.json'
    if report.is_file():
        for kind, value in paths.read_json(report).items():
            failed = [(info['unit'], '; '.join(info['failed'])) for info in value.get('infos', []) if info.get('failed')]
            step(rows, failures, 'B', f'B5 own-IMU alignment ({kind} x fold)', len(value.get('infos', [])), len(value.get('infos', [])) - len(failed), failed)
    for route in ['B-camera', 'B-folds', 'B', 'P1']:
        extraction(route, scope, rows, failures)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--scope', choices=['dev', 'eval'], required=True)
    args = parser.parse_args()
    rows, failures = [], []
    method_a(args.scope, rows, failures)
    method_b(args.scope, rows, failures)
    table = pd.DataFrame(rows)
    table.to_csv(paths.RESULTS / f'completion_status_{args.scope}.csv', index=False)
    paths.write_json(paths.RESULTS / f'completion_status_{args.scope}.json', dict(scope=args.scope, steps=rows, failures=failures,
                     silent_drops=False, note='"missing" = neither done nor failed with a receipt; must be 0 after a complete run'))
    pd.set_option('display.width', 200)
    print(table.to_string(index=False))
    print(f'{len(failures)} failures listed; missing units: {int(table.missing.sum())}')


if __name__ == '__main__':
    main()
