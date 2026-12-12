"""Audit trimmed videos and existing aligned IMUs from preprocessed, without recutting."""

import argparse
from pathlib import Path

from .common import DATA, write_json
from .preprocessed import SCHEMA, audit_pairs, audit_reference, freeze_pairs
from .snapshot import Snapshot


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True, help='A new run directory')
    parser.add_argument('--snapshot', type=Path, help='Reuse an existing content-locked data snapshot')
    parser.add_argument('--data-root', type=Path, default=DATA / 'preprocessed')
    parser.add_argument('--subjects', nargs='+', default=['all'])
    parser.add_argument('--cameras', nargs='+', default=['reference'], help='reference (default), all, or specific chN names')
    parser.add_argument('--alignment-run', default='latest')
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--copy-all', action='store_true')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    if args.snapshot:
        snapshot = Snapshot(args.snapshot)
        if snapshot.manifest['schema_version'] != SCHEMA:
            parser.error('The snapshot must contain preprocessed aligned pairs; create a new snapshot for this workflow.')
        if args.subjects != ['all'] or args.cameras != ['reference'] or args.alignment_run != 'latest':
            parser.error('A reused snapshot fixes its participant, camera and alignment-run selection.')
    else:
        freeze_pairs(args.data_root, args.output / 'snapshot', args.subjects, args.cameras, args.workers, args.copy_all, args.alignment_run)
        snapshot = Snapshot(args.output / 'snapshot')
    paired = audit_pairs(snapshot, args.output / 'paired')
    checked = audit_reference(snapshot, args.output / 'paired', args.output / 'reference')
    result = dict(input_scope='preprocessed trimmed videos and alignedData', aligned_trials=paired['trials'], pairs=paired['pairs'], documented_missing_tasks=len(paired['exclusions']), pair_issues=paired['issues'], reference_issues=checked['issues'], step_1_audit_complete=paired['issues'] == 0, step_1_independent_timing_validation_complete=bool(paired['pairs']) and paired['independently_validated_pairs'] == paired['pairs'], step_2_audit_complete=checked['issues'] == 0, step_2_reference_validated=False)
    write_json(args.output / 'status.json', result)
    print(result)
    return 0 if result['step_1_audit_complete'] and result['step_2_audit_complete'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
