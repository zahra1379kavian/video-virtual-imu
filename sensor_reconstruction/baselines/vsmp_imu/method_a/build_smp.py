"""A3-A6 (CPU): raw model answers -> repaired, aggregated and refined SMP -> HY-Motion prompt.

Also writes the audit tables: valid answers, repairs, disagreement, corrections, the model's task
accuracy, and words about age, frailty or walking aids (PLAN.md section 11.7).

Run:  $PY -m method_a.build_smp --scope dev            (any environment; no GPU)
      $PY -m method_a.build_smp --scope dev --text-only    A-text diagnostic: fixed description per task
"""
import argparse
import json

import pandas as pd

from sensor_reconstruction.evaluation.route_comparison import manifest, paths

from . import smp


def folders(scope, route='A'):
    base = paths.ROUTES / route / scope
    return base / 'smp', base / 'smp_final'


def process_piece(raw, task):
    record = dict(part_id=raw['part_id'], answers=len(raw['answers']), malformed_json=0, missing_mandatory=0, repaired_answers=0)
    valid, repair_logs = [], []
    for text in raw['answers']:
        parsed = smp.parse_json(text)
        if parsed is None:
            record['malformed_json'] += 1
            continue
        fixed, log = smp.repair(parsed)
        if fixed is None:
            record['missing_mandatory'] += 1
            continue
        valid.append(fixed)
        repair_logs.append(log)
        record['repaired_answers'] += bool(log)
    aggregated, info = smp.aggregate(valid)
    record.update(valid_answers=len(valid), discarded=info['discarded'])
    if aggregated is None:
        return record, None
    refined, corrections = smp.refine(aggregated, task)
    prompt = smp.verbalize(refined, task)
    text = json.dumps(refined) + ' ' + ' '.join(raw['answers'])
    record.update(five_response_disagreement=info['five_response_disagreement'], vlm_activity_label=refined['vlm_activity_label'],
                  vlm_label_matches_task=refined['vlm_label_matches_task'], corrections=len(corrections),
                  steps=' > '.join(refined['primitive_sequence']), tempo=refined['execution_attributes']['tempo'],
                  amplitude=refined['execution_attributes']['amplitude'], repetition_count=refined['temporal_structure']['repetition_count'],
                  displacement=refined['execution_attributes']['global_displacement'], prompt=prompt, prompt_words=len(prompt.split()),
                  audit_terms_in_answers=';'.join(smp.audit_terms(text)), audit_terms_in_prompt=';'.join(smp.audit_terms(prompt)))
    final = dict(part_id=raw['part_id'], task=task, smp_aggregated=aggregated, smp_refined=refined, aggregation=info,
                 repair_logs=repair_logs, corrections=corrections, prompt=prompt)
    return record, final


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--scope', choices=['dev', 'eval'], required=True)
    parser.add_argument('--text-only', action='store_true')
    args = parser.parse_args()
    pieces = manifest.load('a_pieces', args.scope)
    route = 'A-text' if args.text_only else 'A'
    raw_folder, final_folder = folders(args.scope, route)
    final_folder.mkdir(parents=True, exist_ok=True)
    rows = []
    for row in pieces.itertuples():
        base = dict(part_id=row.part_id, clip_id=row.clip_id, subject=row.subject, task=row.task, condition=row.condition, duration_s=row.duration_s)
        if args.text_only:
            prompt = smp.PROTOCOL_TEXT[row.task, row.condition]
            paths.write_json(final_folder / f'{row.part_id}.json', dict(part_id=row.part_id, task=row.task, prompt=prompt, source='fixed protocol description; no video'))
            rows.append(base | dict(prompt=prompt, prompt_words=len(prompt.split()), discarded=False))
            continue
        source = raw_folder / f'{row.part_id}.json'
        if not source.is_file():
            rows.append(base | dict(status='not_described_yet'))
            continue
        record, final = process_piece(paths.read_json(source), row.task)
        rows.append(base | record | dict(status='discarded' if final is None else 'ok'))
        if final is not None:
            paths.write_json(final_folder / f'{row.part_id}.json', final)
    table = pd.DataFrame(rows)
    output = paths.RESULTS / 'method_a'
    output.mkdir(parents=True, exist_ok=True)
    table.to_csv(output / f'{args.scope}_{route}_smp.csv', index=False)
    if args.text_only:
        print(f'{len(table)} pieces with the fixed protocol description')
        return
    done = table[table.status.isin(['ok', 'discarded'])]
    ok = done[done.status == 'ok']
    answers = int(done.answers.sum())
    summary = dict(scope=args.scope, pieces=len(table), described=len(done), raw_answers=answers,
                   malformed_json_pct=round(100 * done.malformed_json.sum() / max(1, answers), 1),
                   missing_mandatory_pct=round(100 * done.missing_mandatory.sum() / max(1, answers), 1),
                   answers_needing_repair_pct=round(100 * done.repaired_answers.sum() / max(1, answers), 1),
                   pieces_discarded=int((done.status == 'discarded').sum()),
                   five_response_disagreement_pct=round(100 * ok.five_response_disagreement.mean(), 1) if len(ok) else None,
                   pieces_with_consistency_correction_pct=round(100 * (ok.corrections > 0).mean(), 1) if len(ok) else None,
                   vlm_task_accuracy_pct=round(100 * ok.vlm_label_matches_task.mean(), 1) if len(ok) else None,
                   vlm_task_accuracy_by_task={task: round(100 * part.vlm_label_matches_task.mean(), 1) for task, part in ok.groupby('task')},
                   pieces_with_audit_terms_in_answers_pct=round(100 * (ok.audit_terms_in_answers.fillna('') != '').mean(), 1) if len(ok) else None,
                   pieces_with_audit_terms_in_prompt_pct=round(100 * (ok.audit_terms_in_prompt.fillna('') != '').mean(), 1) if len(ok) else None,
                   median_prompt_words=float(ok.prompt_words.median()) if len(ok) else None, max_prompt_words=int(ok.prompt_words.max()) if len(ok) else None)
    paths.write_json(output / f'{args.scope}_{route}_smp_summary.json', summary)
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
