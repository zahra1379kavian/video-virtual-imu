"""Phase 4, step 2: freeze the procedure before the evaluation run (PLAN.md section 10).

Writes `results/procedure_lock.json`: hashes of every code file in this folder, the prompts, pinned upstream
commits and model revisions, environment lock files, seeds, the piece and window rules, and the expected
results table of PLAN.md section 14 (written before any run). `check()` fails when a locked file has changed.

Run:  $PY -m route_comparison.lock write --note "after development review"
      $PY -m route_comparison.lock check
"""
import argparse
from datetime import datetime, timezone
import hashlib
import re

from . import paths

LOCK = paths.RESULTS / 'procedure_lock.json'
REVISIONS = {
    'Qwen/Qwen3-VL-8B-Instruct': '0c351dd01ed87e9c1b53cbc748cba10e6187ff3b',
    'tencent/HY-Motion-1.0': '620dd559f8d964aac2f82f1204fe6a35ad8ad14d',
    'Qwen/Qwen3-8B': 'b968826d9c46dd6066d109eabc6255188de91218',
    'openai/clip-vit-large-patch14': '32bd64288804d66eefd0ccbe215aa642df71cc41',
    'nvidia/Kimodo-SMPLX-RP-v1': '1419ba56b734c48bbafb41fefa84088ca94583b5',
    'meta-llama/Meta-Llama-3-8B-Instruct': '8afb486c1db24fe5011ec46dfbe5b5dccdb575c2',
    'McGill-NLP/LLM2Vec-Meta-Llama-3-8B-Instruct-mntp': '31474e395ada192e8ed1586db6be79fb3b70c9c0',
    'McGill-NLP/LLM2Vec-Meta-Llama-3-8B-Instruct-mntp-supervised': 'baa8ebf04a1c2500e61288e7dad65e8ae42601a7',
}
UPSTREAM = {'H-IAAC/POSE2IMU-Framework': '5866a7a9d541feaa58e1716a3744efd03a90c047',
            'nv-tlabs/kimodo (POSE2IMU submodule)': '1f05cd68e6d562a45be99ac5d7216652bb147d4e',
            'Tencent-Hunyuan/HY-Motion-1.0': '4e426f5a1021cbcf7f375458c37b840ee7225229'}


def sha(path):
    return hashlib.sha256(paths.Path(path).read_bytes()).hexdigest()


def code_hashes():
    files = sorted(p for folder in ['route_comparison', 'method_a', 'POSE2IMU', 'setup', 'jobs', 'tests'] for p in (paths.ROOT / folder).rglob('*')
                   if p.is_file() and p.suffix in ('.py', '.sh', '.yaml') and '__pycache__' not in p.parts)
    return {str(p.relative_to(paths.ROOT)): sha(p) for p in files}


def expected_results():
    """Section 14 of PLAN.md, copied so that the predictions are stored with the lock."""
    text = (paths.ROOT / 'PLAN.md').read_text()
    match = re.search(r'## 14\. Expected results, written before any run\n(.*?)\n## 15\.', text, re.S)
    return match.group(1).strip() if match else None


def build(note):
    from method_a import smp
    templates = paths.UPSTREAM / 'POSE2IMU-Framework/robot_emotions_vlm/prompt_templates'
    return dict(
        frozen_utc=datetime.now(timezone.utc).isoformat(), note=note,
        development_participants=paths.DEV_SUBJECTS, seeds=paths.SEEDS, classifier_seed=paths.CLASSIFIER_SEED,
        rules=dict(a_piece_max_s=paths.A_MAX_PIECE_S, b_window_s=paths.B_WINDOW_S, b_hop_s=paths.B_HOP_S, crossfade_s=paths.CROSSFADE_S,
                   intervals='pieces and windows are defined on the paired interval of each clip (paired_start_s..paired_end_s)',
                   seed_mean='a participant value is the mean over the seeds in which it is available (at least 3 of 5)'),
        code_sha256=code_hashes(), plan_sha256=sha(paths.ROOT / 'PLAN.md'), paper_spec_sha256=sha(paths.ROOT / 'docs/paper_spec.md'),
        prompts=dict(method_a_prompt_sha256=hashlib.sha256(smp.FULL_PROMPT.encode()).hexdigest(),
                     method_b_system_sha256=sha(templates / 'system.txt'), method_b_user_sha256=sha(templates / 'user.txt')),
        model_revisions=REVISIONS, upstream_commits=UPSTREAM,
        environments={name: sha(paths.ENVS / f'{name}.lock.txt') for name in ['vsmp', 'kimodo', 'openmmlab'] if (paths.ENVS / f'{name}.lock.txt').is_file()},
        frozen_extractor=str(paths.FROZEN), r0_procedure_lock_sha256=sha(paths.MAIN / 'procedure_lock.json'),
        manifest_sha256={name: sha(paths.RESULTS / 'manifest' / f'{name}.csv') for name in ['clips', 'a_pieces', 'b_windows', 'b_joined']},
        folds_sha256={scope: sha(paths.RESULTS / 'folds' / f'{scope}_folds.csv') for scope in ['dev', 'eval']},
        expected_results_plan_section_14=expected_results())


def check():
    lock = paths.read_json(LOCK)
    current = code_hashes()
    changed = sorted(name for name, digest in lock['code_sha256'].items() if current.get(name) != digest)
    added = sorted(set(current) - set(lock['code_sha256']))
    return changed, added


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('action', choices=['write', 'check'])
    parser.add_argument('--note', default='')
    parser.add_argument('--amend', action='store_true', help='replace an existing lock; the previous one is kept with a time stamp')
    args = parser.parse_args()
    if args.action == 'write':
        if LOCK.is_file():
            if not args.amend:
                raise SystemExit('A procedure lock exists. Use --amend to replace it (the old lock is kept).')
            LOCK.rename(LOCK.with_name(f'procedure_lock_superseded_{datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")}.json'))
        lock = build(args.note)
        paths.write_json(LOCK, lock)
        print(f'locked {len(lock["code_sha256"])} code files -> {LOCK}')
    else:
        changed, added = check()
        print('changed since lock:', changed or 'none')
        print('added since lock:', added or 'none')
        raise SystemExit(1 if changed else 0)


if __name__ == '__main__':
    main()
