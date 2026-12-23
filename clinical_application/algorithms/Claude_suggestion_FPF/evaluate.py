"""Fall-history classification, one test at a time, used three times: IMU only, video only, IMU + video.

Each model sees one test and one source: the real worn sensors (frozen UniMTS embedding and IMU
movement features) or the video (frozen MotionBERT embedding of the 2D keypoints and video movement
features). The two sources are joined only by averaging the finished probabilities of the same
person. See PROTOCOL.md.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import time
import warnings

for name in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS']:
    os.environ[name] = '1'

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_selection import f_classif
from sklearn.linear_model import LogisticRegression
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score

from classification_predictio_task.algorithms.ssl_tug_transfer import evaluate as legacy
from .paths import DATA_ROOT, LOCAL


TASKS = ['walking', 'turn_360', 'sit_to_stand', 'tug', 'sway_eyes_open', 'sway_eyes_closed']
LABELS = ['prior2', 'recurrent']
STRENGTH = 1.                 # ridge C, fixed before the run; nothing is tuned on the participants
SENSITIVITY = [.01, 100.]     # declared check that the result does not hinge on that number
FEATURE_COUNT = 20
MINIMUM_CASES = 4
SOURCES = {'imu': 'imu', 'video': 'video_pose'}  # embedding source -> modality name in the feature catalog
ARMS = ['embedding', 'features', 'embedding+features']
MAIN_ARMS = ['embedding', 'embedding+features']   # both are reported as main results; 'features' is the reference
SITES = 'core4'                                   # lumbar, sternum and both feet
FILES = {'imu': f'embeddings_imu_{SITES}.csv', 'video': 'embeddings_video.csv'}
ANALYSES = ['paired', 'imu_all']                  # paired: people with both sources (the three uses); imu_all: worn sensors of everyone
STATE = {}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            digest.update(block)
    return digest.hexdigest()


def auc(truth, score):
    """Area under the ROC curve; ties count one half. NaN when only one class is present."""
    truth, score = np.asarray(truth) == 1, np.asarray(score, dtype=float)
    cases, controls = int(truth.sum()), int((~truth).sum())
    if not cases or not controls:
        return float('nan')
    ranks = rankdata(score)
    return float((ranks[truth].sum() - cases * (cases + 1) / 2) / (cases * controls))


def rotate(train, test):
    """Training-only standardisation, unit total variance, then a rotation that keeps everything.

    A ridge model on the rotated columns gives the same predictions as on the original columns.
    """
    mean, scale = train.mean(0), train.std(0)
    keep = scale > 1e-9
    if not keep.any():
        return np.zeros((len(train), 1)), np.zeros((len(test), 1))
    left = (train[:, keep] - mean[keep]) / scale[keep] / np.sqrt(keep.sum())
    right = (test[:, keep] - mean[keep]) / scale[keep] / np.sqrt(keep.sum())
    if left.shape[1] <= left.shape[0]:
        return left, right
    u, s, vt = np.linalg.svd(left, full_matrices=False)
    rank = s > 1e-10 * s[0]
    return u[:, rank] * s[rank], right @ vt[rank].T


def ridge(train, y, test, strength):
    model = LogisticRegression(penalty='l2', C=strength, solver='lbfgs', tol=1e-6, max_iter=5000)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', ConvergenceWarning)
        model.fit(train, y)
    return model.predict_proba(train)[:, 1], model.predict_proba(test)[:, 1]


def feature_block(frame, catalog):
    """Hand-made features of this task and source. The pipeline picks its own features for every
    fit: it ranks all features of the task on the training people only (ANOVA F) and keeps the
    strongest FEATURE_COUNT.

    A video measure exists once per camera; the copy that most training people have is kept
    (the rule of the earlier pipeline, `dedup_cameras`). Then: measures that 75 % of the
    training people have, median fill, standardise, all with the training people only.
    """
    values, where = frame.to_numpy(dtype=float), {subject: index for index, subject in enumerate(frame.index)}
    identities = frame.columns.to_numpy()
    described = catalog.loc[frame.columns]
    construct = pd.factorize(described[legacy.CONSTRUCT_KEYS].fillna('').astype(str).agg('|'.join, axis=1))[0]
    camera = described['channel'].map(legacy.channel_rank).to_numpy()
    copies = len(np.unique(construct)) < len(construct)

    def prepared(train, test):
        left, right = values[[where[s] for s in train]], values[[where[s] for s in test]]
        kept = np.arange(values.shape[1])
        if copies:
            present = np.isfinite(left).sum(0)
            order = np.lexsort((camera, -present, construct))
            first = np.r_[True, construct[order][1:] != construct[order][:-1]]
            pick = np.sort(order[first])
            left, right, kept = left[:, pick], right[:, pick], kept[pick]
        keep = np.isfinite(left).mean(0) >= .75
        left, right, kept = left[:, keep], right[:, keep], kept[keep]
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            median = np.nanmedian(left, axis=0)
        left, right = np.where(np.isfinite(left), left, median), np.where(np.isfinite(right), right, median)
        varying = left.std(0) > 1e-12
        left, right, kept = left[:, varying], right[:, varying], kept[varying]
        mean, scale = left.mean(0), left.std(0)
        return (left - mean) / scale, (right - mean) / scale, identities[kept]

    def build(train, test, y):
        left, right, _ = prepared(train, test)
        return top_features(left, right, y)

    def names(train, y, count=None):
        """Identities of the features this training set picks, strongest first."""
        left, _, columns = prepared(train, train[:1])
        return columns[ranking(left, y)[:count or FEATURE_COUNT]].tolist()

    build.names = names
    return build


def ranking(left, y):
    """Columns ordered by the ANOVA F statistic of the cases against the others, strongest first.

    F = spread between the two group means / spread inside the groups (for two groups, the
    squared t statistic). A feature that separates the groups perfectly (F infinite) is first.
    """
    if not left.shape[1]:
        return np.zeros(0, dtype=int)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        scores = f_classif(left, y)[0]
    return np.argsort(-np.where(np.isnan(scores), 0., scores), kind='stable')


def top_features(left, right, y):
    if not left.shape[1]:
        return np.zeros((len(left), 1)), np.zeros((len(right), 1))
    selected = ranking(left, y)[:FEATURE_COUNT]
    return left[:, selected], right[:, selected]


def base_model(build, train, test, y, strength):
    """One ridge model of one task and one source, fitted on `train` people only.

    train and test are positions of people in the cohort. Only y[train] is read.
    build(fit, score, labels_of_fit) returns the two input matrices.
    """
    train, test = np.asarray(train), np.asarray(test)
    labels = np.asarray(y)[train]
    a, b = rotate(*build(train, test, labels))
    fitted, held_out = ridge(a, labels, b, strength)
    return dict(test=held_out, train=fitted)


def evaluate_task(label, analysis, task, y, cohort, arms, strength=STRENGTH, people=True, chosen=None):
    """All models of one task on one cohort. y is aligned with cohort (a list of participants).

    Leave-pair-out: one case and one control are held out together, every model is fitted on
    the other people, and the pair is scored. Leave-one-out gives each person one held-out
    probability for the flag counts. If `chosen` is a list, it receives how often each feature
    was picked over the leave-pair-out training sets.
    """
    sources = ['imu', 'video'] if analysis == 'paired' else ['imu']
    y, names = np.asarray(y), np.asarray(cohort)
    builders = {}
    for source in sources:
        where = {subject: index for index, subject in enumerate(STATE['embedding_subjects'][source, task])}
        rows_of = np.array([where[subject] for subject in cohort])
        matrix = STATE['embedding'][source, task]
        builders[source, 'embedding'] = lambda a, b, labels, matrix=matrix, rows_of=rows_of: (matrix[rows_of[a]], matrix[rows_of[b]])
        if 'features' in arms:
            build = feature_block(*STATE['features'][source, task])
            STATE.setdefault('feature_names', {})[source, task] = build.names
            builders[source, 'features'] = lambda a, b, labels, build=build: build(names[a].tolist(), names[b].tolist(), labels)

    def models(train, test):
        fits = {key: base_model(build, train, test, y, strength) for key, build in builders.items()}

        def joined(keys):
            return {part: np.mean([fits[key][part] for key in keys], axis=0) for part in ['test', 'train']}

        outputs = {}
        for source in sources:
            outputs[source, 'embedding'] = fits[source, 'embedding']
            if 'features' in arms:
                outputs[source, 'features'] = fits[source, 'features']
                outputs[source, 'embedding+features'] = joined([(source, 'embedding'), (source, 'features')])
        if len(sources) == 2:
            for arm in arms:
                parts = ['embedding', 'features'] if arm == 'embedding+features' else [arm]
                outputs['combined', arm] = joined([(source, part) for source in sources for part in parts])
        return outputs

    everyone = np.arange(len(cohort))
    pairs, persons, picked, fits = [], [], {}, 0
    for case in np.flatnonzero(y == 1):
        for control in np.flatnonzero(y == 0):
            train = everyone[(everyone != case) & (everyone != control)]
            if chosen is not None and 'features' in arms:
                fits += 1
                for source in sources:
                    for name in STATE['feature_names'][source, task](names[train].tolist(), y[train]):
                        picked[source, name] = picked.get((source, name), 0) + 1
            for (modality, arm), values in models(train, np.array([case, control])).items():
                pairs.append(dict(label=label, analysis=analysis, task=task, modality=modality, arm=arm, case=cohort[case], control=cohort[control], p_case=float(values['test'][0]), p_control=float(values['test'][1])))
    if people:
        for person in everyone:
            train = everyone[everyone != person]
            for (modality, arm), values in models(train, np.array([person])).items():
                persons.append(dict(label=label, analysis=analysis, task=task, modality=modality, arm=arm, subject=cohort[person], truth=int(y[person]), probability=float(values['test'][0]), threshold=float(y[train].mean()), apparent_auc=auc(y[train], values['train'])))
    if chosen is not None:
        chosen.extend(dict(label=label, analysis=analysis, task=task, modality=source, feature_id=name, training_sets=fits, picked=count) for (source, name), count in picked.items())
    return pairs, persons


KEYS = ['label', 'analysis', 'task', 'modality', 'arm']


def pair_auc(pairs):
    """Leave-pair-out AUC: share of case-control pairs ranked correctly, ties one half."""
    pairs = pairs.assign(correct=np.where(pairs.p_case > pairs.p_control, 1., np.where(pairs.p_case == pairs.p_control, .5, 0.)))
    return pairs.groupby(KEYS).correct.mean().rename('auc')


def summarise(pairs, persons, bootstraps=2000, seed=7):
    pairs, persons = pd.DataFrame(pairs), pd.DataFrame(persons)
    pairs['correct'] = np.where(pairs.p_case > pairs.p_control, 1., np.where(pairs.p_case == pairs.p_control, .5, 0.))
    rng = np.random.default_rng(seed)
    rows = []
    for identity, group in pairs.groupby(KEYS):
        table = group.pivot(index='case', columns='control', values='correct').to_numpy()
        cases, controls = table.shape
        # People are resampled; the models are not refitted, so the interval is approximate.
        draws = [table[np.ix_(rng.integers(0, cases, cases), rng.integers(0, controls, controls))].mean() for _ in range(bootstraps)]
        low, high = np.percentile(draws, [2.5, 97.5])
        row = dict(zip(KEYS, identity)) | dict(n=cases + controls, cases=cases, pairs=cases * controls, pairs_correct=float(table.sum()), auc=float(table.mean()), auc_ci_low=low, auc_ci_high=high, auc_without_one_case_min=float(table.mean(1).min() if cases < 2 else min(np.delete(table, index, axis=0).mean() for index in range(cases))), auc_without_one_case_max=float(max(np.delete(table, index, axis=0).mean() for index in range(cases)) if cases > 1 else table.mean()))
        if len(persons):
            mine = persons.loc[(persons[KEYS] == pd.Series(dict(zip(KEYS, identity)))).all(axis=1)]
            flagged, truth = mine.probability.ge(mine.threshold), mine.truth.eq(1)
            tp, fp, fn, tn = int((flagged & truth).sum()), int((flagged & ~truth).sum()), int((~flagged & truth).sum()), int((~flagged & ~truth).sum())
            row.update(in_sample_auc=float(mine.apparent_auc.mean()), flagged_cases=tp, missed_cases=fn, false_alarms=fp, correct_controls=tn, recall=tp / max(tp + fn, 1), specificity=tn / max(tn + fp, 1), precision=tp / (tp + fp) if tp + fp else np.nan)
        rows.append(row)
    return pairs, persons, pd.DataFrame(rows)


def load_state(embeddings=LOCAL, data_root=DATA_ROOT, with_features=True):
    X, catalog, labels = legacy.load_inputs(data_root)
    X = X.replace([np.inf, -np.inf], np.nan)
    state = dict(labels=labels, embedding={}, embedding_subjects={}, features={})
    for source in SOURCES:
        path = Path(embeddings) / FILES[source]
        if not path.is_file():
            continue
        table = pd.read_csv(path)
        columns = [column for column in table if column.startswith('e') and column[1:].isdigit()]
        assert len(columns) == 512 and not table.duplicated(['subject', 'task']).any()
        for task, group in table.groupby('task'):
            group = group.loc[group.subject.isin(labels.index)].sort_values('subject')
            state['embedding'][source, task] = group[columns].to_numpy(dtype=float)
            state['embedding_subjects'][source, task] = group.subject.tolist()
        if with_features:
            for task in TASKS:
                keep = catalog.movement_group.eq(task) & catalog.modality.eq(SOURCES[source])
                state['features'][source, task] = (X.loc[:, keep], catalog.loc[keep])
    return state


def cohorts(state, label_values, analyses=None):
    """People per task: 'paired' has both sources, 'imu_all' has the worn sensors."""
    result = {}
    known = set(label_values.dropna().index)
    for task in TASKS:
        worn = [s for s in state['embedding_subjects'].get(('imu', task), []) if s in known]
        camera = set(state['embedding_subjects'].get(('video', task), []))
        result['imu_all', task] = worn
        result['paired', task] = [s for s in worn if s in camera]
    return {key: people for key, people in result.items() if key[0] in (analyses or ANALYSES)}


def run_label(job):
    """Observed analysis (permutation None) or the same procedure on shuffled labels."""
    label, permutation, with_features, strength, dry_run, analyses = job
    state = STATE
    truth = legacy.make_label(state['labels'], label).dropna().astype(int)
    if dry_run is not None:   # mechanical check only: the real labels are replaced before anything is fitted
        truth = pd.Series(np.random.default_rng([dry_run, 99]).permutation(truth.to_numpy()), index=truth.index)
    values = truth
    if permutation is not None:
        rng = np.random.default_rng([permutation, LABELS.index(label)])
        values = pd.Series(rng.permutation(truth.to_numpy()), index=truth.index)
    full = permutation is None and strength == STRENGTH
    arms = ARMS if with_features else ['embedding']
    pairs, persons, skipped, chosen = [], [], [], []
    for (analysis, task), people in cohorts(state, truth, analyses).items():
        y = values.loc[people].to_numpy()
        if truth.loc[people].sum() < MINIMUM_CASES or y.sum() < 2 or len(y) - y.sum() < 2:
            if permutation is None:
                skipped.append(dict(label=label, analysis=analysis, task=task, n=len(people), cases=int(truth.loc[people].sum())))
            continue
        found, single = evaluate_task(label, analysis, task, y, people, arms, strength=strength, people=full, chosen=chosen if full else None)
        pairs.extend(found)
        persons.extend(single)
    if full:
        return pairs, persons, skipped, chosen
    result = pair_auc(pd.DataFrame(pairs)).reset_index()
    result['permutation' if permutation is not None else 'C'] = permutation if permutation is not None else strength
    return result


def start_worker(embeddings, data_root, with_features):
    STATE.clear()
    STATE.update(load_state(embeddings, data_root, with_features))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--embeddings', type=Path, default=LOCAL)
    parser.add_argument('--data-root', type=Path, default=DATA_ROOT)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--permutations', type=int, default=500)
    parser.add_argument('--workers', type=int, default=16)
    parser.add_argument('--no-features', action='store_true')
    parser.add_argument('--analyses', nargs='+', default=ANALYSES, choices=['imu_all', 'paired'])
    parser.add_argument('--dry-run-shuffled', type=int, help='Mechanical check: replace the fall labels by a shuffled copy first.')
    args = parser.parse_args()
    started = time.monotonic()
    with_features, dry = not args.no_features, args.dry_run_shuffled
    args.output.mkdir(parents=True, exist_ok=True)
    package = Path(__file__).parent
    manifest = json.loads((args.embeddings / 'embedding_manifest.json').read_text())
    video = json.loads((args.embeddings / 'embedding_video_manifest.json').read_text()) if 'paired' in args.analyses else None
    for source, name in FILES.items():   # the embeddings on disk must be the ones the manifests describe
        recorded = manifest['files'][name]['sha256'] if source == 'imu' else video and video['sha256']
        if recorded and sha256(args.embeddings / name) != recorded:
            raise SystemExit(f'{name} is not the file its manifest describes. Rebuild the embeddings.')
    protocol = dict(labels=LABELS, primary_label='prior2', tasks=TASKS, arms=ARMS if with_features else ['embedding'], main_arms=MAIN_ARMS, analyses=args.analyses, sensor_sites=SITES, validation='leave-pair-out for AUC; leave-one-out for the flag counts', ridge_C=STRENGTH, sensitivity_C=SENSITIVITY, feature_count=FEATURE_COUNT, minimum_cases=MINIMUM_CASES, permutations=args.permutations, flag_rule='probability at or above the share of cases among the training people', fusion='mean of the finished probabilities of the same person', dry_run_shuffled_labels=dry, embeddings={name: value['sha256'] for name, value in manifest['files'].items()} | ({FILES['video']: video['sha256']} if video else {}), checkpoint_sha256=manifest['checkpoint_sha256'], video_checkpoint_sha256=video and video['checkpoint_sha256'], video_cameras=video and video['cameras'], inputs={name: sha256(args.data_root / name) for name in legacy.INPUT_NAMES}, code={name: sha256(package / name) for name in ['evaluate.py', 'embed.py', 'signals.py', 'encoder.py', 'embed_video.py', 'pose.py']}, protocol_document=sha256(package / 'PROTOCOL.md') if (package / 'PROTOCOL.md').is_file() else None, python=platform.python_version())
    protocol['signature'] = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
    path = args.output / 'protocol.json'
    if path.is_file() and json.loads(path.read_text())['signature'] != protocol['signature']:
        raise SystemExit('This output folder holds a run with other settings. Choose a new folder.')
    path.write_text(json.dumps(protocol | dict(created_utc=datetime.now(timezone.utc).isoformat(), host=platform.node()), indent=2) + '\n')
    pairs, persons, skipped, chosen = [], [], [], []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=start_worker, initargs=(args.embeddings, args.data_root, with_features)) as pool:
        observed = pool.map(run_label, [(label, None, with_features, STRENGTH, dry, args.analyses) for label in LABELS])
        other = pool.map(run_label, [(label, None, with_features, strength, dry, args.analyses) for label in LABELS for strength in SENSITIVITY])
        null = pool.map(run_label, [(label, index, with_features, STRENGTH, dry, args.analyses) for label in LABELS for index in range(args.permutations)], chunksize=2)
        for found, single, missing, picked in observed:
            pairs.extend(found)
            persons.extend(single)
            skipped.extend(missing)
            chosen.extend(picked)
        pairs, persons, summary = summarise(pairs, persons)
        print('observed analysis finished after', round(time.monotonic() - started), 's', flush=True)
        sensitivity = pd.concat(list(other), ignore_index=True)
        null = pd.concat(list(null), ignore_index=True) if args.permutations else pd.DataFrame()
    wide = sensitivity.pivot_table(index=KEYS, columns='C', values='auc')
    wide.columns = [f'auc_C_{value:g}' for value in wide.columns]
    summary = summary.merge(wide.reset_index(), on=KEYS, how='left')
    if len(null):
        null.to_csv(args.output / 'permutation.csv', index=False)
        observed_auc = summary.set_index(KEYS).auc
        grouped = {identity: group.auc.to_numpy() for identity, group in null.groupby(KEYS)}
        identities = [tuple(row) for row in summary[KEYS].itertuples(index=False)]
        summary['shuffled_labels_auc'] = [grouped[identity].mean() if identity in grouped else np.nan for identity in identities]
        summary['permutation_p'] = [(1 + int((grouped[identity] >= observed_auc.loc[identity] - 1e-12).sum())) / (1 + len(grouped[identity])) if identity in grouped else np.nan for identity in identities]
        # chance of the best main result: the largest AUC among all main results of one shuffle
        family = null.loc[null.arm.isin(MAIN_ARMS if with_features else ['embedding']) & null.analysis.eq(args.analyses[0])]   # the main analysis only
        maxima = family.groupby(['label', 'permutation']).auc.max()
        results = int(family.groupby(['label', 'permutation']).size().max())
        summary[f'permutation_p_best_of_{results}'] = [(1 + int((maxima.loc[row.label] >= row.auc - 1e-12).sum())) / (1 + len(maxima.loc[row.label])) if row.arm in MAIN_ARMS and row.analysis == args.analyses[0] else np.nan for row in summary.itertuples()]
    pairs.to_csv(args.output / 'pairs.csv', index=False)
    persons.to_csv(args.output / 'predictions.csv', index=False)
    summary.to_csv(args.output / 'summary.csv', index=False)
    pd.DataFrame(skipped, columns=['label', 'analysis', 'task', 'n', 'cases']).to_csv(args.output / 'not_evaluated.csv', index=False)
    if chosen:   # which features the pipeline picked, and in how many of the training sets
        catalog = pd.read_csv(args.data_root / 'feature_catalog.csv', usecols=['feature_id', 'feature', 'channel', 'side', 'axis', 'unit'])
        picked = pd.DataFrame(chosen).merge(catalog, on='feature_id', how='left')
        picked['share'] = picked.picked / picked.training_sets
        picked.sort_values(['label', 'analysis', 'task', 'modality', 'picked'], ascending=[True, True, True, True, False]).to_csv(args.output / 'selected_features.csv', index=False)
    completion = dict(status='complete', elapsed_s=time.monotonic() - started, rows=len(summary), permutations=args.permutations, signature=protocol['signature'], dry_run_shuffled_labels=dry, reports={name: sha256(args.output / name) for name in ['pairs.csv', 'predictions.csv', 'summary.csv']})
    (args.output / 'completion.json').write_text(json.dumps(completion, indent=2) + '\n')
    show = summary
    pd.set_option('display.width', 250)
    print(show[[column for column in ['label', 'task', 'modality', 'arm', 'n', 'cases', 'auc', 'auc_ci_low', 'auc_ci_high', 'in_sample_auc', 'shuffled_labels_auc', 'permutation_p'] if column in show]].round(3).to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
