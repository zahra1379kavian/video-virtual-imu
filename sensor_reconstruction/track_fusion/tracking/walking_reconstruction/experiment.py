"""Fit on development subjects, lock the walking choices, and score native-clock exports."""

from study_paths import TRACKING_CACHE

import argparse
from concurrent.futures import ProcessPoolExecutor
from fcntl import LOCK_EX, LOCK_NB, flock
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

import impacts
from motion import FEET, INDEX, TRUNK, interp
from simulate_track_imu import export_file, variant
from shared.background import view_data
from shared.evaluation import CLIP_KEYS, FEATURE_KEYS, GRAVITY, agreement, band, extract_features, feature_agreement, feature_rows, load_pair, load_paired_clip, longest, rms, signal_scores, summarize_signals
from shared.inputs import RUN, catalog
from shared.scoreboard import shared_validity
from walking_reconstruction.walking import TRACKERS, accelerations, foot_landings, match, observations, sensor_parts, view_geometry, walking_basis

OUT = TRACKING_CACHE / 'stage_3/results'
LEVELS = (.2, .5, .8)
METHODS = ['prior_smoother', 'leg_scaled_smoother', 'control', *[f'{tracker}_{swap}' for tracker in TRACKERS for swap in ['tracks', 'forward']]]


def prepare(job):
    row, cameras = job
    base = load_paired_clip(row, row['simulated_imu'])
    axes = walking_basis(base)
    views = view_data(row, [SimpleNamespace(**c) for c in cameras], RUN)
    if len(views) != len(cameras):
        raise ValueError(f"Missing Stage 0 tracks for {row['clip_id']}")
    with np.load(Path(row['clip']) / 'simulation/kinematics.npz') as kin:
        data = {key: kin[key] for key in ['times', 'joints', *[s + '_position' for s in [*TRUNK, *FEET.values()]]]}
    output = {}
    audit = []
    for v in views:
        v['geometry'] = view_geometry(row, v, data)
        v['lk'] = v['shifts']
        with np.load(OUT / 'neural_tracks' / (v['row'].view_id + '.npz')) as f:
            np.testing.assert_array_equal(v['t'], f['times'])
            for tracker in TRACKERS[1:]:
                v[tracker] = f[tracker] - np.nan_to_num(v['background'])[:, None]
        for tracker in TRACKERS:
            for s in [*TRUNK, *FEET.values()]:
                covered = np.isfinite(v[tracker][:, INDEX[s]]).all(1)
                audit.append(dict(view_id=v['row'].view_id, camera=v['row'].camera, clock_uncertainty_s=v['row'].clock_uncertainty_s, tracker=tracker, sensor=s, pixel_coverage=covered.mean(), projection_pass=v['geometry'] is not None))
    for tracker in TRACKERS:
        corrections, signals = observations(views, data, base, axes, tracker)
        primary = [v for v in views if v['row'].camera == 'ch5']
        equal = [v | dict(geometry=v['geometry'] | dict(weight=1.) if v['geometry'] else None) for v in views]
        alternatives = {'': corrections, '_ch5': observations(primary, data, base, axes, tracker)[0], '_equal': observations(equal, data, base, axes, tracker)[0]}
        for suffix, estimates in alternatives.items():
            for s, (world, acceleration, observed) in estimates.items():
                for name, value in [('world', world), ('acceleration', acceleration), ('observed', observed)]:
                    output[f'{tracker}{suffix}_{s}_{name}'] = value
        for level in LEVELS:
            for side, times in foot_landings(base['video_t'], signals, base['fs'], level).items():
                output[f'{tracker}_{level}_{side}'] = times
    output['hip'] = interp(base['video_t'], data['times'], data['6360_position'])[:, 2]
    output['leg_length'] = np.median(data['6360_position'][:, 2] - .5 * (data['7469_position'][:, 2] + data['7452_position'][:, 2]))
    scale = row['height_m'] / row['mesh_height_m'] if np.isfinite(row['height_m'] * row['mesh_height_m']) else 1.
    output['hip'] *= scale
    output['leg_length'] *= scale
    path = OUT / 'prepared' / (row['clip_id'] + '.npz')
    tmp = path.with_suffix('.partial.npz')
    np.savez_compressed(tmp, **output)
    tmp.replace(path)
    return pd.DataFrame(audit).assign(**{k: row[k] for k in CLIP_KEYS})


def inputs(row, ablation_tracker=None):
    with np.load(OUT / 'prepared' / (row['clip_id'] + '.npz')) as f:
        data = dict(f)
    real, base = load_pair(row)
    paired = shared_validity(dict(real=real, baseline=base))
    real, base = paired['real'], paired['baseline']
    axes = walking_basis(base)
    parts = {}
    sources = list(TRACKERS)
    if ablation_tracker:
        sources.extend([ablation_tracker + '_ch5', ablation_tracker + '_equal'])
    for tracker in sources:
        corrections = {sid: [data[f'{tracker}_{sid}_{x}'] for x in ['world', 'acceleration', 'observed']] for sid in TRUNK}
        parts[tracker] = sensor_parts(base, axes, corrections)
    prior = RUN / 'virtual_imu' / row['clip_id'] / 'simulation/simulated_imu.h5'
    original = load_paired_clip(row, prior)
    np.testing.assert_array_equal(original['time_us'], base['time_us'])
    parts['prior'] = {sid: original['sensors'][sid]['values']['Accelerometer'] for sid in TRUNK}
    fs = base['fs']
    rates = [rms(band(base['sensors'][sid]['values']['Gyroscope'], fs, .5, 4.)) for sid in ['7450', '7464']]
    intervals = np.concatenate([np.diff(times) for times in event_file(row, 'simulated').values()])
    strides = intervals[(intervals >= .6) & (intervals <= 2.5)]
    height = row['height_m'] if np.isfinite(row['height_m']) else 1.6
    parts['leg_intensity'] = float(np.mean(rates) * height / (np.median(strides) if len(strides) else 1.))
    parts['fs'] = fs
    return real, base, parts, data


def event_file(row, name):
    tab = pd.read_csv(Path(row['clip']) / 'comparison' / (name + '_events.csv')).query("event == 'IC'")
    return {side: tab.loc[tab.side.eq(side), 'video_time_s'].to_numpy() for side in FEET}


def fit_sample(row):
    real, base, parts, data = inputs(row)
    rows = []
    for sid in TRUNK:
        known = real['sensors'][sid]
        pivot = real['sensors']['6360']
        valid = real['valid'] & known['valid'] & pivot['valid']
        for sensor in [known, pivot]:
            q = sensor['values']['Orientation']
            valid &= np.isfinite(q).all(1) & (np.linalg.norm(q, axis=1) > .1)
        valid &= np.isfinite(known['values']['Accelerometer']).all(1)
        sl = longest(valid)
        if sl.stop - sl.start < 2.5 * real['fs']:
            continue
        rot = Rotation.from_quat(known['values']['Orientation'][sl][:, [1, 2, 3, 0]])
        pelvis = Rotation.from_quat(pivot['values']['Orientation'][sl][:, [1, 2, 3, 0]])
        forward = pelvis.as_matrix()[:, :, 0].copy()
        forward[:, 2] = 0
        forward /= np.linalg.norm(forward, axis=1)[:, None].clip(.01)
        up = np.broadcast_to([0., 0., 1.], forward.shape)
        directions = np.stack([forward, np.cross(up, forward), up], axis=1)
        actual = np.einsum('nij,nj->ni', directions, rot.apply(known['values']['Accelerometer'][sl]) - GRAVITY)
        target = np.sqrt(np.mean(band(actual, real['fs'], .1, 6.) ** 2, axis=0))
        actual_size = rms(band(known['values']['Accelerometer'][sl], base['fs'], .1, 6.))
        scale_ratio = actual_size / max(.01, parts['leg_intensity'])
        rows.append(dict(subject=row['subject'], sensor=sid, method='leg_scale', AP=scale_ratio, ML=scale_ratio, vertical=scale_ratio))
        for method in ['control', *TRACKERS]:
            p = parts['lk' if method == 'control' else method][sid]
            predicted = p['control' if method == 'control' else 'tracks'][sl]
            amplitude = np.sqrt(np.mean(band(predicted, base['fs'], .1, 6.) ** 2, axis=0))
            rows.append(dict(subject=row['subject'], sensor=sid, method=method, **dict(zip(['AP', 'ML', 'vertical'], target / amplitude.clip(.01)))))
    contacts = event_file(row, 'real')
    offsets = []
    for tracker in TRACKERS:
        for level in LEVELS:
            for side, ref in contacts.items():
                est = data[f'{tracker}_{level}_{side}']
                i, j = match(ref, est, .24)
                offsets.extend(dict(subject=row['subject'], tracker=tracker, level=level, error=ref[a] - est[b]) for a, b in zip(i, j))
    return rows, offsets


def calibrate(rows, offsets, exclude):
    train = rows[rows.subject.ne(exclude)]
    leg_coeff = train[train.method.eq('leg_scale')].groupby(['sensor','subject']).AP.median().groupby('sensor').median()
    ratios = train[train.method.ne('leg_scale')].groupby(['method', 'sensor', 'subject'])[['AP', 'ML', 'vertical']].median().groupby(['method', 'sensor']).median().clip(.25, 1.25)
    gains = {}
    for (method, sid), values in ratios.iterrows():
        weights = values.to_numpy().copy()
        weights[0] = np.clip(ratios.loc[('control', sid), 'AP'], .25, 1.)
        gains.setdefault(method, {})[sid] = weights.tolist()
    shifts = offsets[offsets.subject.ne(exclude)].groupby(['tracker', 'level', 'subject']).error.median().groupby(['tracker','level']).median().clip(-.12, .12)
    return dict(training_subjects=sorted(train.subject.unique()), leg_scale=leg_coeff.to_dict(), gains=gains, shifts={f'{t}_{v}': x for (t, v), x in shifts.items()})


def changes_for(parts, method, fold):
    if method == 'baseline':
        return {}
    if method in ['prior_smoother', 'leg_scaled_smoother']:
        out = {}
        for sid, prior in parts['prior'].items():
            force = prior
            if method == 'leg_scaled_smoother':
                g = parts['lk'][sid]['gravity']
                motion = prior - g
                fs = parts['fs']
                target = parts['leg_intensity'] * fold['leg_scale'][sid]
                x, y = band(motion, fs, .1, 6.), band(g, fs, .1, 6.)
                aa = max(np.mean(np.sum(x * x, axis=1)), 1e-10)
                cross = np.mean(np.sum(x * y, axis=1))
                cc = np.mean(np.sum(y * y, axis=1)) - target ** 2
                gain = (-cross + np.sqrt(max(0., cross ** 2 - aa * cc))) / aa
                force = g + np.clip(gain, .4, 2.5) * motion
            out[sid] = dict(Accelerometer=force)
        return out
    tracker, kind = ('lk', 'control') if method == 'control' else method.split('_')
    key = 'control' if kind == 'control' else tracker
    return accelerations(parts[tracker], kind, fold['gains'][key])


def events_for(data, method, fold):
    offset = fold['shifts'].get(method, 0.)
    return {side: data[f'{method}_{side}'] + offset for side in FEET}


def assess_events(meta, ref, candidates):
    rows = []
    pairs = []
    for method, events in candidates.items():
        for side, target in ref.items():
            pred = events[side]
            i, j = match(target, pred)
            err = 1000 * (pred[j] - target[i])
            opposite = 'left' if side == 'right' else 'right'
            cross, _ = match(ref[opposite], pred)
            rows.append(meta | dict(method=method, side=side, real=len(target), predicted=len(pred), matched=len(i), opposite_side_matches=len(cross)))
            for a, b, error in zip(i, j, err):
                pairs.append(meta | dict(method=method, side=side, recorded_s=target[a], estimated_s=pred[b], signed_ms=error))
    return rows, pairs


def step_features(row, data, tracker, base, contacts):
    steps = sorted((t, side) for side, events in contacts.items() for t in events)
    t = base['video_t']
    leg = float(data['leg_length'])
    heights = data['hip'] + data[f'{tracker}_6360_world'][:, 2]
    lengths, speeds = [], []
    for (a, left), (b, right) in zip(steps, steps[1:]):
        interval = (t >= a) & (t <= b)
        if left == right or not .24 <= b - a <= 1.25 or interval.sum() < 10:
            continue
        rise = np.ptp(heights[interval])
        if 0 < rise < leg:
            length = 2 * np.sqrt(2 * leg * rise - rise ** 2)
            lengths.append(length)
            speeds.append(length / (b - a))
    def target(key, feature):
        measured = pd.read_csv(row[key])
        return measured.query("feature == @feature and measure == 'mean'").value.median()
    return dict(steps=len(lengths), estimated_step_m=np.median(lengths) if lengths else np.nan, real_half_stride_m=.5 * target('real_features', 'stride_length'), estimated_speed_m_s=np.median(speeds) if speeds else np.nan, real_speed_m_s=target('real_features', 'gait_speed'), baseline_half_stride_m=.5 * target('simulated_features', 'stride_length'), baseline_speed_m_s=target('simulated_features', 'gait_speed'))


def score(job):
    row, fold, decision = job
    meta = {k: row[k] for k in CLIP_KEYS}
    tracker = decision['best_tracked'].split('_')[0] if decision else None
    real, base, parts, data = inputs(row, tracker)
    estimates = {'baseline': base} | {m: variant(base, changes_for(parts, m, fold)) for m in METHODS}
    ref = event_file(row, 'real')
    events = {'baseline': event_file(row, 'simulated')}
    for tracker in TRACKERS:
        for level in LEVELS:
            name = f'{tracker}_{level}'
            events[name] = events_for(data, name, fold)
    counts, pairs = assess_events(meta, ref, events)
    step = {}
    if decision:
        method, contact = decision['trunk'], decision['contacts']
        best_tracker, kind = decision['best_tracked'].split('_')
        for subset in ['ch5','equal']:
            source = parts[best_tracker + '_' + subset]
            estimates['view_' + subset] = variant(base, accelerations(source, kind, fold['gains'][best_tracker]))
        selected = changes_for(parts, method, fold)
        impact_input = {sid: channels.copy() for sid, channels in selected.items()}
        held = row['subject'] if row['cohort'] == 'development' else 'evaluation'
        impacted = impacts.apply(decision['templates'], held, row, base, impact_input, events[contact])
        estimates['impact_ablation'] = variant(base, impacted)
        final_changes = impacted if decision['use_impacts'] else selected
        estimates['candidate'] = variant(base, final_changes)
        export_file(row, final_changes, base, OUT, dict(trunk=method, contacts=contact, impacts=decision['use_impacts']), folder='candidate_imu')
        tracker = method.split('_')[0] if method.split('_')[0] in TRACKERS else 'lk'
        step = meta | step_features(row, data, tracker, base, events[contact])
    scores = signal_scores(meta, real, estimates)
    features = []
    with TemporaryDirectory() as scratch:
        for name, trial in {'real': real, **estimates}.items():
            rows, _ = extract_features(trial, Path(scratch) / name)
            features.append(feature_rows(rows, meta, name))
    return scores, pd.concat(features), counts, pairs, step


def collect(pool, jobs, prefix):
    results = list(pool.map(score, jobs))
    signals = pd.DataFrame([r for item in results for r in item[0]])
    summary = summarize_signals(signals)
    features = pd.concat([item[1] for item in results], ignore_index=True)
    counts = pd.DataFrame([r for item in results for r in item[2]])
    pairs = pd.DataFrame([r for item in results for r in item[3]])
    events = counts.groupby(['cohort','method'])[['real','predicted','matched','opposite_side_matches']].sum()
    events['recall'] = events.matched / events.real
    events['precision'] = events.matched / events.predicted
    events['median_ms'] = pairs.assign(absolute=pairs.signed_ms.abs()).groupby(['cohort','method']).absolute.median()
    steps = pd.DataFrame([item[4] for item in results if item[4]])
    tables = dict(signal_clips=signals, signal_summary=summary, features=features, feature_agreement=feature_agreement(features), event_counts=counts, event_pairs=pairs, event_summary=events.reset_index(), step_length=steps)
    for name, tab in tables.items():
        if len(tab):
            tab.to_csv(OUT / f'{prefix}_{name}.csv', index=False)
    return summary, features, events.reset_index()


def gate_table(summary, features, cohort):
    x = summary.query("cohort == @cohort and signal == 'Accelerometer'")
    ratios = x.query("band == 'size' and sensor in @TRUNK").pivot(index='method', columns='sensor', values='size_ratio')
    mid = x.query("band == 'mid' and sensor == '6360'").set_index('method').waveform_share
    cadence = features.query("cohort == @cohort and feature == 'cadence'").pivot_table(index=['subject','clip_id'],columns='method',values='value')
    ratios['mid_share'] = mid
    ratios['mid_gain'] = mid - mid['baseline']
    ratios['cadence_delta'] = cadence.sub(cadence.baseline, axis=0).abs().groupby(level='subject').median().median()
    ratios['size_pass'] = ratios[TRUNK].ge(.8).all(axis=1) & ratios[TRUNK].le(1.25).all(axis=1)
    ratios['trunk_pass'] = ratios.size_pass & ratios.mid_gain.ge(.10) & ratios.cadence_delta.le(1.)
    return ratios.reset_index()


def choose(summary, features, events):
    gates = gate_table(summary, features, 'development').set_index('method')
    # Rank the trial candidate even when every improvement misses the development gate.
    # A failed stage keeps the original waveform as the accepted walking route.
    candidates = gates.loc[METHODS].copy()
    candidates['ratio_error'] = np.abs(np.log(candidates[TRUNK])).mean(axis=1)
    candidates['rank_score'] = candidates.mid_gain - .25 * candidates.ratio_error
    ranked = candidates.sort_values(['trunk_pass','rank_score'], ascending=False).index
    winner = ranked[0]
    best_tracked = next(name for name in ranked if name.split('_')[0] in TRACKERS)
    contacts = events[events.method.ne('baseline')].copy()
    contacts['passed'] = contacts.recall.ge(.90) & contacts.median_ms.le(25)
    contacts['f1'] = 2 * contacts.matched / (contacts.real + contacts.predicted)
    best = contacts.sort_values(['passed','f1','median_ms'], ascending=[False,False,True]).iloc[0]
    return dict(trunk=winner, best_tracked=best_tracked, contacts=best.method, use_impacts=bool(best.passed), development_trunk_pass=bool(candidates.loc[winner,'trunk_pass']))


def template_job(job):
    held, row, fold, method = job
    real, base, parts, _ = inputs(row)
    return held, impacts.templates(row, real, variant(base, changes_for(parts, method, fold)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=['prepare', 'lock', 'evaluate'])
    parser.add_argument('--cohort', choices=['development', 'evaluation'])
    parser.add_argument('--workers', type=int, default=5)
    args = parser.parse_args()
    clips = catalog().query("task == 'walk'")
    records = clips.to_dict('records')
    dev = [r for r in records if r['cohort'] == 'development']
    lockfile = OUT / 'settings.json'
    with (OUT / (args.phase + (args.cohort or '') + '.lock')).open('a') as lock, ProcessPoolExecutor(args.workers) as pool:
        flock(lock, LOCK_EX | LOCK_NB)
        if args.phase == 'prepare':
            ready = pd.read_csv(RUN / 'manifest.csv').query("task == 'walk' and status == 'ready'")
            (OUT / 'prepared').mkdir(exist_ok=True)
            rows = [r for r in records if r['cohort'] == args.cohort]
            audits = list(pool.map(prepare, [(r, ready[ready.clip_id.eq(r['clip_id'])].to_dict('records')) for r in rows]))
            pd.concat(audits).to_csv(OUT / (args.cohort + '_views.csv'), index=False)
        elif args.phase == 'lock':
            calibration = list(pool.map(fit_sample, dev))
            ratios, offsets = [pd.DataFrame([v for item in calibration for v in item[i]]) for i in [0, 1]]
            folds = {held: calibrate(ratios, offsets, held) for held in ['evaluation', *sorted({r['subject'] for r in dev})]}
            summary, features, events = collect(pool, [(r, folds[r['subject']], None) for r in dev], 'development')
            decision = choose(summary, features, events)
            gate_table(summary, features, 'development').to_csv(OUT / 'development_gates.csv', index=False)
            # Nest residual-template fitting inside the same subject exclusion as the gains.
            jobs = [(held, r, fold, decision['trunk']) for held, fold in folds.items() for r in dev if r['subject'] != held]
            training = list(pool.map(template_job, jobs))
            templates = {}
            for held in folds:
                fitted = impacts.fit([trace for key, entries in training if key == held for trace in entries])
                for site, estimates in fitted.items():
                    if 'evaluation' in estimates:
                        templates.setdefault(site, {})[held] = estimates['evaluation']
            inputs_hash = sha256((RUN / 'manifest.csv').read_bytes()).hexdigest()
            code_hash = {p.name:sha256(p.read_bytes()).hexdigest() for p in sorted(OUT.parent.glob('*.py'))}
            settings = dict(decision=decision, folds=folds, manifest_sha256=inputs_hash, code_sha256=code_hash, training_clips=[r['clip_id'] for r in dev])
            (OUT / 'impacts.json').write_text(json.dumps(templates) + '\n')
            lockfile.write_text(json.dumps(settings,indent=2) + '\n')
            print(decision, flush=True)
        else:
            settings = json.loads(lockfile.read_text())
            decision = settings['decision'] | dict(templates=json.loads((OUT / 'impacts.json').read_text()))
            jobs = [(r, settings['folds'][r['subject'] if r['cohort']=='development' else 'evaluation'], decision) for r in records]
            summary, features, events = collect(pool, jobs, 'walking')
            gates = gate_table(summary, features, 'evaluation')
            gates.to_csv(OUT / 'evaluation_gates.csv', index=False)
            row = gates.set_index('method').loc['candidate']
            event = events[events.cohort.eq('evaluation') & events.method.eq(decision['contacts'])].iloc[0]
            passed = bool(row.trunk_pass and event.recall >= .9 and event.median_ms <= 25)
            passed_dev = decision['development_trunk_pass'] and decision['use_impacts']
            verdict = dict(passed=bool(passed and passed_dev), evaluation_pass=passed, accepted='candidate' if passed and passed_dev else 'baseline', clips=len(records), evaluation_participants=clips.query("cohort=='evaluation'").subject.nunique())
            (OUT / 'decision.json').write_text(json.dumps(verdict,indent=2) + '\n')
            print(verdict, flush=True)


if __name__ == '__main__':
    main()
