"""Run development ablations, lock settings, and score the paired cohort."""

import argparse
from hashlib import sha256
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import shutil
from types import SimpleNamespace
import warnings

import h5py
import numpy as np
import pandas as pd
import impacts
from scipy.optimize import linear_sum_assignment
from scipy.spatial.transform import Rotation

from shared.background import background_scores, view_data
from shared.evaluation import CLIP_KEYS, GRAVITY, agreement, band, extract_features, feature_agreement, feature_rows, load_pair, rms, signal_scores, summarize_signals
from shared.inputs import ARCHIVE, PARTS, RUN, catalog
from motion import FEET, TRUNK, acceleration_variants, interp, kinematics_values, smooth_position, standing_values

METHODS = {'walk': ['control', 'tracks', 'tracks_forward', 'smoother'], 'sit_to_stand': ['control', 'tracks', 'smoother'], 'turn_360': ['control', 'tracks', 'smoother'], 'tug': ['control', 'tracks', 'smoother'], 'sway': ['lumbar', 'patches', 'cotracker', 'alltracker']}
ARCHIVED_SIGNALS = ARCHIVE / 'Evaluation/step/results/standing'



def variant(base, changes):
    sensors = base['sensors'].copy()
    for sid, replacement in changes.items():
        sensor = base['sensors'][sid]
        sensors[sid] = sensor | dict(values=sensor['values'] | replacement)
    return base | dict(sensors=sensors)


def prepare(row, output, views):
    real, base = load_pair(row)
    t = base['video_t']
    views = view_data(row, views, output)
    with np.load(Path(row['clip']) / 'simulation/kinematics.npz') as cache:
        kinematics = {k: cache[k] for k in ['times', 'joints', *[sid + '_position' for sid in PARTS]]}
    models, contacts, rise, projection = acceleration_variants(row, base, kinematics, views, t, base['fs'])
    return real, base, models, contacts, rise, projection, kinematics, views


def gravity(values):
    rot = Rotation.from_quat(values['Orientation'][:, [1, 2, 3, 0]])
    return rot, rot.inv().apply(np.tile(GRAVITY, (len(rot), 1)))


def development_calibration(row, models, real, base):
    fs = base['fs']
    observations = []
    for sid, r in real['sensors'].items():
        if sid not in PARTS:
            continue
        actual = r['values']['Accelerometer']
        if not np.isfinite(actual).all():
            continue
        baseline = base['sensors'][sid]['values']
        rot, g = gravity(baseline)
        if row['task'] == 'sway':
            patch, trackers, levers, controls = models
            g_real = actual.mean(0)
            g_real /= max(np.linalg.norm(g_real), 1e-6)
            actual_h = actual - (actual @ g_real)[:, None] * g_real
            for method, displacement in [('patches', patch[sid]), *[(k, x) for k, x in trackers.items() if sid == '6360']]:
                if displacement is not None:
                    a = band(displacement * 9.80665 / levers[sid], fs, .1, 1.)
                    observations.append((row['subject'], row['task'], sid, method, rms(a), rms(band(actual_h, fs, .1, 1.))))
        else:
            motion = baseline['Accelerometer'] - g
            a = band(g + .65 * motion, fs, .1, 6.)
            b = band(actual, fs, .1, 6.)
            observations.append((row['subject'], row['task'], sid, 'scale', rms(a), rms(b)))
    return observations


def fit_calibration(rows):
    records = pd.DataFrame(rows, columns=['subject', 'task', 'sensor', 'method', 'camera', 'real'])
    settings = {}
    for key, fields in records.groupby(['task', 'sensor', 'method']):
        settings['/'.join(key)] = {}
        for held in ['evaluation', *fields.subject.unique()]:
            q = fields[fields.subject.ne(held) & fields.camera.gt(1e-6)]
            ratios = (q.real / q.camera).groupby(q.subject).median()
            if len(ratios) >= 2:
                low, high = (.12, 2.) if key[-1] != 'scale' else (.4, 1.3)
                settings['/'.join(key)][held] = float(ratios.median().clip(low, high))
    return settings


def coefficient(settings, task, sid, variant, held, default):
    return settings.get('/'.join([task, sid, variant]), {}).get(held, default)


def moving_values(row, base, kinematics, motion, method, settings, held):
    changes = {}
    t = base['video_t']
    dt = np.diff(t)
    fs = base['fs']
    height = row['height_m'] / row['mesh_height_m'] if np.isfinite(row['height_m']) and np.isfinite(row['mesh_height_m']) else 1.
    phase = tug_phase(base) if row['task'] == 'tug' else None
    for sid, (adjustment, observed) in motion.items():
        values = base['sensors'][sid]['values']
        rot, g = gravity(values)
        force = values['Accelerometer'] - g
        dynamic = rot.apply(force)
        gain = coefficient(settings, row['task'], sid, 'scale', held, .8)
        cutoff = 3.4 if row['task'] in ['walk', 'turn_360', 'tug'] else 4.8
        slow = sos_low(dynamic, fs, cutoff)
        if method == 'control':
            revised = (.65 * gain) * slow
        else:
            residual = np.gradient(np.gradient(adjustment, t, axis=0), t, axis=0)
            residual = band(residual, fs, .45 if row['task'] != 'sit_to_stand' else 1., 3.6)
            enhanced = slow + residual
            if row['task'] == 'turn_360' and sid in TRUNK:
                # Turn tracking is restricted to the tangential and vertical directions.
                forward = rot.as_matrix()[:, :, 0]
                enhanced -= np.sum((enhanced - slow) * forward, axis=1)[:, None] * forward
            if method == 'tracks_forward' or phase is not None:
                forward = rot.as_matrix()[:, :, 0]
                drop = .4 if phase is None else .4 * (phase == 'walk') + (phase == 'turn')
                source = enhanced if phase is None else enhanced - slow * (phase != 'walk')[:, None]
                enhanced -= np.broadcast_to(drop, len(t))[:, None] * np.sum(source * forward, axis=1)[:, None] * forward
            if phase is not None:
                transfer = phase == 'transfer'
                if sid not in TRUNK:
                    observed = observed & transfer
                enhanced[transfer] = dynamic[transfer] + band(enhanced - dynamic, fs, 1., 3.)[transfer]
            if method == 'smoother' and observed.any():
                world = interp(t, kinematics['times'], kinematics[sid + '_position']) * height
                smooth_residual = smooth_position(world + adjustment, observed, 1 / fs) - smooth_position(world, observed, 1 / fs)
                enhanced = slow + band(smooth_residual, fs, .45 if row['task'] != 'sit_to_stand' else 1., 3.6)
            revised = (.65 * gain) * slow
            if row['task'] == 'sit_to_stand':
                revised = dynamic.copy()
                update = band(enhanced - dynamic, fs, 1., 3.)
            else:
                update = .65 * gain * enhanced - revised
            # The taper avoids turning camera entry/exit into an acceleration transient.
            mask = sos_low(observed.astype(float), fs, 2.).clip(0., 1.)
            revised += update * mask[:, None]
        changes[sid] = dict(Accelerometer=g + rot.inv().apply(revised))
    if row['task'] == 'sit_to_stand' and method != 'control':
        for sid in FEET.values():
            changes[sid] = standing_values(base['sensors'][sid]['values'], None, 1., dt, 1., foot=True)
    return changes


def sos_low(x, fs, cutoff):
    from scipy.signal import butter, sosfiltfilt

    return sosfiltfilt(butter(2, cutoff, fs=fs, output='sos'), x, axis=0)


def tug_phase(base):
    t = base['video_t']
    pelvis = base['sensors']['6360']['values']['Gyroscope']
    thigh = base['sensors']['6306']['values']['Gyroscope']
    yaw = np.abs(sos_low(pelvis[:, 2], base['fs'], 1.6))
    pitch = np.abs(sos_low(thigh[:, 1], base['fs'], 1.6))
    normalized = (t - t[0]) / (t[-1] - t[0])
    phases = np.full(len(t), 'walk', dtype='<U8')
    transfer = ((normalized < .29) | (normalized > .78)) & (pitch > .44)
    turning = (normalized > .22) & (normalized < .90) & (yaw > .65)
    phases[turning] = 'turn'
    phases[transfer] = 'transfer'
    return phases


def standing_variants(row, base, models, settings, held):
    patch, trackers, levers, controls = models
    t = base['video_t']
    variants = {}
    for tracker, disp in trackers.items():
        if disp is None:
            continue
        gain = coefficient(settings, 'sway', '6360', tracker, held, .45)
        name = 'lumbar' if tracker == 'lk' else tracker
        variants[name] = {'6360': standing_values(base['sensors']['6360']['values'], disp, levers['6360'], np.diff(t), gain)}
    changes = {}
    for sid, d in patch.items():
        foot = sid in FEET.values()
        if d is None and not foot:
            continue
        gain = coefficient(settings, 'sway', sid, 'patches', held, .45)
        changes[sid] = standing_values(base['sensors'][sid]['values'], d, levers[sid], np.diff(t), gain, foot=foot)
    variants['patches'] = changes
    gain = coefficient(settings, 'sway', '6360', 'lk', held, .45)
    for name, disp in controls.items():
        lever = .9 if name == 'nominal_height' else levers['6360']
        variants[name] = {'6360': standing_values(base['sensors']['6360']['values'], disp, lever, np.diff(t), gain)}
    if trackers['lk'] is not None:
        variants['shared_tilt'] = {sid: standing_values(base['sensors'][sid]['values'], trackers['lk'], levers['6360'], np.diff(t), gain) for sid in changes if sid not in FEET.values()}
    return variants


def archived_standing(row, base):
    path = ARCHIVED_SIGNALS / f"{row['subject']}_{row['condition']}.npz"
    if not path.exists():
        return {}
    with np.load(path) as data:
        t, signal, good = [data[k] for k in ['video_t', 'standing', 'valid']]
    t0 = base['video_t']
    valid = (t0 >= t[good][0]) & (t0 <= t[good][-1]) if good.any() else np.zeros(len(t0), bool)
    if valid.mean() < .85:
        return {}
    v = base['sensors']['6360']['values']
    acc, gyro = v['Accelerometer'].copy(), v['Gyroscope'].copy()
    acc[valid] = interp(t0[valid], t[good], signal[good, :3])
    gyro[valid] = interp(t0[valid], t[good], signal[good, 3:6])
    changed = dict(Accelerometer=acc, Gyroscope=gyro)
    if row['condition'] == 'eyes_closed':
        from scipy.integrate import cumulative_trapezoid

        angle = cumulative_trapezoid(gyro, t0, axis=0, initial=0.)
        angle -= np.mean(angle, axis=0)
        mean = Rotation.from_quat(v['Orientation'][:, [1, 2, 3, 0]]).mean()
        rot = mean * Rotation.from_rotvec(angle)
        derived = kinematics_values(rot, acc, np.diff(t0))
        changed.update(Orientation=derived['Orientation'], Angles=derived['Angles'])
    return {'6360': changed}


def events_score(row, contacts):
    out = []
    p = Path(row['clip']) / 'comparison'
    reference = pd.read_csv(p / 'real_events.csv').query("event == 'IC'")
    current = pd.read_csv(p / 'simulated_events.csv').query("event == 'IC'")
    for side, predicted in contacts.items():
        actual = reference.loc[reference.side.eq(side), 'video_time_s'].to_numpy()
        for method, estimate in [('baseline', current.loc[current.side.eq(side), 'video_time_s'].to_numpy()), ('foot_tracks', predicted)]:
            costs = np.abs(actual[:, None] - estimate[None])
            left, right = linear_sum_assignment(np.minimum(costs, .151))
            found = costs[left, right]
            keep = found <= .15
            errors = found[keep]
            out.append(dict(side=side, method=method, real_events=len(actual), estimated_events=len(estimate), matched=len(errors), median_ms=np.median(errors) * 1000 if len(errors) else np.nan, errors_ms=json.dumps((errors * 1000).tolist())))
    return out


def candidate_features(trial, row, method, output):
    meta = {k: row[k] for k in CLIP_KEYS}
    rows, details = extract_features(trial, output / 'details' / row['clip_id'] / method)
    return feature_rows(rows, meta, method), details


def export_file(row, changes, base, output, selection, folder='virtual_imu'):
    dest = output / folder / row['clip_id'] / 'simulation' / 'simulated_imu.h5'
    dest.parent.mkdir(parents=True, exist_ok=True)
    temp = dest.with_suffix('.partial.h5')
    shutil.copyfile(row['simulated_imu'], temp)
    with h5py.File(temp, 'r+') as h:
        native = h['Native']
        idx = np.searchsorted(native['Time'][:], base['time_us'])
        np.testing.assert_array_equal(native['Time'][idx], base['time_us'])
        for sid, v in changes.items():
            for name, values in v.items():
                native[f'Sensors/{sid}/{name}'][idx] = values
        h.attrs['track_anchored_selection'] = json.dumps(selection)
        h.attrs['track_anchored_modified_sensors'] = ','.join(changes)
    os.replace(temp, dest)
    return dest


def calibration_job(job):
    row, views, output = job
    real, base, motion, _, _, _, _, _ = prepare(row, output, views)
    return development_calibration(row, motion, real, base)


def impact_job(job):
    row, views, output, settings, method = job
    real, base, motion, _, _, _, kinematics, _ = prepare(row, output, views)
    changes = moving_values(row, base, kinematics, motion, method, settings, row['subject']) if method != 'baseline' else {}
    return impacts.templates(row, real, variant(base, changes))


def raw_tug_diagnostics(row, real, base, views):
    a = real['sensors']['6360']['values']['Gyroscope']
    b = base['sensors']['6360']['values']['Gyroscope']
    a, b = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
    good = np.isfinite(a) & np.isfinite(b)
    r = np.corrcoef(a[good], b[good])[0, 1] if good.sum() > 20 else np.nan
    baseline_view = next((v for v in views if v['row'].camera == row['camera']), None)
    coverage = np.isfinite(baseline_view['xy'][:, [5, 6, 11, 12]]).all(-1).sum(1) >= 3 if baseline_view else []
    return dict(angular_speed_correlation=r, dataset_camera=row['camera'], selected_camera_torso_fraction=np.mean(coverage) if len(coverage) else 0., camera_views=len(views))


def analyze_clip(job):
    row, views, output, settings, chosen = job
    meta = {k: row[k] for k in CLIP_KEYS}
    real, base, motion, contacts, rise, projection, kinematics, tracked = prepare(row, output, views)
    held = row['subject'] if row['cohort'] == 'development' else 'evaluation'
    task = row['task']
    if task == 'sway':
        variants = standing_variants(row, base, motion, settings, held)
        methods = {k: variant(base, v) for k, v in variants.items()}
        archive = archived_standing(row, base)
        if archive:
            methods['archived_winner'] = variant(base, archive)
    else:
        variants = {label: moving_values(row, base, kinematics, motion, label, settings, held) for label in METHODS[task]}
        methods = {label: variant(base, changes) for label, changes in variants.items()}
    scores = signal_scores(meta, real, {'baseline': base} | methods)
    features = []
    for name, trial in methods.items():
        if name in ['cotracker', 'alltracker', 'one_camera', 'equal_weights', 'nominal_height', 'shared_tilt']:
            continue
        feature, _ = candidate_features(trial, row, name, output)
        features.append(feature)
    events = [meta | x for x in events_score(row, contacts)] if task == 'walk' else []
    camera_rows = [meta | x for x in projection]
    background = background_scores(meta, tracked)
    tug = [meta | raw_tug_diagnostics(row, real, base, tracked)] if task == 'tug' else []
    diag = dict(tracked_views=len(tracked), calibrated_views=len(projection), supported_sensors=json.dumps({k: len(x) for k, x in variants.items()}), chair_track_rise_count=len(rise) if rise is not None else np.nan, chair_track_first_to_last_peak_s=rise[-1] - rise[0] if rise is not None and len(rise) == 5 else np.nan)
    if task == 'sway':
        diag['standing_patch_sensors'] = ','.join(variants['patches'])
    if task == 'walk' and any(len(x) for x in contacts.values()):
        t = base['video_t']
        ordered = sorted(np.concatenate([x for x in contacts.values()]))
        hip = interp(t, kinematics['times'], kinematics['6360_position'])
        if '6360' in motion:
            hip += motion['6360'][0]
        hips, legs = kinematics['6360_position'][:, 2], kinematics['7469_position'][:, 2]
        length = max(.3, np.median(hips - legs))
        steps = [hip[(t >= a) & (t <= b), 2] for a, b in zip(ordered[:-1], ordered[1:]) if .25 <= b - a <= .9]
        excursion = np.array([np.ptp(s) for s in steps if len(s) > 10]).clip(0, length)
        diag.update(pelvis_step_length_m=float(np.median(2 * np.sqrt(2 * length * excursion - excursion ** 2))) if len(excursion) else np.nan)
    if chosen is not None:
        method = chosen.get(task, 'baseline')
        keep = variants.get(method, {}).copy()
        if task == 'sway':
            patch = variants['patches']
            keep = {sid: patch[sid] for sid in chosen.get('standing_sites', []) if sid in patch} | keep
            if method == 'archived_winner':
                keep |= archive
            export_file(row, patch | variants.get('lumbar', {}), base, output, dict(method='standing_all_sites_candidate'), folder='standing_candidate_imu')
        if task == 'walk' and settings.get('impact_templates'):
            keep = impacts.apply(settings['impact_templates'], held, row, base, keep, contacts)
        final = variant(base, keep)
        feature, _ = candidate_features(final, row, 'final', output)
        features.append(feature)
        scores.extend(signal_scores(meta, real, {'final': final}))
        file = export_file(row, keep, base, output, dict(method=method, task=task))
        diag.update(final_method=method, changed_sensors=len(keep), file=str(file))
    return scores, features, events, camera_rows, background, tug, meta | diag


def frame_list(parts):
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def evaluate(jobs, output, workers, split, settings, chosen=None):
    results = [[] for _ in range(7)]
    requests = [(r, v, output, settings, chosen) for r, v, _ in jobs]
    with ProcessPoolExecutor(workers) as pool:
        for i, clip in enumerate(pool.map(analyze_clip, requests), 1):
            for a, b in zip(results, clip[:-1]):
                a.extend(b)
            results[-1].append(clip[-1])
            if i % 20 == 0 or i == len(jobs):
                print(f'{split} {i}/{len(jobs)} paired clips', flush=True)
    sig, feat, events, cameras, background, tug, audit = results
    signal = pd.DataFrame(sig)
    features = frame_list(feat)
    names = ['signal_clips', 'features', 'events', 'camera_fits', 'background', 'tug_diagnostics', 'clip_status']
    for name, frame in zip(names, [signal, features, *map(pd.DataFrame, [events, cameras, background, tug, audit])]):
        frame.to_csv(output / f'{split}_{name}.csv', index=False)
    summary = summarize_signals(signal)
    summary.to_csv(output / f'{split}_signal_summary.csv', index=False)
    return summary, features, pd.DataFrame(events)


def read_baseline(output):
    return pd.read_csv(output / 'baseline_features.csv', keep_default_na=False).assign(value=lambda x: pd.to_numeric(x.value, errors='coerce'))


def contact_gate(events):
    foot = events[events.method.eq('foot_tracks')]
    errors = [x for entry in foot.errors_ms for x in json.loads(entry)]
    median = float(np.median(errors)) if errors else None
    match = float(foot.matched.sum() / foot.real_events.sum()) if foot.real_events.sum() else 0.
    return dict(median_error_ms=median, match_fraction=match, passed=bool(median is not None and median <= 25 and match >= .9))


def select(summary, features, events, baseline):
    selected = {'sway': 'archived_winner', 'walk': 'baseline', 'sit_to_stand': 'baseline', 'turn_360': 'baseline', 'tug': 'baseline'}
    grades = {}
    signal = summary[summary.signal.eq('Accelerometer')]
    table = pd.concat([baseline[baseline.cohort.eq('development')], features], ignore_index=True)
    for task, methods in METHODS.items():
        if task == 'sway':
            continue
        rows = signal[signal.task.eq(task)]
        grades[task] = {}
        original = rows[rows.method.eq('baseline') & rows.band.eq('mid')].set_index('sensor').waveform_share
        for method in methods:
            trial = rows[rows.method.eq(method)]
            lumbar = trial[trial.sensor.eq('6360')].set_index('band').waveform_share
            ratio = trial[trial.sensor.isin(TRUNK) & trial.band.eq('size')].set_index('sensor').size_ratio
            delta = float(lumbar.get('mid', np.nan) - original.get('6360', np.nan))
            gates = dict(lumbar_mid_gain=delta, trunk_size_ratio=ratio.to_dict(), lumbar_slow_share=float(lumbar.get('slow', np.nan)))
            if task == 'walk':
                cadence = table.query("task == 'walk' and feature == 'cadence' and measure == 'value'").groupby('method').value.median()
                if cadence.empty:
                    cadence = table.query("task == 'walk' and feature == 'cadence'").groupby('method').value.median()
                drift = float(cadence.get(method, np.nan) - cadence.get('baseline', np.nan))
                gates.update(cadence_delta=drift)
                passed = bool(len(ratio) == 3 and ratio.between(.8, 1.25).all() and delta >= .10 and abs(drift) <= 1.)
            elif task == 'sit_to_stand':
                chair = table.query("task == 'sit_to_stand' and feature in ['complete_rise_count', 'five_rise_duration']")
                n = chair[chair.feature.eq('complete_rise_count') & chair.method.eq(method)].value.eq(5).sum()
                baseline_n = chair[chair.feature.eq('complete_rise_count') & chair.method.eq('baseline')].value.eq(5).sum()
                duration = chair[chair.feature.eq('five_rise_duration')].pivot_table(index='clip_id', columns='method', values='value')
                paired = duration[['baseline', method]].dropna() if method in duration and 'baseline' in duration else pd.DataFrame()
                drift = float(np.median(np.abs(paired[method] - paired.baseline))) if len(paired) else np.nan
                gates.update(correct_five_rises=int(n), baseline_correct=int(baseline_n), duration_drift_s=drift)
                passed = bool(delta >= .10 and n >= baseline_n and n >= 5 and drift <= .1)
            elif task == 'tug':
                passed = bool(lumbar.get('slow', -np.inf) >= .40)
            else:
                baseline_slow = signal[signal.task.eq(task) & signal.method.eq('baseline') & signal.sensor.eq('6360') & signal.band.eq('slow')].waveform_share
                passed = bool(method != 'control' and delta >= 0 and len(baseline_slow) and lumbar.get('slow', -np.inf) >= baseline_slow.iloc[0])
            grades[task][method] = gates | dict(passed=passed)
        eligible = [m for m in methods if grades[task][m]['passed']]
        simple = [m for m in eligible if m != 'smoother']
        if simple:
            best = max(simple, key=lambda m: grades[task][m]['lumbar_mid_gain'])
            if 'smoother' in eligible and grades[task]['smoother']['lumbar_mid_gain'] > grades[task][best]['lumbar_mid_gain']:
                best = 'smoother'
            selected[task] = best
    grades['walking_contacts'] = contact_gate(events)
    return selected, grades


def standing_gate(summary, features, baseline):
    table = pd.concat([baseline, features], ignore_index=True)
    agreement = feature_agreement(table)
    gates = {}
    for condition, threshold in [('eyes_open', .70), ('eyes_closed', .65)]:
        block = agreement.query("task == 'sway' and method == 'lumbar' and condition == @condition and cohort == 'evaluation'")
        horizontal = block[block.feature.eq('sway_acceleration_rms_horizontal')]
        power = block[block.feature.eq('sway_power_AP')]
        h = float(horizontal.icc.median()) if len(horizontal) else np.nan
        p = float(power.icc.median()) if len(power) else np.nan
        values = summary.query("task == 'sway' and condition == @condition and sensor == '6360' and signal == 'Accelerometer' and band == 'sway_wave' and cohort == 'evaluation'").set_index('method').waveform_share
        candidate, winner = values.get('lumbar', np.nan), values.get('archived_winner', np.nan)
        arch = agreement.query("task == 'sway' and method == 'archived_winner' and condition == @condition and cohort == 'evaluation'")
        arch_rms = float(arch[arch.feature.eq('sway_acceleration_rms_horizontal')].icc.median())
        gates[condition] = dict(horizontal_icc=h, current_winner_icc=arch_rms, target=threshold, ap_power_icc=p, waveform_share=float(candidate), archived_winner_waveform_share=float(winner), passed=bool(h >= threshold and (condition == 'eyes_open' or p >= .40) and candidate > winner))
    return gates


def standing_assessment(jobs, settings, base, out, workers):
    summary, features, _ = evaluate(jobs, out, workers, 'standing_assessment', settings)
    lumbar = standing_gate(summary, features, base)
    data = pd.read_csv(out / 'standing_assessment_signal_clips.csv', dtype={'sensor': str})
    status = pd.read_csv(out / 'standing_assessment_clip_status.csv').set_index('clip_id')
    sites = {}
    for sid in PARTS:
        if sid == '6360':
            continue
        sites[sid] = {}
        for condition in ['eyes_open', 'eyes_closed']:
            sub = data.query("task == 'sway' and condition == @condition and cohort == 'evaluation' and sensor == @sid and signal == 'Accelerometer' and band == 'slow'")
            use = status.standing_patch_sensors.fillna('').str.split(',').map(lambda ids: sid in ids)
            sub = sub[sub.clip_id.isin(use[use].index)]
            pivot = sub.pivot_table(index='subject', columns='method', values='virtual_rms')
            actual = sub.groupby('subject').real_rms.first().reindex(pivot.index)
            if not {'patches', 'baseline'}.issubset(pivot):
                continue
            others = (actual.sum() - actual) / max(len(actual) - 1, 1)
            baseline = agreement(actual, pivot.baseline)
            patch = agreement(actual, pivot.patches)
            other_mae = float(np.mean(np.abs(actual - others)))
            sites[sid][condition] = dict(baseline=baseline, tracks=patch, other_person_mae=other_mae, passed=bool(patch['icc'] > baseline['icc'] and patch['mae'] < other_mae))
    accepted = [sid for sid, conditions in sites.items() if len(conditions) == 2 and all(v['passed'] for v in conditions.values())]
    return lumbar, sites, accepted


def split_jobs(clips, manifest, output):
    views = {key: tuple(SimpleNamespace(**r) for r in group.to_dict('records')) for key, group in manifest[manifest.status.eq('ready')].groupby('clip_id')}
    return [(r, views.get(r['clip_id'], ()), output) for r in clips.to_dict('records')]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=RUN)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--develop-only', action='store_true')
    parser.add_argument('--use-lock', action='store_true')
    args = parser.parse_args()
    out = args.output
    clips = catalog()
    manifest = pd.read_csv(out / 'manifest.csv')
    base = read_baseline(out)
    dev = clips[clips.cohort.eq('development')]
    dev_jobs = split_jobs(dev, manifest, out)
    if args.use_lock:
        lock = json.loads((out / 'settings.json').read_text())
        settings, selected = lock['settings'], lock['selected']
    else:
        with ProcessPoolExecutor(args.workers) as pool:
            calibration = [entry for entries in pool.map(calibration_job, dev_jobs) for entry in entries]
        settings = fit_calibration(calibration)
        ss, ff, ee = evaluate(dev_jobs, out, args.workers, 'development', settings)
        selected, gates = select(ss, ff, ee, base)
        lock = dict(settings=settings, selected=selected, development_gates=gates, development_subjects=sorted(dev.subject.unique()))
        (out / 'settings.json').write_text(json.dumps(lock, indent=2) + '\n')
    print('Locked movement settings', selected, flush=True)
    if args.develop_only:
        return
    sway_jobs = split_jobs(clips[clips.task.eq('sway')], manifest, out)
    lumen, sites, accepted = standing_assessment(sway_jobs, settings, base, out, args.workers)
    lock['standing_gate'] = lumen
    lock['standing_sites'] = sites
    selected['standing_sites'] = accepted
    if all(x['passed'] for x in lumen.values()):
        selected['sway'] = 'lumbar'
    print('Standing decisions', selected['sway'], accepted, flush=True)
    if lock['development_gates']['walking_contacts']['passed']:
        impact_jobs = [(row, views, out, settings, selected['walk']) for row, views, _ in dev_jobs if row['task'] == 'walk']
        with ProcessPoolExecutor(args.workers) as pool:
            templates = [entry for rows in pool.map(impact_job, impact_jobs) for entry in rows]
        settings['impact_templates'] = impacts.fit(templates)
    all_jobs = split_jobs(clips, manifest, out)
    _, features, _ = evaluate(all_jobs, out, args.workers, 'final', settings, selected)
    joined = pd.concat([base, features], ignore_index=True)
    joined.to_csv(out / 'all_features.csv', index=False)
    feature_agreement(joined).to_csv(out / 'feature_agreement.csv', index=False)
    (out / 'gates.json').write_text(json.dumps(lock, indent=2) + '\n')
    source = Path(__file__).parent
    scripts = sorted([*source.glob('*.py'), *source.glob('stage_0/*.py')])
    hashes = {str(p.relative_to(source)): sha256(p.read_bytes()).hexdigest() for p in scripts}
    hashes['manifest.csv'] = sha256((out / 'manifest.csv').read_bytes()).hexdigest()
    (out / 'code_hashes.json').write_text(json.dumps(hashes, indent=2) + '\n')
    print('Finished all paired clips', flush=True)


if __name__ == '__main__':
    warnings.filterwarnings('ignore', category=RuntimeWarning, module='numpy')
    main()
