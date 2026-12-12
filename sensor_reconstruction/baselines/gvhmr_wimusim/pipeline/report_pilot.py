"""Participant-level agreement and explicit availability for reviewed reconstruction clips."""

import argparse
from collections import defaultdict
from html import escape
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from .common import number, read_csv, sha256, write_csv, write_json
from .pilot import PILOTS


TARGETS = {'gait_speed': 'm/s', 'cadence': 'steps/min', 'stride_time_cv': '%', 'turn_duration': 's', 'turn_peak_angular_speed': 'degree/s'}


def agreement(actual, estimated):
    values = np.column_stack([actual, estimated]).astype(float)
    n = len(values)
    if not n:
        return dict(n=0, bias=None, mae=None, rmse=None, loa_lower=None, loa_upper=None, icc_a1=None, pearson_r=None)
    difference = values[:, 1] - values[:, 0]
    bias = float(difference.mean())
    sd = float(difference.std(ddof=1)) if n > 1 else None
    icc = correlation = None
    if n >= 3:
        mean = values.mean()
        rows, columns = values.mean(1), values.mean(0)
        msr = 2 * np.sum((rows - mean) ** 2) / (n - 1)
        msc = n * np.sum((columns - mean) ** 2)
        mse = np.sum((values - rows[:, None] - columns + mean) ** 2) / (n - 1)
        denominator = msr + mse + 2 * (msc - mse) / n
        icc = float((msr - mse) / denominator) if abs(denominator) > 1e-14 else None
        correlation = float(np.corrcoef(values.T)[0, 1]) if np.min(values.std(0)) > 1e-10 else None
    return dict(n=n, bias=bias, mae=float(np.mean(abs(difference))), rmse=float(np.sqrt(np.mean(difference ** 2))), loa_lower=None if sd is None else bias - 1.96 * sd, loa_upper=None if sd is None else bias + 1.96 * sd, icc_a1=icc, pearson_r=correlation)


def primary_features(folders, minimum_cycles=5):
    groups = defaultdict(list)
    for folder in folders:
        clip = json.loads((folder / 'clip.json').read_text())
        if (folder / 'comparison/report.json').is_file():
            groups[clip['subject']].append((folder, clip))
    rows = []
    for subject, clips in sorted(groups.items()):
        by_source, turn_counts = {}, {}
        for source in ['real', 'simulated']:
            temporal, strides, turns = [], [], []
            for folder, clip in clips:
                comparison = folder / 'comparison'
                if clip['task'] == 'walk':
                    temporal.extend(read_csv(comparison / f'{source}_temporal.csv'))
                    strides.extend(read_csv(comparison / f'{source}_strides.csv'))
                if clip['task'] == 'turn_360':
                    turns.extend(read_csv(comparison / f'{source}_features.csv'))
            values = {}
            step_times = [number(r['value']) for r in temporal if r.get('feature') == 'step_time']
            step_times = [v for v in step_times if v is not None and v > 0]
            values['cadence'] = (float(60 / np.mean(step_times)) if step_times else None, len(step_times))
            speeds, variability, speed_n, cv_n = [], [], 0, 0
            for side in ['left', 'right']:
                speeds_side = [number(r['speed_m_s']) for r in strides if r.get('side') == side and r.get('straight') == 'True']
                speeds_side = [v for v in speeds_side if v is not None]
                if speeds_side:
                    speeds.append(float(np.mean(speeds_side)))
                    speed_n += len(speeds_side)
                durations = [number(r['value']) for r in temporal if r.get('feature') == 'stride_time' and r['side'] == side]
                durations = [v for v in durations if v is not None and v > 0]
                cv_n += len(durations)
                if len(durations) >= minimum_cycles:
                    variability.append(float(100 * np.std(durations, ddof=1) / np.mean(durations)))
            values['gait_speed'] = (float(np.mean(speeds)) if len(speeds) == 2 else None, speed_n)
            values['stride_time_cv'] = (float(np.mean(variability)) if len(variability) == 2 else None, cv_n)
            for feature in ['turn_duration', 'turn_peak_angular_speed']:
                selected_rows = [r for r in turns if r['feature'] == feature and number(r['value']) is not None]
                selected = [number(r['value']) for r in selected_rows]
                turn_counts[source, feature] = {side: sum(r['side'] == side for r in selected_rows) for side in ['left', 'right']}
                values[feature] = (float(np.mean(selected)) if selected else None, len(selected))
            by_source[source] = values
        for feature, unit in TARGETS.items():
            a, na = by_source['real'][feature]
            b, nb = by_source['simulated'][feature]
            equal_turns = not feature.startswith('turn_') or turn_counts['real', feature] == turn_counts['simulated', feature]
            available = a is not None and b is not None and equal_turns
            rows.append(dict(subject=subject, feature=feature, unit=unit, real=a, simulated=b, difference=b - a if available else None, real_n=na, simulated_n=nb, status='paired' if available else 'unequal_turn_counts' if not equal_turns else 'insufficient_events', aggregation='Complete within-clip observations pooled by side; equal side weights; no cross-gap cycles', minimum_cycles_per_side=minimum_cycles if feature == 'stride_time_cv' else ''))
    return rows


def report(folders, output, scope):
    output.mkdir(parents=True, exist_ok=True)
    folders = [folder.resolve() for folder in folders]
    if len(set(folders)) != len(folders):
        raise ValueError('Duplicate clips would count the same interval twice')
    intervals = defaultdict(list)
    inventory, feature_rows, signal_rows = [], [], []
    for folder in folders:
        clip = json.loads((folder / 'clip.json').read_text())
        if (scope == 'pilot') != (clip['subject'] in PILOTS):
            raise ValueError('Pilot and main-evaluation participants must stay separate')
        key = (clip['subject'], clip['task'], clip['condition'])
        start, end = clip['model_interval_s']
        if any(max(start, a) < min(end, b) for a, b in intervals[key]):
            raise ValueError('Overlapping clips cannot contribute duplicate reference samples')
        intervals[key].append((start, end))
        done = folder / 'comparison/report.json'
        inventory.append(dict(subject=clip['subject'], task=clip['task'], condition=clip['condition'], clip=str(folder), start_s=start, end_s=end, comparison_completed=done.is_file(), visibility_limitations='; '.join(clip.get('visibility_limitations', []))))
        if not done.is_file():
            continue
        metadata = json.loads(done.read_text())
        if metadata['simulated_sha256'] != sha256(folder / 'simulation/simulated_imu.h5'):
            raise ValueError('Comparison refers to a different simulation')
        for kind, rows in [('feature', feature_rows), ('signal', signal_rows)]:
            rows.extend(r | dict(subject=clip['subject'], task=clip['task'], condition=clip['condition'], clip=str(folder)) for r in read_csv(folder / f'comparison/{kind}_comparison.csv'))
    primary = primary_features(folders)
    summary = []
    for feature, unit in TARGETS.items():
        selected = [r for r in primary if r['feature'] == feature and r['status'] == 'paired']
        summary.append(dict(feature=feature, unit=unit, **agreement([r['real'] for r in selected], [r['simulated'] for r in selected])))
    write_csv(output / 'clips.csv', inventory)
    write_csv(output / 'features_by_clip.csv', feature_rows)
    write_csv(output / 'signals_by_clip.csv', signal_rows)
    write_csv(output / 'primary_by_participant.csv', primary)
    write_csv(output / 'primary_agreement.csv', summary)
    with plt.rc_context({'font.family': 'Times New Roman', 'font.size': 12, 'axes.labelsize': 14}):
        fig, axes = plt.subplots(2, 3, figsize=(13, 7.5))
        for axis, row in zip(axes.flat, summary):
            selected = [r for r in primary if r['feature'] == row['feature'] and r['status'] == 'paired']
            x = [(r['real'] + r['simulated']) / 2 for r in selected]
            y = [r['difference'] for r in selected]
            axis.scatter(x, y, color='#2866a2', s=32)
            axis.set_title(row['feature'].replace('_', ' ') + f' · n={len(selected)}')
            if selected:
                axis.axhline(row['bias'], color='#222222')
                if row['loa_lower'] is not None:
                    for bound in ['loa_lower', 'loa_upper']:
                        axis.axhline(row[bound], color='#777777', linestyle='--', linewidth=.8)
                for xx, yy, item in zip(x, y, selected if scope == 'pilot' else []):
                    axis.annotate(item['subject'].removeprefix('Sub'), (xx, yy), xytext=(4, 4), textcoords='offset points', fontsize=10)
            else:
                axis.text(.5, .5, 'Insufficient paired observations', ha='center', transform=axis.transAxes)
            axis.set_xlabel('Mean (' + row['unit'] + ')')
            axis.set_ylabel('Simulated − real (' + ('pp' if row['feature'] == 'stride_time_cv' else row['unit']) + ')')
            axis.spines[['top', 'right']].set_visible(False)
        axes.flat[-1].axis('off')
        fig.tight_layout(pad=.6)
        fig.savefig(output / 'primary_agreement.png', dpi=170)
        plt.close(fig)
    status = dict(scope=scope, participants=sorted({r['subject'] for r in inventory}), clips=len(inventory), comparisons_complete=sum(r['comparison_completed'] for r in inventory), primary=summary, minimum_stride_cycles_per_side=5, cycles_cross_gaps=False, scale_calibration_fitted_to_real_imu=False, clinically_acceptable_error_thresholds=None, equivalence_claim=False, interpretation='Development estimates; pilot participants must stay outside main evaluation.' if scope == 'pilot' else 'Descriptive held-out agreement; no clinical equivalence threshold was supplied.')
    write_json(output / 'summary.json', status)
    cells = ''.join('<tr>' + ''.join('<td>' + escape(str(r[k]) if r[k] is not None else 'Unavailable') + '</td>' for k in ['feature', 'unit', 'n', 'bias', 'mae', 'icc_a1']) + '</tr>' for r in summary)
    links = ''.join(f'<li>{escape(r["subject"])} {escape(r["task"])} {escape(r["condition"])}: <a href="{escape(r["clip"])}/overlay_review.png">motion overlay</a>, <a href="{escape(r["clip"])}/comparison/signals.png">signals</a></li>' for r in inventory)
    html = '<!doctype html><meta charset="utf-8"><title>Reconstruction agreement</title><style>body{font-family:Georgia,serif;max-width:1100px;margin:32px auto;padding:0 20px}table{border-collapse:collapse}td,th{padding:7px 12px;border-bottom:1px solid #ddd;text-align:left}img{max-width:100%}</style>'
    html += f'<h1>{escape(scope.capitalize())} reconstruction agreement</h1><p>{len(status["participants"])} participants; {status["comparisons_complete"]}/{status["clips"]} clip comparisons complete. Differences are simulated minus real. {escape(status["interpretation"])}</p>'
    html += '<p>Matched recorded intervals and the existing feature extractor. At least five complete stride cycles per side are required for pooled stride-time CV; no cycles cross clip gaps. Unequal complete-turn counts are excluded from primary turn agreement. Missing measurements stay missing. Monocular metric distance and nominal sensor placements remain unvalidated; partial TUG clips cannot establish full TUG time.</p>'
    html += '<table><tr><th>Feature</th><th>Unit</th><th>Paired n</th><th>Bias</th><th>MAE</th><th>ICC(A,1)</th></tr>' + cells + '</table><img src="primary_agreement.png" alt="Bland–Altman plots"><p><a href="primary_by_participant.csv">Participant values</a> · <a href="features_by_clip.csv">All feature comparisons</a> · <a href="signals_by_clip.csv">All signal comparisons</a></p><ul>' + links + '</ul>'
    (output / 'report.html').write_text(html)
    print(json.dumps(status, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--clips', type=Path, required=True, help='JSON list of reviewed clip directories')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--scope', choices=['pilot', 'main'], default='pilot')
    args = parser.parse_args()
    report([Path(p) for p in json.loads(args.clips.read_text())], args.output, args.scope)


if __name__ == '__main__':
    main()
