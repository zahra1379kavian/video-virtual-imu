"""Export compact, participant-level feasibility scatter plots from the saved study tables."""
import matplotlib
matplotlib.use('Agg')
from matplotlib import font_manager
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from . import step1


LABELS = {'lean_acceleration_rms_m_s2': 'Lean acceleration RMS (m/s²)', 'pelvis_x_rms_mm': 'Pelvis horizontal RMS (mm)', 'pelvis_y_rms_mm': 'Pelvis vertical RMS (mm)', 'pelvis_rms_mm': 'Pelvis vector RMS (mm)'}
TRACKERS = {'lk': 'Lucas–Kanade', 'cotracker': 'CoTracker3', 'phase': 'Phase flow'}


def main():
    font = font_manager.findfont('Times New Roman', fallback_to_default=False)
    plt.rcParams.update({'font.family': 'Times New Roman', 'font.size': 12, 'axes.labelsize': 14, 'axes.titlesize': 14, 'xtick.labelsize': 12, 'ytick.labelsize': 12, 'pdf.fonttype': 42, 'ps.fonttype': 42})
    summaries = pd.read_csv(step1.RESULTS / 'clip_summaries.csv')
    summaries = summaries[summaries.status == 'completed']
    values = pd.read_csv(step1.RESULTS / 'reference_values.csv')
    correlations = pd.read_csv(step1.RESULTS / 'correlations.csv')
    eligible = correlations[(correlations.scope == 'all') & (correlations.n >= 10) & correlations.predictor.isin(step1.GATE_PREDICTORS) & correlations.feature.isin(['sway_acceleration_rms_AP', 'sway_acceleration_rms_horizontal'])]
    trackers = [tracker for tracker in TRACKERS if tracker in summaries.tracker.values]
    figure, axes = plt.subplots(len(trackers), 2, figsize=(9.4, 3.7 * len(trackers)), squeeze=False, layout='constrained')
    rows = []
    for index, tracker in enumerate(trackers):
        for column, condition in enumerate(['eyes_open', 'eyes_closed']):
            axis = axes[index, column]
            selected = eligible[(eligible.tracker == tracker) & (eligible.condition == condition)].dropna(subset=['spearman']).sort_values('spearman', ascending=False)
            if selected.empty:
                axis.text(.5, .5, 'Insufficient paired observations', ha='center', va='center', transform=axis.transAxes)
                axis.set_axis_off()
                continue
            best = selected.iloc[0]
            measured = summaries[(summaries.tracker == tracker) & (summaries.camera == best.camera) & (summaries.condition == condition)]
            real = values[(values.condition == condition) & (values.feature == best.feature)].groupby('subject', as_index=False).real.mean()
            paired = measured[['subject', best.predictor]].merge(real, on='subject').dropna()
            rho = spearmanr(paired[best.predictor], paired.real).statistic
            axis.scatter(paired.real, paired[best.predictor], s=32, color='#315f8b', alpha=.85, linewidths=0)
            baseline = summaries[(summaries.tracker == 'keypoints') & (summaries.camera == best.camera) & (summaries.condition == condition)]
            common = paired.merge(baseline[['subject', best.predictor]], on='subject', suffixes=('', '_keypoints')).dropna()
            baseline_rho = spearmanr(common[best.predictor + '_keypoints'], common.real).statistic if len(common) >= 3 else np.nan
            condition_label = 'Eyes open' if condition == 'eyes_open' else 'Eyes closed'
            axis.set_title(f'{TRACKERS[tracker]} · {condition_label} · Camera {best.camera[-1]}', pad=8)
            axis.set_xlabel('Lumbar AP RMS (m/s²)' if best.feature.endswith('_AP') else 'Lumbar horizontal RMS (m/s²)')
            axis.set_ylabel(LABELS[best.predictor])
            axis.text(.04, .96, f'ρ = {rho:.2f}, n = {len(paired)}', transform=axis.transAxes, ha='left', va='top', fontsize=13)
            axis.spines[['top', 'right']].set_visible(False)
            axis.tick_params(direction='out')
            rows.append(dict(tracker=tracker, condition=condition, camera=best.camera, predictor=best.predictor, feature=best.feature, n=len(paired), spearman=rho, baseline_common_n=len(common), keypoint_spearman_common=baseline_rho))
    output = step1.HERE / 'figures/step1'
    output.mkdir(parents=True, exist_ok=True)
    figure.savefig(output / 'feasibility.png', dpi=200, bbox_inches='tight')
    plt.close(figure)
    pd.DataFrame(rows).to_csv(step1.RESULTS / 'figure_values.csv', index=False)
    step1.write_json(step1.RESULTS / 'figure_metadata.json', dict(font=font, selection='Best predeclared RMS signal per tracker and condition across cameras, AP/horizontal target, combined cohort n >= 10; descriptive selection after all processing', correlations_sha256=step1.digest(step1.RESULTS / 'correlations.csv'), figure_code_sha256=step1.digest(__file__)))


if __name__ == '__main__':
    main()
