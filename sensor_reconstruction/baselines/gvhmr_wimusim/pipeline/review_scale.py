"""Descriptive body-height check; never rescale motion or change study eligibility."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np

from .common import DATA, sha256, write_csv, write_json
from .setup_pilot import STORAGE


def review_scale(output, folders):
    import clinical_features

    model = STORAGE / 'checkpoints/body_models/smplx/SMPLX_NEUTRAL.npz'
    with np.load(model) as data:
        template, shapes = data['v_template'], data['shapedirs'][:, :, :10]
    measurements, sources, rows = {}, {}, []
    for folder in folders:
        clip = json.loads((folder / 'clip.json').read_text())
        subject = clip['subject']
        if subject not in measurements:
            try:
                measurements[subject] = clinical_features.read_anthropometry(subject, DATA / 'preprocessed/Demographic_files')
                sources[subject] = dict(measurements=measurements[subject], status='recorded' if measurements[subject].get('body_height_m') else 'height_unavailable')
            except ValueError as error:
                measurements[subject] = {}
                sources[subject] = dict(status='source_validation_failed', reason=str(error))
        motion = folder / 'simulation/motion.npz'
        with np.load(motion) as data:
            mesh = template + np.einsum('vcd,d->vc', shapes, data['betas'])
        height = float(np.ptp(mesh[:, 1]))
        recorded = measurements[subject].get('body_height_m')
        rows.append(dict(subject=subject, task=clip['task'], condition=clip['condition'], clip=str(folder), canonical_mesh_height_m=height, recorded_height_m=recorded, difference_cm=100 * (height - recorded) if recorded else None, relative_difference_percent=100 * (height / recorded - 1) if recorded else None, scaling_applied=False, motion_sha256=sha256(motion)))
    write_csv(output / 'body_scale_by_clip.csv', rows)
    subjects = []
    for subject in sorted(measurements):
        heights = [r['canonical_mesh_height_m'] for r in rows if r['subject'] == subject]
        median = float(np.median(heights))
        recorded = measurements[subject].get('body_height_m')
        subjects.append(dict(subject=subject, clips=len(heights), canonical_mesh_height_median_m=median, canonical_mesh_height_min_m=min(heights), canonical_mesh_height_max_m=max(heights), recorded_height_m=recorded, median_difference_cm=100 * (median - recorded) if recorded else None, median_relative_difference_percent=100 * (median / recorded - 1) if recorded else None, scaling_applied=False, source_status=sources[subject]['status']))
    write_csv(output / 'body_scale_by_participant.csv', subjects)
    receipt = dict(created_utc=datetime.now(timezone.utc).isoformat(), scope='Completed paired clips only; descriptive diagnostic added after procedure freeze; no selection, scale, features or classification changes', definition='Canonical neutral-pose SMPL-X mesh vertical extent from the same mean shape coefficients used by WIMUSim', model_sha256=sha256(model), code_sha256=sha256(Path(__file__)), measurement_loader_sha256=sha256(Path(clinical_features.__file__)), sources=sources, limitations=['Recorded height transcriptions retain their independent-verification flag and source hashes.', 'Canonical model height is not a validation of walking distance or camera calibration.', 'Between-clip shape variation and posture/anthropometry differences can affect this diagnostic.'])
    write_json(output / 'body_scale_provenance.json', receipt)
    report = output / 'study_report.html'
    if report.exists():
        html = report.read_text()
        if 'id="body-scale-check"' not in html:
            n = sum(r['recorded_height_m'] is not None for r in subjects)
            section = f'<h2 id="body-scale-check">Body-height diagnostic</h2><p>Recorded height was available with consistent source receipts for {n}/{len(subjects)} participants with paired clips. <a href="body_scale_by_participant.csv">Participant height comparison</a> · <a href="body_scale_by_clip.csv">Every paired clip</a> · <a href="body_scale_provenance.json">Measurement provenance</a>. Canonical mesh height uses the same shape coefficients as the simulation. This descriptive check was added after the procedure freeze; it did not change scaling, eligibility, features or classification. It does not independently validate walking distance.</p>'
            report.write_text(html.replace('</html>', section + '</html>'))
    return subjects


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    manifest = output / ('main_clips.json' if (output / 'main_clips.json').exists() else 'pilot_clips.json')
    folders = [Path(name) for name in json.loads(manifest.read_text()) if (Path(name) / 'comparison/report.json').exists()]
    print(json.dumps(review_scale(output, folders), indent=2))


if __name__ == '__main__':
    main()
