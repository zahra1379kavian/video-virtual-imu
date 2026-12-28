"""Checks a reviewer asks for, drawn from results that already exist as aggregate CSVs.

Sources: 12_followup/retest.py (retest ceiling, clinic gait speed) and the numbered test folders of the first
run (clip length, cameras, Timed Up and Go phases, availability, trackers, track quality). The first-run tables
describe GVHMR, or GVHMR with weighted Lucas–Kanade, as named in each panel.

From the repository root:
    python Claude_try/new_pipline/12_followup/paper_figures/make.py --section checks
The example signals need participant-level files: see example_signals.py.
"""
import numpy as np

from labels import CONDITION, FEATURE, METHOD, MODEL, TASK
from layout import OUT, Scale, fmt, interval, read, shade, table

CHECKS = OUT / "reviewer_checks"
EXTRA = {"step_regularity": "Step regularity", "stride_regularity": "Stride regularity",
         "tug_total_duration": "Total time", "tug_chair_turn_and_sit_duration": "Turn-and-sit time",
         "sit_to_stand_mean_concentric_power": "Mean concentric power",
         "relative_sit_to_stand_mean_concentric_power": "Relative mean concentric power"}
NAME = FEATURE | EXTRA
MOVING = ["walking", "tug", "turn_360", "sit_to_stand"]
TRACKER = {"lk": "Lucas–Kanade", "cow": "CoWTracker2", "cow_lk": "CoWTracker2 + Lucas–Kanade",
           "co": "CoTracker3", "all": "AllTracker"}


def people(row):
    return str(int(row.n)) if row.n == row.n_max else f"{int(row.n)}–{int(row.n_max)}"


def retest():
    data = read("all_retest").set_index(["feature", "source"], verify_integrity=True)
    features = [f for f in FEATURE if (f, "worn") in data.index]
    rows = []
    for f in [*features, "mean"]:
        worn, base, model = [data.loc[f, s] for s in ("worn", "gv", MODEL)]
        d = (model.delta, model.delta_lo, model.delta_hi)
        np.testing.assert_allclose(d[0], model.rho - worn.rho)
        rows.append([f"Mean of {len(features)} features" if f == "mean" else FEATURE[f],
                     "" if f == "mean" else people(worn), *[shade(x.rho) for x in (worn, base, model)],
                     d, interval(d, signed=True)])
    table(CHECKS / "02_worn_retest_ceiling",
          ["Walking feature", "n", "Worn IMU", "GVHMR", "HTD-Refine +\nsway correction", "", ""], rows,
          spans=[(2, 5, "Spearman ρ with the worn IMU on the other half of the clips"),
                 (5, 7, "HTD-Refine + sway correction − worn IMU [95% CI]")],
          breaks=[len(features)], plots={5: Scale((-.8, -.6, -.4, -.2, 0, .2), 215)}, equal=[range(2, 5)])


def clinic_speed():
    data = read("all_clinic_speed").set_index(["target", "source"], verify_integrity=True)
    rows = []
    for source in ("worn", "gv", MODEL):
        a, b = data.loc["clinic_gait_speed", source], data.loc["cfs", source]
        x, y = [(r.rho, r.rho_lo, r.rho_hi) for r in (a, b)]
        rows.append([METHOD[source], people(a), x, interval(x), y, interval(y)])
    table(CHECKS / "03_clinic_gait_speed", ["Gait speed from", "n", "", "", "", ""], rows,
          spans=[(2, 4, "Spearman ρ with stopwatch gait speed [95% CI]"),
                 (4, 6, "Spearman ρ with Clinical Frailty Scale [95% CI]")],
          plots={2: Scale((0, .25, .5, .75, 1), 165), 4: Scale((-1, -.75, -.5, -.25, 0), 165)}, row=27)


def clip_length():
    keys = ["group", "feature", "method"]
    same = read("../11_evaluation/t4/same").set_index(keys, verify_integrity=True)
    whole = read("../11_evaluation/t4/whole").set_index(keys, verify_integrity=True)
    rows, breaks = [], []
    for group in MOVING:
        breaks.append(len(rows))
        for f in FEATURE:
            if (group, f, "body") not in same.index or same.loc[(group, f, "body")].n == 0:
                continue
            a, b = same.loc[(group, f, "body")], whole.loc[(group, f, "body")]
            if b.n == 0:
                continue
            rows.append([CONDITION[group] if len(rows) == breaks[-1] else "", FEATURE[f], people(b),
                         shade(a.rho), shade(b.rho), shade(a.worn_cfs), shade(b.worn_cfs)])
    table(CHECKS / "04_clips_against_full_recording",
          ["Task", "Feature", "n", "Same clips", "Full recording", "Clips", "Full recording"], rows,
          spans=[(3, 5, "GVHMR against worn IMU (ρ)"), (5, 7, "Worn IMU against CFS (ρ)")],
          left=(0, 1), group_col=0, breaks=breaks[1:], equal=[range(3, 7)], row=22)


def cameras():
    data = read("../07_multiview/results").query("screen == 'loose'").set_index(
        ["endpoint", "band", "method"], verify_integrity=True)
    names = [("Walking direction", "mid", "Trunk acceleration along the walkway, 1–3 Hz (r)"),
             ("Walking direction", "high", "Trunk acceleration along the walkway, 3–6 Hz (r)"),
             ("AP sway RMS", "feature", "Anterior–posterior sway RMS, standing (ρ)")]
    rows = []
    for endpoint, band, name in names:
        one, more = data.loc[endpoint, band, "single"], data.loc[endpoint, band, "multi"]
        d = (more.gain, more.lo, more.hi)
        np.testing.assert_allclose(d[0], more.agreement - one.agreement)
        rows.append([name, int(more.n), int(more.clips), fmt(one.agreement), fmt(more.agreement), d,
                     interval(d, signed=True)])
    table(CHECKS / "05_extra_cameras", ["Measure", "n", "Clips", "One\ncamera", "All\ncameras", "", ""], rows,
          spans=[(3, 5, "Agreement with worn IMU"), (5, 7, "Change with all cameras [95% CI]")],
          plots={5: Scale((-.05, 0, .05, .1, .15), 190)}, row=27)

    pairs = read("../06_clocks/pairs")
    table(CHECKS / "06_between_camera_position", ["Task", "Cameras", "Room frame", "Hip-centred"],
          [[TASK[r.task], f"{r.main[2:]} and {r.other[2:]}", fmt(r.room_m, 2), fmt(r.centred_m, 2)]
           for r in pairs.itertuples()],
          spans=[(2, 4, "Median joint distance between\nthe two reconstructed bodies (m)")], equal=[(2, 3)])

    cover = read("../01_coverage/coverage").set_index("camera", verify_integrity=True)
    rows = []
    for key in ("ch1", "ch2", "ch3", "ch4", "ch5", "union"):
        r = cover.loc[key]
        rows.append(["All cameras" if key == "union" else f"Camera {key[2:]}", int(r.n), fmt(r.visible_s, 0),
                     fmt(r.straight_s, 0), fmt(r.longest_s, 1), f"{fmt(r.left, 0)} / {fmt(r.right, 0)}", int(r.five)])
    table(CHECKS / "07_walking_coverage_by_camera",
          ["Camera", "n", "Visible (s)", "Straight\nwalking (s)", "Longest straight\nstretch (s)",
           "Complete strides,\nleft / right", "Participants with 5 strides\nper side in one stretch"],
          rows, spans=[(2, 6, "Median per participant, six-minute walk")], breaks=[5])


def phases():
    data = read("../10_extractor/phases").set_index(["phase", "method"], verify_integrity=True)
    names = {"chair_rise": "Chair rise", "outward_walk": "Outward walk", "180_turn": "180° turn",
             "return_walk": "Return walk", "chair_turn_and_sit": "Turn and sit"}
    rows = []
    for key, name in names.items():
        r = data.loc[key, "body"]
        rows.append([name, int(r.reference), int(r.predicted), int(r.matches), fmt(r.iou, 2),
                     fmt(r.start_mae, 2), fmt(r.end_mae, 2)])
    table(CHECKS / "08_tug_phase_detection",
          ["Timed Up and Go phase", "Worn IMU", "GVHMR", "Matched", "Overlap", "Start error (s)", "End error (s)"],
          rows, spans=[(1, 4, "Participants with the phase"), (4, 7, "Median per participant")],
          equal=[range(1, 4), range(4, 7)])


def availability():
    data = read("../10_extractor/availability").set_index(["group", "feature", "method"], verify_integrity=True)
    total = int(data.people.max())
    rows, breaks, last = [], [], None
    for group, f in dict.fromkeys(data.index.droplevel("method")):
        worn, body = data.loc[group, f, "worn"], data.loc[group, f, "body"]
        if body.paired >= 30:
            continue
        if last not in (None, group):
            breaks.append(len(rows))
        rows.append([CONDITION[group] if group != last else "", NAME[f], int(worn.people), int(body.people),
                     int(body.paired)])
        last = group
    table(CHECKS / "09_feature_availability", ["Task", "Feature", "Worn IMU", "GVHMR", "Both"], rows,
          spans=[(2, 5, f"Participants with an estimate, of {total}")], left=(0, 1), group_col=0,
          breaks=breaks, equal=[range(2, 5)])


def trackers():
    data = read("../02_tracker/bench").query("stimulus == 3 and px == 1")
    rows = []
    for key, name in TRACKER.items():
        t = data[data.method.eq(key)]
        assert len(t) == 5 and t.noise_px.nunique() == t.drift_px.nunique() == t.r.nunique() == 1
        rows.append([name, fmt(t.r.iloc[0], 4), fmt(t.noise_px.iloc[0]), fmt(t.drift_px.iloc[0]),
                     f"{fmt(t.gain.min())}–{fmt(t.gain.max())}"])
    table(CHECKS / "10_tracker_fidelity",
          ["Tracker", "Position r", "Noise\n(pixels/frame)", "Drift over 30 s\n(pixels)", "Gain,\n0.1–6 Hz"], rows,
          spans=[(1, 5, "Known 1-pixel motion on the study's video")])

    quality = read("../03b_uncertainty/recorder/quality_check").set_index("band", verify_integrity=True)
    rows = []
    for band, hz in enumerate(("0.1–1", "1–3", "3–6")):
        r = quality.loc[band]
        d = (r.gain, r.lo, r.hi)
        np.testing.assert_allclose(d[0], r.direct - r.reduced)
        rows.append([hz, fmt(100*r.wins, 0), fmt(r.reduced), fmt(r.direct), d, interval(d, signed=True)])
    table(CHECKS / "11_track_quality_as_weight",
          ["Band (Hz)", "Windows where tracks\nbeat GVHMR (%)", "Speed and\npoint count",
           "+ fit residual\nand ambiguity", "", ""], rows,
          spans=[(2, 4, "Predicting those windows (AUC)"), (4, 6, "Change [95% CI]")],
          plots={4: Scale((-.025, 0, .025, .05, .075), 175)}, row=27)


def run_time():
    # Reported in prose only: 12_followup/README.md, section 2. Two TITAN RTX cards.
    rows = [["GVHMR, two GPUs", "747", "50 min"], ["HTD-Refine, two GPUs", "262", "1 h 30 min"],
            ["", "773", "3 h 20 min"], ["HTD-Refine, one GPU", "1", "about 25 s"]]
    table(CHECKS / "12_run_time", ["Step", "Clips", "Wall-clock time"], rows, breaks=[1, 3])


def make_checks():
    retest()
    clinic_speed()
    clip_length()
    cameras()
    phases()
    availability()
    trackers()
    run_time()
