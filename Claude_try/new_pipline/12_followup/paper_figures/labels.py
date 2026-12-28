"""Names from the reconstruction, tracking and scoring code, keyed by CSV identifiers."""
# The archived GVHMR simulation (body) and its reproduction (gv) appear in
# different panels. Use gv where both were scored, as in the refined contrasts.
MODEL = "htd_quiet_dn"
METHOD = {
    "gv": "GVHMR",
    "body": "GVHMR",
    "matched": "Smoothed GVHMR",
    "recorder_uniform": "GVHMR + Lucas–Kanade",
    "recorder_stage": "GVHMR + weighted Lucas–Kanade",
    "body_quiet_dn": "Calibrated GVHMR + sway correction",
    "uniform_quiet_dn": "GVHMR + Lucas–Kanade + sway correction",
    "stage_quiet_dn": "GVHMR + weighted Lucas–Kanade + sway correction",
    "htdref": "HTD-Refine",
    "htd_uniform": "HTD-Refine + Lucas–Kanade",
    MODEL: "HTD-Refine + sway correction",
    "htd_uniform_quiet_dn": "HTD-Refine + Lucas–Kanade + sway correction",
    # study/reconstruct_virtual_imus.py selects the lowest predicted loss per sensor/signal.
    "rout": "Per-sensor model selection",
    # experiments/18_recipe_v2/FROZEN_V2.md and lib/translator.py.
    "round2": "Temporal CNN + calibration",
    "worn": "Worn IMU",
}
# Nested headers disambiguate the body model and any modifications without
# repeating a long algorithm name over every column of a feature matrix.
HEAD = {
    "gv": ("GVHMR", "Baseline"),
    "body": ("GVHMR", "Baseline"),
    "matched": ("GVHMR", "Smoothed"),
    "recorder_uniform": ("GVHMR", "Lucas–\nKanade"),
    "recorder_stage": ("GVHMR", "Weighted\nLucas–\nKanade"),
    "body_quiet_dn": ("GVHMR", "Calibration\n+ sway\ncorrection"),
    "uniform_quiet_dn": ("GVHMR", "Lucas–Kanade\n+ sway\ncorrection"),
    "stage_quiet_dn": ("GVHMR", "Weighted\nLucas–Kanade\n+ sway\ncorrection"),
    "htdref": ("HTD-Refine", "Baseline"),
    "htd_uniform": ("HTD-Refine", "Lucas–\nKanade"),
    MODEL: ("HTD-Refine", "Sway\ncorrection"),
    "htd_uniform_quiet_dn": ("HTD-Refine", "Lucas–Kanade\n+ sway\ncorrection"),
    "rout": ("", "Per-sensor\nmodel\nselection"),
    "round2": ("", "Temporal\nCNN +\ncalibration"),
}
GROUP = {"all": "All features", "moving": "Moving tasks", "standing": "Standing"}
TASK = {"walk": "Walking", "tug": "Timed Up and Go", "turn_360": "360° turn",
        "sit_to_stand": "Chair rise", "sway": "Standing"}
REGION = {"trunk": "Trunk and head", "arm": "Arms and hands",
          "leg": "Thighs and shanks", "foot": "Feet"}
BAND = {"slow": "0.1–1", "mid": "1–3", "high": "3–6", "full": "0.1–6"}
SIGNAL = {"acc": "Acceleration", "gyr": "Angular velocity"}
METRIC = {"rho": "Spearman ρ", "icc": "ICC(A,1)"}
PANEL = {"all": "969_clips_48_features", "all_round2": "969_clips_46_features",
         "final_no_round2": "1000_clips_48_features", "final": "1000_clips_46_features",
         "htd": "222_clips_41_features", "htd_round2": "222_clips_39_features"}
CONDITION = {
    "walking": "Walking", "tug": "Timed Up and Go", "turn_360": "360° turn",
    "sit_to_stand": "Chair rise", "sway_eyes_open": "Eyes open", "sway_eyes_closed": "Eyes closed",
}
FEATURE = {
    "gait_speed": "Gait speed", "cadence": "Cadence", "stride_length": "Stride length",
    "step_time": "Step time", "stride_time": "Stride time",
    "double_support_percent": "Double support (%)", "step_time_sd": "Step time SD",
    "stride_time_sd": "Stride time SD", "step_time_cv": "Step time CV",
    "stride_time_cv": "Stride time CV", "gait_acceleration_rms": "RMS acceleration",
    "harmonic_ratio": "Harmonic ratio", "tug_chair_rise_duration": "Chair rise time",
    "tug_outward_walk_duration": "Outward walk time", "tug_180_turn_duration": "180° turn time",
    "tug_return_walk_duration": "Return walk time", "turn_duration": "Turn time",
    "turn_mean_angular_speed": "Mean turning speed", "turn_peak_angular_speed": "Peak turning speed",
    "turn_step_count": "Steps per turn", "five_rise_duration": "Five-rise time",
    "rising_duration": "Rising time", "lowering_duration": "Lowering time",
    "sit_to_stand_peak_vertical_velocity": "Peak vertical velocity",
    "rising_peak_trunk_angular_speed": "Peak trunk angular speed",
    "sway_acceleration_rms_AP": "RMS acceleration, AP",
    "sway_acceleration_rms_ML": "RMS acceleration, ML",
    "sway_acceleration_rms_horizontal": "Horizontal RMS acceleration",
    "sway_acceleration_range_AP": "Acceleration range, AP",
    "sway_acceleration_range_ML": "Acceleration range, ML",
    "sway_acceleration_path_length": "Acceleration path length",
    "sway_acceleration_ellipse_95_area": "95% ellipse area",
    "sway_centroidal_frequency_AP": "Centroid frequency, AP",
    "sway_centroidal_frequency_ML": "Centroid frequency, ML",
    "sway_extended_lumbar_acceleration_duration_normalized_jerk_cost": "Normalized jerk cost",
}


def method_headers(methods, start):
    headers, spans = [], []
    for j, name in enumerate(methods, start):
        parent, title = HEAD[name]
        headers.append(title)
        if parent and spans and spans[-1][2] == parent and spans[-1][1] == j:
            spans[-1] = spans[-1][0], j + 1, parent
        elif parent:
            spans.append((j, j + 1, parent))
    return headers, spans


def ordered_methods(names):
    names = set(names)
    if "gv" in names:
        names.discard("body")
    if names - HEAD.keys():
        raise KeyError(names - HEAD.keys())
    return [m for m in HEAD if m in names]

