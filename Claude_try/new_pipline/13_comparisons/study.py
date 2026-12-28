"""Shared cohort, file locations and arm definitions. All participant data stay private."""

from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PRIVATE = HERE / "private"
FOLLOW = HERE.parent / "12_followup"
BODY = HERE.parent / "01b_body/private"
SETS = FOLLOW / "private/sets"
OUT = HERE / "tables"
FIG = HERE.parent / "figures/revised/comparisons"
REF = "htd_quiet_dn"
PAPER = [
    "gv",
    "matched",
    "htdref",
    "htd_uniform",
    REF,
    "htd_uniform_quiet_dn",
    "stage_quiet_dn",
    "uniform_quiet_dn",
    "rout",
]
# Sparse accelerometer overrides. Reuse a base only outside its gate.
BASES = {
    "gv": BODY / "gv",
    "matched": BODY / "matched",
    "htdref": BODY / "htdref",
    "htd_uniform": SETS / "htd_uniform",
    **{k: PRIVATE / "signals" / k for k in ("wham", "gs", "ws", "hi", "wsi")},
}
OVERLAYS = {
    REF: "htdref",
    "htd_uniform_quiet_dn": "htd_uniform",
    "gv_q": "gv",
    "matched_q": "matched",
    "wham_q": "wham",
    "gs_q": "gs",
    "ws_q": "ws",
    "hi_q": "hi",
    "wsi_q": "wsi",
    **{
        k: "htdref"
        for k in (
            "raw_views",
            "one_view",
            "gravity",
            "translation",
            "lk2",
            "at2",
            "fast",
            "slow",
            "short",
            "long",
            "low",
            "high",
            "htd_quiet_cont",
        )
    },
}


def cohort():
    import vimu

    c = vimu.catalog("evaluation")
    assert len(c) == 1000 and c.subject.nunique() == 35
    assert set(c.subject).isdisjoint(vimu.catalog("development").subject)
    x = c[c.clip_id.isin(p.stem for p in BASES["htdref"].glob("*.npz"))].copy()
    assert x.clip_id.is_unique and len(x) == 969 and x.subject.nunique() == 35
    assert x.groupby("task").size().to_dict() == {
        "walk": 774,
        "tug": 70,
        "turn_360": 31,
        "sit_to_stand": 28,
        "sway": 66,
    }
    return x.sort_values("clip_id").reset_index(drop=True)


def folder(name):
    if name in BASES:
        return BASES[name]
    return (SETS if name in {REF, "htd_uniform_quiet_dn", "htd_quiet_cont"} else PRIVATE / "signals") / name


def write_npz(path, **values):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp.npz")
    np.savez(temp, **values)
    temp.replace(path)


PRINCIPAL = {"external": ["gs_q", "hi_q", "wham_q", "ws_q", "wsi_q"], "ablation": ["gv_q", "htdref", "gv"]}
PANELS = {
    "anchor": PAPER,
    "external": [REF, *PRINCIPAL["external"], "gv_q", "matched_q", "rout", "gv"],
    "ablation": [
        REF,
        *PRINCIPAL["ablation"],
        "raw_views",
        "one_view",
        "gravity",
        "translation",
        "lk2",
        "at2",
        "short",
        "long",
        "slow",
        "fast",
        "low",
        "high",
        "htd_quiet_cont",
        "htd_uniform_quiet_dn",
    ],
}
EXTRA = {
    "external": [
        ("gv_q", "wham_q"),
        ("gs_q", "ws_q"),
        ("wham_q", "ws_q"),
        ("ws_q", "wsi_q"),
        ("gs_q", "gv_q"),
    ],
    "ablation": [("raw_views", "one_view"), ("lk2", "at2"), ("htdref", "gv"), ("gv_q", "gv")],
}


def comparisons(panel):
    return [(REF, m) for m in PANELS[panel] if m != REF] + EXTRA.get(panel, [])
