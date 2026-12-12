"""Stage 3: the standing chain model.

Corrected 8 December 2026. Two changes from ../method1/stage3:
1. Sternum and forehead use one model. Their trunk lever is multiplied by the Stage 1b ratio in the fit, in
   the position and in the tilt (as Stage 1b does). Before, the fit treated them as rigid with the lumbar
   sensor and only the output tilt was multiplied.
2. One 2 Hz low-pass. The tracks enter the fit band-limited to 0.1-4 Hz, and the plan's 2 Hz low-pass is
   applied once, to the fitted state. Before, tracks already cut at 2 Hz were cut at 2 Hz again.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fusion_workflow import *
from scipy.spatial.transform import Rotation
from scipy.signal import butter, sosfiltfilt

DIR = STAGES[3]
ACTIVE = ("6360", "6306", "6307", "7450", "7464")
LEFT = ("7457", "7468", "7449")
RIGHT = ("7461", "7467", "7445")
ARM = LEFT + RIGHT


def design(row, ratios):
    with np.load(Path(row["clip"]) / "simulation/kinematics.npz") as k:
        floor = np.median(
            np.minimum(k["7469_position"][:, 2], k["7452_position"][:, 2])
        )
        scale = (
            row["height_m"] / row["mesh_height_m"]
            if np.isfinite(row["height_m"] * row["mesh_height_m"])
            else 1.0
        )
        joint = lambda i, j: (
            scale
            * (np.median((k["joints"][:, i, 2] + k["joints"][:, j, 2]) / 2) - floor)
        )
        knee, hip, shoulder = joint(4, 5), joint(1, 2), joint(16, 17)
        left = np.median(k["joints"][:, 16, :2] - k["joints"][:, 17, :2], 0)
        left /= np.linalg.norm(left)
        basis = np.array([[left[1], -left[0], 0.0], [*left, 0.0]])
        levers = {}
        for sid in PARTS:
            h = scale * (np.median(k[sid + "_position"][:, 2]) - floor)
            if sid in ARM:
                levers[sid] = np.array(
                    [
                        knee,
                        hip - knee,
                        shoulder - hip,
                        min(0, h - shoulder) if sid in LEFT else 0,
                        min(0, h - shoulder) if sid in RIGHT else 0,
                    ]
                )
            else:
                levers[sid] = np.r_[
                    np.maximum(0, np.minimum(h, [knee, hip, np.inf]) - [0, knee, hip]),
                    0,
                    0,
                ]
                # The upper trunk leans more than the lumbar sensor: same ratio for its path and its tilt.
                levers[sid][2] *= ratios.get(sid, 1.0)
        return levers, basis


def candidate(row, base, paths, tracker, ratios):
    native = base["video_t"]
    fs = 30.0
    t = np.linspace(native[0], native[-1], round((native[-1] - native[0]) * fs) + 1)
    fs = (len(t) - 1) / (t[-1] - t[0])
    n = len(t)
    normal, rhs = np.zeros((n, 10, 10)), np.zeros((n, 10))
    levers, basis = design(row, ratios)
    for sid, obs in paths.items():
        for cam, w, vt, x, bg, P in obs:
            keep = (t >= vt[0]) & (t <= vt[-1])
            H = np.einsum("ij,k->ikj", P, levers[sid]).reshape(2, 10)
            weight = w / np.sum(P**2)
            y = interp(t[keep], vt, x[TRACKERS.index(tracker)]) @ P.T
            normal[keep] += weight * (H.T @ H)
            rhs[keep] += weight * (y @ H)
    # Within each frame, solve observed modes only. Do not overwrite a sensor whose state is unidentified.
    eigen, Q = np.linalg.eigh(normal)
    ok = eigen > np.maximum(eigen[:, -1:], 1.0) * 1e-8
    inv = np.divide(1, eigen, out=np.zeros_like(eigen), where=ok)
    state = (
        Q @ ((inv * (np.swapaxes(Q, 1, 2) @ rhs[:, :, None])[:, :, 0])[:, :, None])
    )[:, :, 0]
    state = sosfiltfilt(butter(4, 2, fs=fs, output="sos"), state, axis=0).reshape(
        n, 5, 2
    )
    hidden = np.sum((Q**2) * (~ok)[:, None, :], axis=2).reshape(n, 5, 2).max(2)
    results = {}
    for sid, L in levers.items():
        if sid in FEET.values():
            continue
        seg = (
            3
            if sid in LEFT
            else 4
            if sid in RIGHT
            else 0
            if sid in ["7450", "7464"]
            else 1
            if sid in ["6306", "6307"]
            else 2
        )
        needed = L != 0
        needed[seg] = True
        good = hidden[:, needed].max(1) < 1e-5
        # Remove edge transients and bridge only the short gaps already covered by the fallback route.
        good &= (t >= t[0] + 0.3) & (t <= t[-1] - 0.3)
        support = np.interp(native, t, good.astype(float)) > 0.999
        if not support.any():
            continue
        pos = np.einsum("tsd,s->td", state, L)
        acc = (
            interp(
                native, t, np.gradient(np.gradient(pos, 1 / fs, axis=0), 1 / fs, axis=0)
            )
            @ basis
        )
        tilt = interp(native, t, state[:, seg]) * ratios.get(sid, 1.0)
        vector = tilt[:, :1] * basis[1] - tilt[:, 1:] * basis[0]
        mean = Rotation.from_quat(
            base["sensors"][sid]["values"]["Orientation"][:, [1, 2, 3, 0]]
        ).mean()
        R = Rotation.from_rotvec(vector) * mean
        results[sid] = (
            support,
            kinematics_values(R, R.inv().apply(acc + [0, 0, 9.80665]), np.diff(native)),
        )
    return results


def job(row):
    all_trials = trials(row)
    base = all_trials["baseline"]
    step2 = read(cache(2, row))
    paths = view_paths(row, 4.0)
    ratios = (
        pd.read_csv(FUSION_CACHE / "trunk_ratios.csv", dtype={"sensor": str})
        .set_index("sensor")
        .ratio.to_dict()
    )
    meta = {k: row[k] for k in CLIP_KEYS}
    feats, signals, coords, coverage = [], [], [], []
    for m in TRACKERS:
        back = replace(all_trials[m], step2[m])
        pred = candidate(row, base, paths, m, ratios)
        changes = {}
        for sid, (good, values) in pred.items():
            prior = back["sensors"][sid]["values"]
            changes[sid] = {
                k: np.where(good[:, None], v, prior[k]).astype("float32")
                for k, v in values.items()
            }
        coverage.extend(
            meta
            | dict(tracker=m, sensor=s, share=pred[s][0].mean() if s in pred else 0)
            for s in PARTS
        )
        gate = replace(back, {s: v for s, v in changes.items() if s in ACTIVE})
        feats.append(features(row, m, gate))
        signals.extend(
            signal_scores(meta, all_trials["real"], {m: replace(back, changes)})
        )
        coords.extend(
            coordination_rows(
                meta, {"real": all_trials["real"], m: gate}, base["valid"]
            )
        )
        dump(
            DIR / m / (row["clip_id"] + ".pkl"),
            {s: v for s, v in changes.items() if s in ACTIVE},
        )
    return pd.concat(feats), signals, coords, coverage


def main():
    result = pool_map(job, catalog().query("task=='sway'").to_dict("records"))
    feats = pd.concat([r[0] for r in result])
    feats.to_pickle(DIR / "features.pkl")
    old = pd.read_pickle(STAGES[2] / "features.pkl").query(
        "method.str.startswith('dev_')", engine="python"
    )
    summary = scoreboard(pd.concat([feats, old]), DIR)
    sig = pd.DataFrame([v for r in result for v in r[1]])
    sig.to_pickle(DIR / "signals.pkl")
    summarize_signals(sig).to_csv(DIR / "signal_summary.csv", index=False)
    coords = pd.DataFrame([v for r in result for v in r[2]])
    coords = coords.dropna(subset=["angular_speed_correlation"]).drop_duplicates()
    keys = CLIP_KEYS + ["sensor", "other"]
    wide = coords.pivot(
        index=keys, columns="method", values="angular_speed_correlation"
    ).reset_index()
    for m in TRACKERS:
        wide[m] = (wide[m] - wide.real).abs()
    wide.to_csv(DIR / "coordination.csv", index=False)
    wide.groupby(["cohort", "condition", "sensor", "other"])[
        list(TRACKERS)
    ].median().groupby(["cohort", "condition"]).median().to_csv(
        DIR / "coordination_summary.csv"
    )
    pd.DataFrame([v for r in result for v in r[3]]).to_csv(
        DIR / "coverage.csv", index=False
    )
    print(summary.query("cohort=='evaluation'").to_string(index=False))


if __name__ == "__main__":
    main()
