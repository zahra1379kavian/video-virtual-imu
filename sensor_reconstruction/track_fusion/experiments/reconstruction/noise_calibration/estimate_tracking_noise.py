"""Stage 2: fix the size of the standing features.

Corrected 8 December 2026. Three changes from ../method1/stage2:
1. Camera noise is removed once. The cameras are joined by a plain weighted mean (the Stage 9 weights and
   the Stage 9 camera intervals, without its agreement shrink), and the noise power is subtracted from that.
   The first version subtracted it from a signal that Stage 9 had already shrunk by camera agreement.
2. One noise scale. With one camera, three video-only guesses of the noise share are compared on the
   development clips that do have two cameras (each development person held out in turn): the raw background
   patches (the first version), the background patches scaled to camera disagreement, and one fixed share per
   sensor, tracker and band. The guess with the smallest error is used. No IMU enters this choice.
3. One gain per sensor and per tracker (the three trackers do not have the same size).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fusion_workflow import *

DIR = STAGES[2]


def join(row):
    """First pass, video only: plain camera mean and the noise measured between camera pairs."""
    base = original(row)
    t = base["video_t"]
    data, _ = read(OLD / "prepared" / (row["clip_id"] + ".pkl"))
    paths = view_paths(row)
    work, pairs = {}, []
    for sid, (lever, support, stage9) in data.items():
        views = paths[sid]
        assert views
        masks = np.stack([(t >= v[2][0]) & (t <= v[2][-1]) for v in views], axis=1)
        np.testing.assert_array_equal(masks.any(1), support)
        weights = np.array([v[1] for v in views])
        for j, m in enumerate(TRACKERS):
            signals = [interp(t, v[2], v[3][j]) for v in views]
            fused = np.zeros((len(t), 2))
            for active in np.unique(masks, axis=0):
                if active.any():
                    select = (masks == active).all(1)
                    fused[select] = np.average(
                        [s[select] for s, yes in zip(signals, active) if yes],
                        axis=0,
                        weights=weights[active],
                    )
            estimates, pair_weights = [], []
            for i, (cam, w, t1, x, bg, _) in enumerate(views):
                for other, v, t2, y, bg2, _ in views[:i]:
                    use = (t1 >= t2[0]) & (t1 <= t2[-1])
                    if use.sum() < 24:
                        continue
                    u, z = x[j][use], interp(t1[use], t2, y[j])
                    f = 1 / np.median(np.diff(t1))
                    # Two cameras with independent noise of the same power: P(u-z) is twice that power.
                    noise = powers(u - z, f) / 2
                    size = [powers(u, f), powers(z, f)]
                    estimates.append(noise / np.maximum((size[0] + size[1]) / 2, 1e-20))
                    pair_weights.append(w * v)
                    for name, b, own in [(cam, bg, size[0]), (other, bg2, size[1])]:
                        if b is not None:
                            pairs.extend(
                                dict(
                                    clip_id=row["clip_id"],
                                    subject=row["subject"],
                                    cohort=row["cohort"],
                                    sensor=sid,
                                    tracker=m,
                                    camera=name,
                                    band=k,
                                    pair_noise=noise[k],
                                    background=b[k],
                                    power=own[k],
                                )
                                for k in range(len(BINS))
                            )
            work[sid, m] = dict(
                lever=lever,
                support=support,
                fused=fused,
                stage9=stage9[m],
                estimates=estimates,
                pair_weights=pair_weights,
                weights=weights,
            )
    dump(DIR / "work" / (row["clip_id"] + ".pkl"), (work, paths))
    return pairs


def finish(job):
    """Second pass: remove the noise power once, then measure the size ratio against the worn sensor."""
    row, scale = job
    base, real = original(row), original(row, "real")
    t, fs = base["video_t"], base["fs"]
    work, paths = read(DIR / "work" / (row["clip_id"] + ".pkl"))
    saved, extra, cal, noise = {}, {}, [], []
    for (sid, m), d in work.items():
        j = TRACKERS.index(m)
        views = paths[sid]
        if d["estimates"]:
            frac = np.clip(
                np.average(d["estimates"], axis=0, weights=d["pair_weights"]), 0, 1
            )
            w = d["weights"]
            eff = w.sum() ** 2 / (w @ w)
            # Noise share left in a weighted mean of eff cameras.
            frac = frac / np.maximum(eff * (1 - frac) + frac, 1e-12)
            source = "camera_disagreement"
        else:
            cam, w, t1, x, bg, _ = max(views, key=lambda v: v[1])
            rule, table = scale
            factor = table.get((sid, m), table["all"])
            own = np.maximum(powers(x[j], 1 / np.median(np.diff(t1))), 1e-20)
            if rule == "fixed_share" or bg is None:
                frac, source = factor["share"], "fixed_share"
            else:
                frac, source = (
                    np.clip(
                        (factor["scale"] if rule == "background_scaled" else 1.0)
                        * bg
                        / own,
                        0,
                        1,
                    ),
                    rule,
                )
        fused, support, lever = d["fused"], d["support"], d["lever"]
        f = np.fft.rfftfreq(len(t), 1 / fs)
        ft = np.fft.rfft(fused, axis=0)
        for k, (lo, hi) in enumerate(BINS):
            ft[(f >= lo) & (f < hi)] *= np.sqrt(1 - frac[k])
        cleaned = np.fft.irfft(ft, n=len(t), axis=0)
        inside = longest(support)
        power = powers(fused[inside], fs)
        saved[sid, m] = (lever, support, cleaned)
        # noise_power: camera noise still inside the joined signal, both directions together (m^2 per band).
        extra[sid, m] = dict(stage9=d["stage9"], removed=frac, noise_power=frac * power)
        noise.extend(
            dict(
                clip_id=row["clip_id"],
                sensor=sid,
                tracker=m,
                source=source,
                views=len(views),
                lo=lo,
                hi=hi,
                removed_fraction=frac[k],
                noise_rms_mm=1000 * np.sqrt(frac[k] * power[k] / 2),
            )
            for k, (lo, hi) in enumerate(BINS)
        )
        sl = longest(
            support
            & real["valid"]
            & base["valid"]
            & real["sensors"][sid]["valid"]
            & base["sensors"][sid]["valid"]
        )
        if sl.stop - sl.start >= 4 * fs:
            truth = rms(
                band(real["sensors"][sid]["values"]["Accelerometer"][sl], fs, 0.1, 1.0)
            )
            for name, signal in [("clean", cleaned), ("stage9", d["stage9"])]:
                est = standing_values(
                    base["sensors"][sid]["values"], signal, lever, np.diff(t), 1.0
                )["Accelerometer"][sl]
                size = rms(band(est, fs, 0.1, 1.0))
                if size > 1e-7:
                    cal.append(
                        dict(
                            subject=row["subject"],
                            cohort=row["cohort"],
                            clip_id=row["clip_id"],
                            sensor=sid,
                            tracker=m,
                            signal=name,
                            ratio=truth / size,
                        )
                    )
    dump(DIR / "inputs" / (row["clip_id"] + ".pkl"), (saved, paths, extra))
    return cal, noise


def evaluate(job):
    row, gains = job
    all_trials = trials(row)
    base = all_trials["baseline"]
    saved, _, extra = read(DIR / "inputs" / (row["clip_id"] + ".pkl"))
    vals, main = [], {}
    for mode, g in gains.items():
        for m in TRACKERS:
            changes = {}
            for (sid, tr), (lever, support, cleaned) in saved.items():
                if tr != m:
                    continue
                orig = base["sensors"][sid]["values"]
                # "refit" keeps the Stage 9 joined signal and changes only the gain: it shows what the gain alone does.
                signal = extra[sid, tr]["stage9"] if mode == "refit" else cleaned
                new = standing_values(
                    orig, signal, lever, np.diff(base["video_t"]), g.get((m, sid), 1.0)
                )
                changes[sid] = {
                    k: np.where(support[:, None], v, orig[k]).astype("float32")
                    for k, v in new.items()
                }
            trial = replace(all_trials[m], changes)
            vals.append(features(row, mode + "_" + m, trial))
            if mode == "dev":
                main[m] = changes
    # Stage 8 pushes camera noise through this same route, so it needs the gains used here.
    main["gains"] = gains["dev"]
    dump(cache(2, row), main)
    return pd.concat(vals)


def main():
    rows = catalog().query("task=='sway'").to_dict("records")
    pairs = pd.DataFrame([r for batch in pool_map(join, rows) for r in batch])
    pairs = pairs[(pairs.background > 0) & (pairs.power > 0)]
    pairs["share"] = (pairs.pair_noise / pairs.power).clip(0, 1)
    pairs["scale"] = pairs.pair_noise / pairs.background
    dev = pairs[pairs.cohort == "development"]
    keys = ["sensor", "tracker", "band"]

    def fitted(frame):
        return frame.groupby(keys)[["share", "scale"]].median()

    # Which video-only guess is closest to the noise share that two cameras measure? Each development person is held out.
    errors = []
    for held, test in dev.groupby("subject"):
        guess = test.join(
            fitted(dev[dev.subject != held]), on=keys, rsuffix="_fit"
        ).dropna(subset=["share_fit"])
        guesses = dict(
            background_raw=(guess.background / guess.power).clip(0, 1),
            background_scaled=(guess.scale_fit * guess.background / guess.power).clip(
                0, 1
            ),
            fixed_share=guess.share_fit,
        )
        errors.extend(
            dict(
                held=held,
                rule=name,
                band=k,
                error=(g[guess.band == k] - guess.share[guess.band == k])
                .abs()
                .median(),
            )
            for name, g in guesses.items()
            for k in range(len(BINS))
        )
    errors = pd.DataFrame(errors)
    errors.to_csv(DIR / "single_camera_noise_rule.csv", index=False)
    rule = errors.groupby("rule").error.mean().idxmin()
    print(
        errors.groupby(["rule", "band"]).error.mean().unstack().round(3).to_string(),
        "\nsingle-camera noise rule:",
        rule,
        flush=True,
    )
    table = fitted(dev)
    overall = dev.groupby("band")[["share", "scale"]].median()
    scale = {
        key: dict(
            share=g.droplevel([0, 1])
            .share.reindex(range(len(BINS)))
            .fillna(overall.share)
            .to_numpy(),
            scale=g.droplevel([0, 1])
            .scale.reindex(range(len(BINS)))
            .fillna(overall.scale)
            .to_numpy(),
        )
        for key, g in table.groupby(["sensor", "tracker"])
    }
    scale["all"] = dict(share=overall.share.to_numpy(), scale=overall.scale.to_numpy())
    table.to_csv(DIR / "single_camera_noise_settings.csv")
    result = pool_map(finish, [(row, (rule, scale)) for row in rows])
    ratios = pd.DataFrame([r for batch, _ in result for r in batch])
    ratios.to_csv(DIR / "calibration.csv", index=False)
    pd.DataFrame([r for _, batch in result for r in batch]).to_csv(
        DIR / "noise.csv", index=False
    )
    gains, locks = [], []
    for row in rows:
        fold = {}
        for mode, signal, everyone in [
            ("dev", "clean", False),
            ("loo", "clean", True),
            ("refit", "stage9", False),
        ]:
            train = ratios[
                ratios.subject.ne(row["subject"])
                & ratios.signal.eq(signal)
                & ((ratios.cohort == "development") | everyone)
            ]
            fold[mode] = (
                train.groupby(["tracker", "subject", "sensor"])
                .ratio.median()
                .groupby(["tracker", "sensor"])
                .median()
                .clip(lower=0.15)
                .to_dict()
            )
            locks.extend(
                dict(
                    subject=row["subject"],
                    mode=mode,
                    tracker=m,
                    sensor=s,
                    gain=v,
                    train=",".join(sorted(train.subject.unique())),
                )
                for (m, s), v in fold[mode].items()
            )
        gains.append((row, fold))
    pd.DataFrame(locks).drop_duplicates().to_csv(DIR / "gains.csv", index=False)
    raw = pd.concat(pool_map(evaluate, gains))
    raw.to_pickle(DIR / "features.pkl")
    print(
        scoreboard(raw, DIR, ("real", *TRACKERS))
        .query("cohort=='all' and task=='sway'")
        .to_string(index=False),
        flush=True,
    )


if __name__ == "__main__":
    main()
