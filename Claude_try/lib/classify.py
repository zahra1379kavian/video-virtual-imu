"""Downstream classification: can a classifier move between worn and virtual signals?

Two label sets, both read from the recordings themselves:
  task     which of the five tasks a 2.5 s window comes from (walk, TUG, 360-degree turn, sit-to-stand, sway)
  eyes     eyes open against eyes closed, one decision per standing clip (a subtle difference in sway)

Four train/test directions for each virtual method, always with whole people held out:
  worn -> worn         the reference: what worn sensors achieve
  virtual -> worn      train on virtual signals, test on worn (the use case of a virtual IMU)
  worn -> virtual      a model built on worn sensors applied to video-derived signals
  virtual -> virtual   whether the virtual signals separate the classes at all

Features are deliberately plain and identical for every source: per site and signal, the RMS of each axis and of
the magnitude, RMS in 0.1-1, 1-3 and 3-6 Hz, spectral centroid, dominant frequency, jerk RMS and regularity
(peak autocorrelation at 0.3-1.5 s). All sources are band-limited to 0.1-6 Hz first, so a method cannot gain from
frequencies the others do not have. Scale-like features enter as logarithms.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

import dataset
import splits
import vimu

warnings.filterwarnings("ignore")
PRED = vimu.PRIVATE / "pred"
STORE = vimu.PRIVATE / "classify"
OUT = Path(os.environ["CLAUDE_TRY"]) / "tables/07_classification"
WINDOW, HOP = 320, 160                 # 2.5 s windows, half overlap, at 128 Hz
SETS = {"all 15 sites": list(range(15)), "lumbar": [0], "wrist (right)": [12], "legs and feet": [3, 4, 5, 6, 7, 8]}
SEED = 20261223


def signal(name, d):
    """(T, 90) dynamic signal of one clip for a source, 0.1-6 Hz."""
    if name == "worn":
        x = d["y_dyn"].astype(float)
    elif name == "body":
        x = d["x_dyn"][:, :90].astype(float)
    elif name == "rout":
        x = d["x_dyn"][:, 90:].astype(float)
    else:
        path = PRED / name / f"{d['clip_id']}.npz"
        if not path.exists():
            return None
        with np.load(path) as f:
            x = f["dyn"].astype(float)
    return sosfiltfilt(butter(4, 6.0, fs=d["fs"], output="sos"), x, axis=0)


def window_features(x, fs):
    """x (n, W, 90) -> (n, 30 * 11) features, site-major within signal."""
    n, w, _ = x.shape
    x = x - x.mean(1, keepdims=True)
    t = x.reshape(n, w, 30, 3)
    axis_rms = np.sqrt((t ** 2).mean(1))                                    # (n, 30, 3)
    mag_rms = np.sqrt((t ** 2).sum(3).mean(1))                              # (n, 30)
    spec = np.abs(np.fft.rfft(t * np.hanning(w)[None, :, None, None], axis=1)) ** 2
    power = spec.sum(3)                                                     # (n, F, 30)
    f = np.fft.rfftfreq(w, 1 / fs)
    bands = [np.sqrt(power[:, (f >= lo) & (f < hi)].sum(1) / w) for lo, hi in ((0.1, 1), (1, 3), (3, 6))]
    keep = (f >= 0.3) & (f <= 6)
    total = power[:, keep].sum(1) + 1e-30
    centroid = (power[:, keep] * f[keep][None, :, None]).sum(1) / total
    dominant = f[keep][power[:, keep].argmax(1)]
    jerk = np.sqrt((np.diff(t, axis=1) ** 2).sum(3).mean(1)) * fs
    # regularity: autocorrelation of the dominant-axis signal, best lag in 0.3-1.5 s
    lead = np.take_along_axis(t, axis_rms.argmax(2)[:, None, :, None], axis=3)[..., 0]       # (n, W, 30)
    ft = np.fft.rfft(lead, n=2 * w, axis=1)
    ac = np.fft.irfft(np.abs(ft) ** 2, axis=1)[:, :w]
    ac = ac / (ac[:, :1] + 1e-30)
    lags = slice(int(0.3 * fs), int(1.5 * fs))
    regular = ac[:, lags].max(1)
    scale = [axis_rms[..., 0], axis_rms[..., 1], axis_rms[..., 2], mag_rms, *bands, jerk]
    feats = [np.log(v + 1e-6) for v in scale] + [centroid, dominant, regular]
    return np.stack(feats, axis=2)                                          # (n, 30, 11)


def clip_rows(job):
    name, d = job
    x = signal(name, d)
    if x is None or len(x) < WINDOW:
        return None
    starts = np.arange(0, len(x) - WINDOW + 1, HOP)
    feats = window_features(np.stack([x[s:s + WINDOW] for s in starts]), d["fs"])
    return dict(clip_id=d["clip_id"], subject=d["subject"], task=d["task"], condition=d["condition"], feats=feats.astype(np.float32))


def load_features(name, data, workers=20):
    """Window descriptors of every clip in `data` that the source covers; cached per clip, so the explore and
    confirmation stages share one store and a later prediction is picked up without recomputing the rest."""
    STORE.mkdir(exist_ok=True)
    path = STORE / f"{name}.pkl"
    cache = {r["clip_id"]: r for r in pd.read_pickle(path)} if path.exists() else {}
    stamp = lambda d: (PRED / name / f"{d['clip_id']}.npz").stat().st_mtime if (PRED / name / f"{d['clip_id']}.npz").exists() else 0.0
    todo = [d for d in data if d["clip_id"] not in cache or cache[d["clip_id"]].get("stamp", 0.0) != stamp(d)]
    todo = [d for d in todo if name in ("worn", "body", "rout") or stamp(d) > 0]
    if todo:
        with ProcessPoolExecutor(workers) as pool:
            for d, r in zip(todo, pool.map(clip_rows, [(name, d) for d in todo], chunksize=16)):
                if r:
                    cache[d["clip_id"]] = r | dict(stamp=stamp(d))
        pd.to_pickle(list(cache.values()), path)
    wanted = {d["clip_id"] for d in data}
    return [r for r in cache.values() if r["clip_id"] in wanted]


def matrix(rows, sites, per_clip=False):
    """Stack windows (or clip means) into X with labels and groups."""
    cols = [s + 15 * k for k in range(2) for s in sites]
    xs, meta = [], []
    for r in rows:
        f = r["feats"][:, cols].reshape(len(r["feats"]), -1)
        if per_clip:
            f = f.mean(0, keepdims=True)
        xs.append(f)
        meta += [(r["clip_id"], r["subject"], r["task"], r["condition"])] * len(f)
    return np.concatenate(xs), pd.DataFrame(meta, columns=["clip_id", "subject", "task", "condition"])


def fit_predict(x_train, y_train, x_test, groups_train):
    # every person and class counts equally, however many windows they contributed
    w = pd.Series(1.0, index=range(len(y_train)))
    key = pd.Series(list(zip(groups_train, y_train)))
    w = 1.0 / key.map(key.value_counts())
    cls = pd.Series(y_train)
    w = (w / cls.map(key.drop_duplicates().map(lambda k: k[1]).value_counts())).to_numpy()
    scaler = StandardScaler().fit(x_train)
    model = LogisticRegression(C=0.5, max_iter=400).fit(scaler.transform(x_train), y_train, sample_weight=w / w.mean())
    z = scaler.transform(x_test)
    return model.predict(z), model.predict_proba(z), model.classes_


def evaluate(label, source_rows, worn_rows, people, folds, sites):
    """All four directions for one virtual source. Returns per-person scores."""
    per_clip = label == "eyes"
    select = (lambda m: m.task.eq("sway") & m.condition.isin(["eyes_open", "eyes_closed"])) if per_clip else (lambda m: m.task.notna())
    target = (lambda m: m.condition) if per_clip else (lambda m: m.task)
    xv, mv = matrix(source_rows, sites, per_clip)
    xw, mw = matrix(worn_rows, sites, per_clip)
    common = set(mv.clip_id) & set(mw.clip_id)
    keep_v, keep_w = (mv.clip_id.isin(common) & select(mv)).to_numpy(), (mw.clip_id.isin(common) & select(mw)).to_numpy()
    xv, mv, xw, mw = xv[keep_v], mv[keep_v].reset_index(drop=True), xw[keep_w], mw[keep_w].reset_index(drop=True)
    out = []
    for train_people, test_people in folds:
        for direction, (xa, ma), (xb, mb) in (("worn -> worn", (xw, mw), (xw, mw)), ("virtual -> worn", (xv, mv), (xw, mw)),
                                              ("worn -> virtual", (xw, mw), (xv, mv)), ("virtual -> virtual", (xv, mv), (xv, mv))):
            tr, te = ma.subject.isin(train_people).to_numpy(), mb.subject.isin(test_people).to_numpy()
            if tr.sum() < 20 or te.sum() < 2:
                continue
            pred, proba, classes = fit_predict(xa[tr], target(ma)[tr].to_numpy(), xb[te], ma.subject[tr].to_numpy())
            frame = mb[te].assign(direction=direction, truth=target(mb)[te].to_numpy(), pred=pred)
            if per_clip:
                frame["score"] = proba[:, list(classes).index("eyes_closed")]
            out.append(frame)
    return pd.concat(out, ignore_index=True)


def summarise(frame, label, draws=2000):
    rows = []
    rng = np.random.default_rng(SEED)
    for direction, g in frame.groupby("direction"):
        people = sorted(g.subject.unique())
        if label == "eyes":
            stat = lambda t: roc_auc_score(t.truth.eq("eyes_closed"), t.score) if t.truth.nunique() == 2 else np.nan
        else:
            stat = lambda t: balanced_accuracy_score(t.truth, t.pred)
        value = stat(g)
        by_person = {p: g[g.subject.eq(p)] for p in people}
        boot = []
        for _ in range(draws if label == "eyes" else 300):
            pick = rng.choice(people, len(people))
            boot.append(stat(pd.concat([by_person[p] for p in pick])))
        lo, hi = np.nanquantile(boot, [0.025, 0.975])
        rows.append(dict(direction=direction, value=value, lower=lo, upper=hi, people=len(people), decisions=len(g)))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("methods")
    parser.add_argument("--roles", default="explore")
    parser.add_argument("--tag", default="explore")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    data = dataset.load()
    split = splits.people()
    roles = args.roles.split(",")
    if roles == ["confirm"]:
        # classifiers are trained on explore + development people and tested on confirmation people
        people = split["confirm"]
        folds = [(split["explore"] + split["development"], split["confirm"])]
        data = [d for d in data if d["subject"] in people + folds[0][0]]
    else:
        people = split["explore"]
        folds = splits.folds(people)
        data = [d for d in data if d["subject"] in people]
    worn = load_features("worn", data)
    tables = []
    for name in args.methods.split(","):
        rows = load_features(name, data)
        for label in ("task", "eyes"):
            for set_name, sites in SETS.items():
                if label == "eyes" and set_name not in ("all 15 sites", "lumbar"):
                    continue
                frame = evaluate(label, rows, worn, people, folds, sites)
                tables.append(summarise(frame, label).assign(method=name, label=label, sites=set_name))
        print("done", name, flush=True)
    table = pd.concat(tables, ignore_index=True)
    table.round(4).to_csv(OUT / f"classification_{args.tag}.csv", index=False)
    pd.set_option("display.width", 250)
    for label in ("task", "eyes"):
        t = table[table.label.eq(label)]
        print(f"\n=== {label}: " + ("balanced accuracy" if label == "task" else "ROC AUC, eyes closed against open"))
        print(t.pivot_table(index=["sites", "method"], columns="direction", values="value").round(3).to_string())


if __name__ == "__main__":
    main()
