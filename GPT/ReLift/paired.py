"""Compare methods on a table containing one row per participant."""

import numpy as np

SEED = 42136


def comparison(people, method, control):
    delta = (people[method] - people[control]).to_numpy()
    if not np.isfinite(delta).all():
        raise ValueError("Incomplete paired observations")
    boot = np.random.default_rng(SEED).choice(delta, (10000, len(delta))).mean(1)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return {
        "participants": len(delta),
        "method": method,
        "control": control,
        "baseline": people[control].mean(),
        "estimate": people[method].mean(),
        "delta": delta.mean(),
        "ci_low": lo,
        "ci_high": hi,
        "improved": int((delta < -1e-12).sum()),
        "worse": int((delta > 1e-12).sum()),
    }
