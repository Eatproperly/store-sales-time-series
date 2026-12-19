"""Synthetic plan corruption. No simulated outcomes are used to fit or select forecasting weights."""

import numpy as np
import pandas as pd
import features as f
import panel
from protocol import C, OUT, DEV, HOLD
from learn import fit, predict
from score import rms


def stress():
    panel.prep()
    first = min(DEV + HOLD)
    net = fit(first, 71)
    ref = np.load(C / f"{first}_x_net71.npy")
    np.testing.assert_allclose(
        predict(net, np.load(C / f"{first}_x.npy")), ref, atol=1e-6
    )
    rows = []
    for day in sorted(DEV + HOLD):
        t = f.ix(day)
        raw = f.P[t + 1 : t + 17]
        y = f.actual(day)[0]
        # Illustrative fault: a store's count is raised to the 99th percentile of
        # previously seen counts, as if a broad catalogue replaced individual store plans.
        peak = np.quantile(f.P[t - 55 : t + 1], 0.99, axis=(0, 1))
        noisy = raw.copy()
        noisy[0] = np.maximum(noisy[0], peak[None])
        repaired, flags = panel.clean(t, noisy)

        def run(p):
            x = panel.make(t, t + 1, p)[0][None]
            return predict(net, x)[0] * np.load(f.C / f"{day}_state.npy")[0]

        # For a fair comparison apply the same store-day mask in all three scenarios.
        rows.append(
            dict(
                origin=day,
                flag=bool(flags[0]),
                clean=rms(run(raw), y),
                corrupt=rms(run(noisy), y),
                repaired=rms(run(repaired), y),
            )
        )
    summary = pd.DataFrame(rows)
    summary.to_csv(OUT / "stress.csv", index=False)
    print(summary.round(4))
    print(
        "pooled day one",
        np.sqrt(summary[["clean", "corrupt", "repaired"]].pow(2).mean()),
    )


if __name__ == "__main__":
    stress()
