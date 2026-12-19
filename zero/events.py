"""Onset-only event rule. Predictor never uses outcomes after forecast origin."""

import numpy as np
import features as f


def event(day):
    t = f.ix(day)
    z = f.Z

    def level(seq):
        return np.nanmean(np.expm1(seq), axis=0)

    # Compare prior-year imminent demand with this year's earlier quiet period.
    annual = level(z[t - 363 : t - 331])
    base = level(z[t - 55 : t - 27])
    exposed = ((annual + 1) > 4 * (base + 1)) & (annual >= 10)
    last = z[t - 1 : t + 1]
    hist = np.nanmean(
        z[t - 1 - np.arange(2, 7)[:, None] * 7 + np.arange(2)[None, :]], axis=0
    )
    shock = last - hist
    leads = exposed & (shock.min(0) > np.log(2)) & (last.min(0) >= np.log(11))
    # Suppress a new boost if that demand was already sustained in the prior fortnight.
    elevated = (z[t - 15 : t - 1] > np.log1p(base) + np.log(3)).sum(0) >= 7
    shift = np.zeros_like(base)
    for k in np.flatnonzero(leads.sum(0) >= 3):
        if elevated[leads[:, k], k].mean() >= 0.5:
            continue
        shift[exposed[:, k] & ~elevated[:, k], k] = min(
            1.15, 0.5 * np.nanmedian(shock[:, leads[:, k], k])
        )
    return shift


if __name__ == "__main__":
    f.init()
    for day in f.DEV + [f.R]:
        shift = event(day)
        print(
            day,
            [
                (i + 1, f.FAM[j], round(float(shift[i, j]), 2))
                for i, j in zip(*np.where(shift))
            ],
        )
