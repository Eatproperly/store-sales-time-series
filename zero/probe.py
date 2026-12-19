"""Targeted product interruption study. Does not participate in model selection."""

import warnings, json
import numpy as np
import pandas as pd
import features as f
from features import C
from score import rms
from select_model import OUT, combine

PROBES = ["2017-03-31", "2016-11-10"]


def blackout(day):
    t = f.ix(day)
    volume = f.P.sum(1)
    normal = volume[t - 55 : t + 1]
    reliable = (np.mean(normal > 0, axis=0) >= 0.98) & (np.median(normal, axis=0) >= 20)
    zero = volume[t : t + 17] == 0
    adjacent = zero[:-1] | np.concatenate((zero[2:], np.zeros((1, 33), bool)))
    return (
        reliable & zero[1:] & adjacent & ((f.A[t + 1 : t + 17] > 0).mean(axis=1) > 0.8)
    )


def prepare():
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    for day in PROBES:
        t = f.ix(day)
        np.save(
            C / f"{day}_X.npy",
            np.array([f.build(t, d)[0] for d in range(t + 1, t + 17)]),
        )
        np.save(
            C / f"{day}_state.npy",
            np.array([f.state(t, d) for d in range(t + 1, t + 17)]),
        )


def evaluate():
    w = json.loads((OUT / "lock.json").read_text())["weights"]
    rows = []
    for day in f.DEV + [f.R] + f.EXTRA + PROBES + [f.TEST]:
        t = f.ix(day)
        mask = blackout(day)
        data = dict(
            origin=day,
            family_days=int(mask.sum()),
            triggers=" | ".join(
                str(f.DATES[t + i + 1].date()) + " " + f.FAM[j]
                for i, j in zip(*np.where(mask))
            ),
        )
        if day != f.TEST:
            z = f.actual(day)
            if day in PROBES:
                b = np.load(C / f"{day}_control.npy")
                pred = combine(day, b, w)
                data["control"] = rms(b, z)
            else:
                pred = np.load(OUT / "predictions.npz")["blend_" + day]
            alt = pred * (~mask[:, None, :])
            data.update(
                base=rms(pred, z),
                with_rule=rms(alt, z),
                true_all_zero=int(((z.sum(1) == 0) & mask).sum()),
            )
            if day in PROBES:
                # 2017-04-16 also occurs in D2. Exclude that day for the 15-day check.
                end = 15 if day == PROBES[0] else 16
                data.update(
                    unique_base=rms(pred[:end], z[:end]),
                    unique_rule=rms(alt[:end], z[:end]),
                )
        rows.append(data)
    tab = pd.DataFrame(rows)
    tab.to_csv(OUT / "probe.csv", index=False)
    print(tab.to_string(index=False))


if __name__ == "__main__":
    import sys

    f.init()
    if "prepare" in sys.argv:
        prepare()
    else:
        evaluate()
