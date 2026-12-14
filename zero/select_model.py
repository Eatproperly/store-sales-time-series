"""Use only the four original development windows, never R or the extension, for weights."""

import json
from pathlib import Path
import numpy as np
import pandas as pd
import features as f
from features import C, DEV, R, EXTRA, TEST
from score import ref, fix

OUT = Path("zero/results")
OUT.mkdir(exist_ok=True)


def parts(day, b):
    def pred(k):
        return np.load(C / f"{day}_{k}.npy")

    return np.stack([b, pred("tree"), pred("nn")])


def select():
    scores = []
    for day in DEV:
        z = parts(day, ref(day))
        e = np.array([fix(day, q) - f.actual(day) for q in z]).reshape(3, -1)
        scores.append(e @ e.T / e.shape[1])
    rows = []
    for a in range(11):
        for b in range(11 - a):
            w = np.array([a, b, 10 - a - b]) / 10
            s = np.array([w @ s @ w for s in scores])
            rows.append([*w, np.sqrt(s.mean()), *np.sqrt(s)])
    t = pd.DataFrame(
        rows, columns=["reference", "tree", "nn", "pooled", *DEV]
    ).sort_values("pooled")
    t.to_csv(OUT / "weight_grid.csv", index=False)
    print(t.head())
    w = t.iloc[0, :3].values
    # fix() has a nonlinear median for cold starts, apply to components before blending.
    (OUT / "lock.json").write_text(
        json.dumps(
            dict(
                weights=w.tolist(),
                selection=DEV,
                regression=R,
                extra=EXTRA,
                submission=TEST,
                event="separate exploratory candidate",
                rank_metric="pooled RMSLE",
            ),
            indent=2,
        )
    )
    return w


def combine(day, b, w):
    zs = parts(day, b)
    return sum(weight * fix(day, z) for weight, z in zip(w, zs))


if __name__ == "__main__":
    f.init()
    select()
