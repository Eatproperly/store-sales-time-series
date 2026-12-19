"""Select a small log-space correction on the development periods only."""

import json

import features as f
import numpy as np
import pandas as pd
import panel
from layers import load
from patterns import eligible
from scipy.optimize import lsq_linear
from study import DEV, LATE, NEW, OUT, STRESS

OPTIONS = {
    "shared": (False, None),
    "split": (True, None),
    "family": (False, 9.0),
    "family_split": (True, 9.0),
}
SOURCES = ["core", "broad", "direct", "hurdle", "shape", "level"]


def design(day, x, split):
    if not split:
        return x
    valid = eligible(day, len(x))[..., None]
    a = x[..., :4]
    level = a.sum(0, keepdims=True) / np.maximum(1, valid.sum(0, keepdims=True))
    variation = (a - level) * valid
    return np.concatenate([variation, level * valid, x[..., 4:]], -1)


def features(split):
    if not split:
        return SOURCES
    return [
        s + "_" + part for part in ("daily", "average") for s in SOURCES[:4]
    ] + SOURCES[4:]


def stats(x, e):
    a = (
        np.concatenate([x, e[..., None]], -1)
        .reshape(-1, 33, x.shape[-1] + 1)
        .transpose(1, 0, 2)
    )
    return a.transpose(0, 2, 1) @ a


def solve(M, penalty, center):
    # Bounded least squares on the sufficient statistics with a ridge prior.
    d = len(M) - 1
    A = M[:d, :d] + penalty * np.eye(d)
    L = np.linalg.cholesky(A)
    b = np.linalg.solve(L, M[:d, d] + penalty * center)
    return lsq_linear(L.T, b, bounds=(0.0, 1.0), tol=1.0e-9).x


def weights(mats, shrink):
    total = mats.sum(0)
    shared = solve(total.sum(0), 1.0, 0.0)
    if shrink is None:
        return np.tile(shared, (33, 1))
    return np.stack([solve(m, shrink, shared) for m in total])


def compose(z, x, w):
    correction = np.einsum("hsfk,fk->hsf", x, w)
    return np.maximum(0, z + correction.clip(-0.65, 0.65))


def lock(seeds=(46, 105), write=True):
    panel.prep()
    data = {d: load(d, seeds) for d in DEV}
    scores = []
    results = []
    params = {}
    for name, (split, penalty) in OPTIONS.items():
        xs = {d: design(d, data[d][1], split) for d in DEV}
        grams = np.stack(
            [stats(xs[d], f.actual(d)[:k] - data[d][0]) for d, k in DEV.items()]
        )
        total = 0
        before = 0
        wins = 0
        count = 0
        for i, (d, n) in enumerate(DEV.items()):
            z = data[d][0]
            w = weights(np.delete(grams, i, 0), penalty)
            pred = compose(z, xs[d], w)
            y = f.actual(d)[:n]
            prior = ((z - y) ** 2).sum()
            post = ((pred - y) ** 2).sum()
            scores.append(
                {
                    "model": name,
                    "origin": d,
                    "v3": np.sqrt(prior / y.size),
                    "v4": np.sqrt(post / y.size),
                }
            )
            total += post
            before += prior
            count += y.size
            wins += int(post < prior)
        results.append(
            {
                "model": name,
                "v3": np.sqrt(before / count),
                "v4": np.sqrt(total / count),
                "wins": wins,
            }
        )
        params[name] = weights(grams, penalty)
    table = pd.DataFrame(results)
    # Prefer the simpler model if the difference is below 0.00005 RMSLE.
    name = table[table.v4 <= table.v4.min() + 0.00005].iloc[0].model
    split = OPTIONS[name][0]
    coef = pd.DataFrame(params[name], columns=features(split), index=f.FAM)
    print(table.to_string(index=False), flush=True)
    print(name, coef.mean().round(4).to_dict(), flush=True)
    if write:
        assert len(seeds) == 2
        pd.DataFrame(scores).to_csv(OUT / "sensitivity.csv", index=False)
        table.to_csv(OUT / "selection.csv", index=False)
        coef.to_csv(OUT / "weights.csv", index_label="family")
        (OUT / "lock.json").write_text(
            json.dumps(
                {
                    "model": name,
                    "split": split,
                    "seeds": seeds,
                    "dev": DEV,
                    "new": NEW,
                    "late": LATE,
                    "stress": STRESS,
                },
                indent=2,
            )
            + "\n"
        )


def config():
    info = json.loads((OUT / "lock.json").read_text())
    w = pd.read_csv(OUT / "weights.csv", index_col="family")
    assert list(w.columns) == features(info["split"]) and list(w.index) == list(f.FAM)
    return info["split"], w.values


if __name__ == "__main__":
    lock()
