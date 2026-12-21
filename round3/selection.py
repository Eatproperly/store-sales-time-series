"""Lock a coarse grid of log-space weights on the archived forecasts before scoring new dates."""

import itertools
import json

import features as f
import numpy as np
import pandas as pd
from candidates import candidates
from design import ARCHIVE, FRESH, FULL, OUT

NAMES = ["memory_promo", "analog", "peer", "calibration"]


def grid():
    return np.array(
        [
            [a / 10, b / 10, c / 10, k / 4]
            for a, b, c in itertools.product(range(5), repeat=3)
            if a + b + c <= 7
            for k in range(5)
        ]
    )


def blend(z, deltas, weights):
    return np.maximum(0.0, z + deltas @ np.asarray(weights))


def config():
    return json.loads((OUT / "selection.json").read_text())["weights"]


def lock():
    f.init()
    choices = grid()
    mse = []
    for d in ARCHIVE:
        z, delta = candidates(d)
        actual = f.actual(d)
        # Account exactly for nonnegativity at inference time.
        rows = np.empty(len(choices))
        for i in range(0, len(choices), 48):
            diff = blend(z[..., None], delta, choices[i : i + 48].T) - actual[..., None]
            rows[i : i + 48] = np.mean(diff**2, (0, 1, 2))
        mse.append(rows)
    mse = np.array(mse)
    score = np.sqrt(mse.mean(0))
    best = score.argmin()
    table = pd.DataFrame(choices, columns=NAMES)
    table["rmsle"] = score
    table.sort_values("rmsle").to_csv(OUT / "grid.csv", index=False)
    log = []
    for i, d in enumerate(ARCHIVE):
        omit = np.delete(mse, i, axis=0).mean(0)
        opt = omit.argmin()
        log.append(
            [
                d,
                *choices[opt],
                mse[i, 0] ** 0.5,
                mse[i, opt] ** 0.5,
                omit[0] ** 0.5 - omit[best] ** 0.5,
            ]
        )
    loo = pd.DataFrame(
        log, columns=["origin", *NAMES, "v2", "reselected", "fixed_gain_without_window"]
    )
    loo.to_csv(OUT / "sensitivity.csv", index=False)
    data = {
        "components": NAMES,
        "weights": choices[best].tolist(),
        "grid_size": len(choices),
        "archive": ARCHIVE,
        "archive_v2": score[0],
        "archive_v3": score[best],
        "reselected_rmsle": np.sqrt((loo.reselected**2).mean()),
        "fresh_scoring_days": FRESH,
        "full_check": FULL,
    }
    (OUT / "selection.json").write_text(json.dumps(data, indent=2) + "\n")
    print(data)


if __name__ == "__main__":
    lock()
