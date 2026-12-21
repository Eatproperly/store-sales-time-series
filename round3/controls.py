"""Load the exact previous submission and the archived predictions, by date and by id."""

from functools import lru_cache
from pathlib import Path

import features as f
import numpy as np
import pandas as pd
from design import ARCHIVE, CACHE, TEST

V2 = Path("round2/results")


def by_id(path):
    x = pd.read_csv(path).set_index("id").sales
    assert x.index.is_unique and len(x) == f.IDS.size
    return x.loc[f.IDS.ravel()].values.reshape(16, 54, 33)


@lru_cache(maxsize=1)
def archive():
    table = pd.read_csv(V2 / "metrics.csv").set_index(["group", "origin"])
    data = {}
    with np.load(V2 / "forecasts.npz") as a:
        for k in a.files:
            group, day = k.split("_")
            data[day] = a[k][1].astype(float)
            score = np.sqrt(np.mean((f.actual(day) - data[day]) ** 2))
            assert abs(score - table.loc[(group, day), "blend"]) < 1.0e-6
    assert sorted(data) == ARCHIVE
    return data


def control(day, full=False):
    if day == TEST:
        return np.log1p(by_id(V2 / "submission_v2.csv"))
    if day in ARCHIVE:
        return archive()[day]
    key = "full" if full else "v2"
    return np.load(CACHE / f"{day}_{key}.npy").astype(float)


def support(t):
    enough = (np.nansum(f.Z[t - 27 : t + 1], 2) > 0).sum(0) >= 20
    promo = f.A[t + 1 : t + 17]
    return enough[None, :, None] & (promo >= 5) & (np.arange(16)[:, None, None] > 0)
