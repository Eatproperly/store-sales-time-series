"""Issue dates and disjoint scored horizons. Reserve the most recent four periods for confirmation."""

from pathlib import Path

import design
import numpy as np
from controls import by_id

TEST = design.TEST
NEW = {
    "2016-06-30": 16,
    "2016-07-16": 14,
    "2016-10-31": 16,
    "2016-11-16": 10,
    "2017-01-31": 6,
    "2017-03-31": 15,
}
STRESS = {"2016-12-12": 12}
OLD = dict(sorted({**dict.fromkeys(design.ARCHIVE, 16), **design.FRESH}.items()))
DEV = {d: n for d, n in OLD.items() if d < "2017-06-14"}
LATE = {d: n for d, n in OLD.items() if d not in DEV}
GROUPS = {"dev": DEV, "new": NEW, "late": LATE, "december": STRESS}
ALL = sorted([*OLD, *NEW, *STRESS]) + [TEST]
CACHE = Path("round4/cache")
OUT = Path("round4/results")
BASE = Path("round3/results")
for folder in [CACHE, OUT]:
    folder.mkdir(exist_ok=True)


def v3(day):
    if day == TEST:
        return np.log1p(by_id(BASE / "submission_v3.csv"))
    if day in OLD:
        k = (
            "full"
            if day == design.FULL
            else "fresh"
            if day in design.FRESH
            else "archive"
        )
        with np.load(BASE / "forecasts.npz") as fp:
            return fp[k + "_" + day][..., 1].astype("d")
    with np.load(OUT / "new_v3.npz") as fp:
        return fp[day].astype("d")
