"""Decompose held historical squared errors only after fitting and prediction."""

import features as f
import numpy as np
import pandas as pd
from study import GROUPS, OUT, v3


def run():
    f.init()
    rows = []
    data = np.load(OUT / "history.npz")
    for group, dates in GROUPS.items():
        y = np.concatenate([f.actual(d)[:n] for d, n in dates.items()]).astype("d")
        for key, z in [
            ("v3", np.concatenate([v3(d)[:n] for d, n in dates.items()])),
            ("v4", np.concatenate([data[d] for d in dates])),
        ]:
            e = y - z
            common = e.mean((1, 2), keepdims=True)
            store = e.mean(2, keepdims=True) - common
            fam = e.mean(1, keepdims=True) - common
            remainder = e - common - store - fam
            parts = np.array([np.mean(u**2) for u in (common, store, fam, remainder)])
            total = np.mean(e**2)
            np.testing.assert_allclose(total, parts.sum(), rtol=1e-10)
            rows.append(
                [
                    group,
                    key,
                    np.sqrt(total),
                    *(parts / total),
                    np.sum(e[y == 0] ** 2) / np.sum(e**2),
                    np.sum(e[y <= float(np.log1p(np.float32(5.0)))] ** 2)
                    / np.sum(e**2),
                ]
            )
    df = pd.DataFrame(
        rows,
        columns=[
            "group",
            "version",
            "rmsle",
            "date",
            "store",
            "family",
            "interaction",
            "zero_share",
            "at_most_five_share",
        ],
    )
    df.to_csv(OUT / "diagnosis.csv", index=False)
    print(df.round(4).to_string(index=False))


if __name__ == "__main__":
    run()
