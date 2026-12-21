"""Report chronological forecasts by origin. Disjoint calendar prefixes avoid counting days twice."""

import features as f
import numpy as np
import pandas as pd
from candidates import candidates
from design import ARCHIVE, FRESH, FULL, OUT
from selection import blend, config

NAMES = [
    "v2",
    "memory_promo",
    "analog",
    "peer",
    "half_calibration",
    "no_calibration",
    "v3",
]


def metrics(pred, y):
    mse = ((pred - y[..., None]) ** 2).mean((1, 2))
    scores = dict(zip(NAMES, np.sqrt(mse.mean(0))))
    scores["gain"] = scores["v2"] - scores["v3"]
    scores["days"] = len(y)
    scores["days_won"] = int((mse[:, 0] > mse[:, -1]).sum())
    scores["mae_v2"], scores["mae_v3"] = np.abs(
        np.expm1(pred[..., [0, -1]]) - np.expm1(y)[..., None]
    ).mean((0, 1, 2))
    return scores


def run():
    f.init()
    weights = config()
    table = []
    summary = []
    family = []
    days = []
    archive = {}
    seen = set()
    for group, dates in [
        ("archive", dict.fromkeys(ARCHIVE, 16)),
        ("fresh", FRESH),
        ("full", {FULL: FRESH[FULL]}),
    ]:
        group_pred = []
        group_y = []
        for day, k in dates.items():
            t = f.ix(day)
            dates_scored = f.DATES[t + 1 : t + 1 + k].strftime("%Y-%m-%d")
            if group != "full":
                assert not (set(dates_scored) & seen)
                seen.update(dates_scored)
            z, delta = candidates(day, group == "full")
            w = np.stack(
                [
                    np.zeros(4),
                    *np.eye(4)[:3],
                    [0, 0, 0, 0.5],
                    [*weights[:3], 0],
                    weights,
                ]
            ).T
            forecasts = blend(z[..., None], delta, w)
            assert np.array_equal(forecasts[0, ..., -1], z[0])
            pred = forecasts[:k]
            y = f.actual(day)[:k]
            assert np.isfinite(y).all() and np.isfinite(pred).all()
            table.append(
                dict(
                    group=group,
                    origin=day,
                    first=dates_scored[0],
                    last=dates_scored[-1],
                    **metrics(pred, y),
                )
            )
            group_pred.append(pred)
            group_y.append(y)
            archive[group + "_" + day] = pred[..., [0, -1]].astype("f")
            for j, date in enumerate(dates_scored):
                e = ((pred[j] - y[j, ..., None]) ** 2).mean((0, 1))
                days.append([group, day, date, e[0] ** 0.5, e[-1] ** 0.5, e[0] - e[-1]])
        all_pred = np.concatenate(group_pred)
        truth = np.concatenate(group_y)
        gains = []
        if len(dates) > 1:
            for i in range(len(dates)):
                rest = np.ones(len(dates), bool)
                rest[i] = False
                sel = np.repeat(rest, list(dates.values()))
                gains.append(metrics(all_pred[sel], truth[sel])["gain"])
        summary.append(
            dict(
                group=group,
                windows=len(dates),
                wins=sum(row["gain"] > 0 for row in table if row["group"] == group),
                min_gain_if_drop_one=min(gains) if gains else None,
                **metrics(all_pred, truth),
            )
        )
        errs = ((all_pred - truth[..., None]) ** 2).mean((0, 1))
        for j, name in enumerate(f.FAM):
            family.append(
                [
                    group,
                    name,
                    errs[j, 0] ** 0.5,
                    errs[j, -1] ** 0.5,
                    (errs[j, 0] - errs[j, -1]) / 33,
                ]
            )
    assert len(seen) == 296
    np.savez_compressed(OUT / "forecasts.npz", **archive)
    pd.DataFrame(
        days, columns=["group", "origin", "date", "v2", "v3", "mse_gain"]
    ).to_csv(OUT / "days.csv", index=False)
    pd.DataFrame(
        family, columns=["group", "family", "v2", "v3", "mse_contribution"]
    ).to_csv(OUT / "families.csv", index=False)
    pd.DataFrame(table).to_csv(OUT / "metrics.csv", index=False)
    pd.DataFrame(summary).to_csv(OUT / "summary.csv", index=False)
    print(pd.DataFrame(summary).round(6).to_string(index=False))


if __name__ == "__main__":
    run()
