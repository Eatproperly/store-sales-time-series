"""Evaluate locked V4 components with a daily, paired RMSLE comparison."""

import features as f
import numpy as np
import pandas as pd
import panel
from choose import compose, config, design, features
from layers import load
from study import GROUPS, OUT

NAMES = ["v3", "store_only", "network_only", "cycles_only", "seed46", "seed105", "v4"]


def compare(pred, y):
    mse = ((pred - y[..., None]) ** 2).mean((1, 2))
    scores = dict(zip(NAMES, mse.mean(0) ** 0.5))
    scores["improvement"] = scores["v3"] - scores["v4"]
    scores["days"] = len(pred)
    scores["won_days"] = int((mse[:, 0] > mse[:, -1]).sum())
    scores["mae3"], scores["mae4"] = np.abs(
        np.expm1(pred[..., [0, -1]]) - np.expm1(y)[..., None]
    ).mean((0, 1, 2))
    return scores


def evaluate():
    panel.prep()
    split, w = config()
    summary = []
    rows = []
    days = []
    families = []
    archive = {}
    used = set()
    for group, mapping in GROUPS.items():
        true = []
        preds = []
        for d, k in mapping.items():
            z, x = load(d)
            combined = design(d, x, split)
            t = f.ix(d)
            dates = f.DATES[t + 1 : t + k + 1].strftime("%Y-%m-%d")
            assert not used.intersection(dates)
            used.update(dates)
            y = f.actual(d)[:k]
            assert np.isfinite(y).all()
            forecasts = [z]
            for signals in [
                ("core", "broad"),
                ("direct", "hurdle"),
                ("shape", "level"),
            ]:
                mask = np.array(
                    [name.split("_")[0] in signals for name in features(split)]
                )
                forecasts.append(compose(z, combined, w * mask))
            for seed in [46, 105]:
                forecasts.append(compose(z, design(d, load(d, [seed])[1], split), w))
            forecasts.append(compose(z, combined, w))
            pred = np.stack(forecasts, -1)[:k]
            assert np.isfinite(pred).all() and np.array_equal(
                pred[0, ..., 0], pred[0, ..., -1]
            )
            rows.append(
                {
                    "group": group,
                    "origin": d,
                    "first": dates[0],
                    "last": dates[-1],
                    **compare(pred, y),
                }
            )
            archive[d] = pred[..., -1].astype("f")
            mse = ((pred - y[..., None]) ** 2).mean((1, 2))
            for i, date in enumerate(dates):
                days.append(
                    [
                        group,
                        d,
                        date,
                        mse[i, 0] ** 0.5,
                        mse[i, -1] ** 0.5,
                        mse[i, 0] - mse[i, -1],
                    ]
                )
            true.append(y)
            preds.append(pred)
        all_y = np.concatenate(true)
        all_pred = np.concatenate(preds)
        games = [r for r in rows if r["group"] == group]
        leave = []
        if len(mapping) > 1:
            for i in range(len(mapping)):
                mask = np.repeat(np.arange(len(mapping)) != i, list(mapping.values()))
                leave.append(compare(all_pred[mask], all_y[mask])["improvement"])
        summary.append(
            dict(
                group=group,
                windows=len(mapping),
                wins=sum(g["improvement"] > 0 for g in games),
                min_gain_excluding_one=min(leave) if leave else None,
                **compare(all_pred, all_y),
            )
        )
        e = ((all_pred - all_y[..., None]) ** 2).mean((0, 1))
        for i, name in enumerate(f.FAM):
            families.append(
                [
                    group,
                    name,
                    e[i, 0] ** 0.5,
                    e[i, -1] ** 0.5,
                    (e[i, 0] - e[i, -1]) / 33,
                ]
            )
    print(pd.DataFrame(summary).round(6).to_string(index=False))
    np.savez_compressed(OUT / "history.npz", **archive)
    pd.DataFrame(rows).to_csv(OUT / "periods.csv", index=False)
    pd.DataFrame(summary).to_csv(OUT / "summary.csv", index=False)
    pd.DataFrame(
        days, columns=["group", "origin", "date", "v3", "v4", "mse_gain"]
    ).to_csv(OUT / "days.csv", index=False)
    pd.DataFrame(
        families, columns=["group", "family", "v3", "v4", "contribution"]
    ).to_csv(OUT / "families.csv", index=False)


if __name__ == "__main__":
    evaluate()
