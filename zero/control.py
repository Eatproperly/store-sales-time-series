"""B3 feature control with the same sampled days, complexity and origin as the new tree."""

import numpy as np
import lightgbm as lgb
import time
import features as f
from features import C, EXTRA


def build(t, d):
    x = f.Z
    z = x[t - 27 : t + 1]
    current = f.DATES[d]
    q = d - 7 * ((d - t + 6) // 7)
    assert q <= t and 0 < d - t <= 16
    a = np.nanmean(x[q - np.arange(4) * 7], 0)
    dims = [np.arange(54)[:, None], np.arange(33)[None, :], f.G[:, None], f.K[:, None]]
    dims += [x[t - k] for k in (0, 1, 6, 13, 27, 55)]
    for n in (7, 14, 28, 56):
        series = x[t - n + 1 : t + 1]
        dims.extend([np.nanmean(series, 0), np.nanstd(series, 0)])
    v = np.expm1(x[t])
    w = current.day_of_week * 2 * np.pi / 7
    m = current.month * 2 * np.pi / 12
    dims.extend(
        [
            (z == 0).sum(0) / np.isfinite(z).sum(0),
            np.log1p(np.nansum(v, axis=1, keepdims=True)),
            np.log1p(np.nansum(v, axis=0)),
            d - t,
            np.log1p(f.P[d]),
            np.sin(w),
            np.cos(w),
            np.sin(m),
            np.cos(m),
            current.day / 31,
            current.day == 15 or current.is_month_end,
            np.nan_to_num(x[d - 364]),
            np.isfinite(x[d - 364]),
            a,
            f.H[d],
            WORK[d],
            np.isfinite(x[t]),
        ]
    )
    return np.stack(np.broadcast_arrays(*dims), -1).astype("f").reshape(-1, 35)


if __name__ == "__main__":
    import pandas as pd

    f.init()
    WORK = np.zeros_like(f.H)
    stores = pd.read_csv("data/stores.csv").sort_values("store_nbr")
    for r in pd.read_csv("data/holidays_events.csv").itertuples():
        if r.type == "Work Day" and pd.Timestamp(r.date) in f.DATES:
            WORK[
                f.ix(r.date),
                (r.locale == "National")
                | (stores.city == r.locale_name)
                | (stores.state == r.locale_name),
                0,
            ] = 1
    days = np.load(C / "days.npy")[::3]
    h = np.load(C / "train.npy", mmap_mode="r")[::3, 0, 0, 32].astype(int)
    X = np.array([build(d - j, d) for d, j in zip(days, h)])
    import sys

    for day in sys.argv[1:] or EXTRA:
        start = time.time()
        t = f.ix(day)
        n = (days <= t).sum()
        y = f.Z[days[:n]].ravel()
        model = lgb.LGBMRegressor(
            n_estimators=125,
            learning_rate=0.095,
            num_leaves=36,
            min_child_samples=100,
            max_bin=63,
            reg_lambda=3.0,
            random_state=21,
            n_jobs=1,
            verbosity=-1,
            force_col_wise=True,
        )
        model.fit(X[:n].reshape(-1, 35), y, categorical_feature=[0, 1, 2, 3])
        p = model.predict(np.concatenate([build(t, d) for d in range(t + 1, t + 17)]))
        np.save(C / f"{day}_control.npy", p.reshape(16, 54, 33).clip(0))
        print(day, n, time.time() - start, flush=True)
