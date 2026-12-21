"""Estimate common store demand from calendar cycles and the shape of the promotion schedule."""

import features as f
import numpy as np
import pandas as pd
import panel
from panel import avg
from study import ALL, CACHE, OUT, TEST

CORE = [3, 5, 7, 8, 9, 12, 18, 25, 28, 30]
SECOND = [2, 6, 10, 11, 13, 14, 15, 16, 19, 23, 24, 26, 27, 29, 32, 0, 21]
PROMO = [3, 5, 7, 8, 9, 10, 11, 12, 15, 16, 18, 22, 24, 25, 28, 30]
ANCHORS = [
    min(ALL),
    "2016-09-03",
    "2017-01-15",
    "2017-03-31",
    "2017-06-14",
    "2017-07-30",
    TEST,
]


def snapshot(d):
    return max(a for a in ANCHORS if a <= d)


def init():
    global state, calendar, dom, dow, rel, days_left, flag, holiday
    panel.prep()
    # Fixed panels avoid including very intermittent departments in a traffic estimate.
    state = np.stack(
        [panel.Y[:, :, CORE].mean(2), panel.Y[:, :, SECOND].mean(2), f.T], 2
    )
    dates = f.DATES
    dom = dates.day.to_numpy()
    days_left = (dates.days_in_month - dates.day).to_numpy()
    dow = dates.day_of_week.to_numpy()
    holiday = f.H[:, :, 0]
    # Position relative to the nearest regular payment, or shifted to the preceding Friday.
    pos = np.arange(len(dates))
    pay = pos[(dom == 15) | (days_left == 0)]
    pay2 = pay - np.maximum(dow[pay] - 4, 0)

    def offsets(days):
        delta = pos[:, None] - days[None, :]
        return delta[np.arange(len(pos)), abs(delta).argmin(1)]

    rel = offsets(pay)
    shifted = offsets(pay2)
    calendar = np.stack(
        [
            dow,
            dom,
            days_left,
            rel,
            shifted,
            dom == 1,
            dom == 15,
            days_left == 0,
            dates.month,
            (dow >= 5) & (rel >= 0) & (rel <= 4),
            (dow >= 5) & (shifted >= 0) & (shifted <= 4),
            np.minimum(abs(dom - 15), np.minimum(dom - 1, days_left)),
            np.sin(2 * np.pi * dom / 15.22),
            np.cos(2 * np.pi * dom / 15.22),
        ],
        1,
    )
    flag = np.zeros((len(dates), 4), "f")
    for row in pd.read_csv("data/holidays_events.csv").itertuples():
        if (
            pd.Timestamp(row.date) not in dates
            or row.locale != "National"
            or row.transferred
        ):
            continue
        j = f.ix(row.date)
        flag[j, 0] = float(row.type not in ["Event", "Work Day"])
        flag[j, 1] = float("Madre" in row.description)
        flag[j, 2] = float("Carnaval" in row.description)
        flag[j, 3] = float("Navidad" in row.description)


def center(t):
    # Estimate local level, regular weekly pattern and typical deviation by day of pay cycle.
    h = np.arange(t - 363, t + 1)
    a = state[h]
    weight = np.exp((h - t) / 84.0)[:, None, None]
    ok = (
        (holiday[h] < 0.5)
        & (flag[h, 0, None] < 0.5)
        & (flag[h, 1, None] < 0.5)
        & (flag[h, 3, None] < 0.5)
    )
    ok = ok[:, :, None] & np.isfinite(a)

    def mean(v, w):
        return np.nansum(v * w, 0) / np.maximum(w.sum(0), 0.0001)

    recent = avg(a[-56:])
    # Downweight abrupt outliers after conditioning on weekday.
    week = a.reshape(52, 7, 54, 3)
    med = np.nanmedian(week[-12:], 0)
    clip = med[None] + np.clip(week - med[None], -0.34, 0.34)
    valid = ok.reshape(52, 7, 54, 3) & np.isfinite(clip)
    w = valid * weight.reshape(52, 7, 1, 1)
    typical = mean(clip, w)
    weekly = typical - typical.mean(0)
    innovations = a - np.tile(weekly, (52, 1, 1))
    level = mean(
        recent + np.clip(innovations - recent, -0.33, 0.33),
        ok * np.exp((h - t)[:, None, None] / 26),
    )
    # Remove slow shifts using complete weeks within observed history, never future labels.
    means = avg(week, axis=1)
    residual = (week - means[:, None] - weekly).reshape(364, 54, 3).clip(-0.42, 0.42)
    return h, level, weekly, residual, ok, innovations


def promo_features(t, d, plan):
    # Compare to both recent dates and similar campaigns within the public 16-day plan.
    hist = np.arange(t - 55, t + 1)
    p = np.concatenate([f.P[hist], plan], 0)
    u = d - t + 55
    valid = p.sum(2, keepdims=True) >= 5
    p = p[:, :, PROMO]
    feat = []
    v = np.where(valid, np.log1p(p), np.nan)
    daily = avg(v, 1)[:, None, :]
    effect = v - daily
    base = avg(effect[:56])
    typical = avg(effect[(np.arange(72) < 56) & ((np.arange(72) - u) % 7 == 0)])
    weekday = avg(v[(np.arange(72) < 56) & ((np.arange(72) - u) % 7 == 0)])
    market = effect[u] - base
    # Compute a day-specific reference from similar promotion quantities across all stores.
    w = np.exp(
        -abs(daily - daily[u]) * 4.0 - np.abs(np.arange(72) - u)[:, None, None] / 11.0
    )
    w[u] = 0

    def compare(a):
        return a[u] - np.nansum(a * w, 0) / np.maximum(
            0.001, np.nansum(w * np.isfinite(a), 0)
        )

    promo_delta = compare(effect)
    root = np.where(valid, np.sqrt(p + 0.375), np.nan)
    r = root - avg(root, 1)[:, None, :]
    local = compare(r)
    absolute = compare(root)
    norm = effect[u] - typical
    group = v[u] - weekday
    for x in [market, promo_delta, norm, group, local, absolute, compare(v)]:
        b = np.clip(x, -0.48, 0.48)
        feat.extend(
            [
                avg(b, 1),
                avg(b[:, :6], 1),
                avg(np.sign(b), 1),
                avg(abs(b), 1),
                np.nanmedian(b, 1),
                avg(b[:, [0, 2, 3, 7, 13]], 1),
                avg(b, None),
            ]
        )
    feat.extend(
        [np.log1p(p[u].sum(1)), valid[u, :, 0], valid[u].mean(), (p[u] > 0).mean(1)]
    )
    return feat


def row(t, d, plan, context):
    h, level, weekly, resid, ok, innov = context
    lag = d - t
    pos = (lag - 1) % 7
    weekly_now = weekly[pos]
    anchor = level + weekly_now
    fields = [
        np.arange(54),
        f.K,
        f.G,
        f.CITY,
        lag,
        *calendar[d],
        *flag[d],
        holiday[d],
        holiday[d - 1],
        holiday[min(d + 1, len(holiday) - 1)],
        panel.W[d, :, 0],
    ]
    weekend = (dow[h] >= 5) == (dow[d] >= 5)
    for mask in [
        rel[h] == rel[d],
        dom[h] == dom[d],
        np.abs(rel[h] - rel[d]) <= 1,
        (np.abs(rel[h] - rel[d]) <= 1) & weekend,
        (rel[h] == rel[d]) & weekend,
        (np.minimum(abs(rel[h]), 5) <= 3) & weekend,
    ]:
        good = ok * mask[:, None, None]
        effect = np.nansum(resid * good, 0) / (good.sum(0) + 3)
        fields.extend([effect[:, 0], effect[:, 2], effect[:, 0].mean()])
    for j in [0, 2, 1]:
        wd = weekly[:, :, j]
        r = innov[:, :, j] - level[:, j]
        fields.extend(
            [
                level[:, j],
                weekly_now[:, j],
                wd.std(0),
                wd[(5 - dow[t]) % 7],
                wd[(4 - dow[t]) % 7],
                avg(r[-7:]),
                avg(r[-14:]),
                avg(r[-28:]),
                avg(r[-84:]),
                avg(r[-7:]).mean(),
                avg(r[-28:]).mean(),
                np.nanstd(r[-56:], 0),
                avg(r[-56:].reshape(8, 7, 54)[:, pos]),
                avg(resid[-14:, :, j]),
            ]
        )
    fields.extend(promo_features(t, d, plan))
    x = np.nan_to_num(np.stack(np.broadcast_arrays(*fields), 1).astype("f"))
    return x, anchor


def block(t):
    context = center(t)
    plan = panel.clean(t, f.P[t + 1 : t + 17])[0]
    x, a = zip(*(row(t, t + i, plan, context) for i in range(1, 17)))
    return np.stack(x), np.stack(a)


def generate():
    init()
    rng = np.random.default_rng(810)
    days = np.arange(f.ix("2015-01-01"), f.ix(TEST) + 1)
    xs = []
    anchors = []
    for d in days:
        t = d - rng.integers(1, 17)
        x, a = row(t, d, panel.clean(t, f.P[t + 1 : t + 17])[0], center(t))
        xs.append(x)
        anchors.append(a)
    np.savez(CACHE / "market.npz", x=xs, a=anchors, days=days)
    for day in ALL:
        x, a = block(f.ix(day))
        np.savez(CACHE / f"{day}_market.npz", x=x, a=a)
    print("store-day features", len(days), x.shape, flush=True)


def train():
    import lightgbm as lgb

    init()
    data = np.load(CACHE / "market.npz")
    days = data["days"]
    x = data["x"]
    anchor = data["a"]
    for d in ANCHORS:
        n = (days <= f.ix(d)).sum()
        xx = x[:n].reshape(-1, x.shape[-1])
        aa = anchor[:n].reshape(-1, 3)
        target = state[days[:n]].reshape(-1, 3) - aa
        models = []
        for j in range(3):
            keep = (
                np.isfinite(target[:, j])
                & (aa[:, 0] > 1)
                & (aa[:, 2] > 2)
                & (np.abs(target[:, j]) < 1.1)
            )
            m = lgb.LGBMRegressor(
                objective="huber",
                alpha=0.19,
                num_leaves=19,
                learning_rate=0.055,
                n_estimators=178,
                min_child_samples=75,
                max_bin=63,
                colsample_bytree=0.75,
                subsample=0.85,
                subsample_freq=1,
                reg_lambda=4.0,
                random_state=331 + j,
                n_jobs=1,
                verbosity=-1,
                force_col_wise=True,
            )
            m.fit(xx[keep], target[keep, j], categorical_feature=[0, 1, 2, 3, 5])
            if d == TEST:
                m.booster_.save_model(str(OUT / f"market{j}.txt"))
            models.append(m)
        for day in ALL:
            if snapshot(day) != d:
                continue
            data = np.load(CACHE / f"{day}_market.npz")
            np.save(CACHE / f"{day}_store.npy", estimate(models, data["x"], data["a"]))
        print(d, n, flush=True)


def estimate(models, x, a):
    return a + np.stack(
        [
            m.predict(x.reshape(-1, x.shape[-1]), num_threads=1).reshape(len(x), 54)
            for m in models
        ],
        -1,
    )


if __name__ == "__main__":
    generate()
    train()
