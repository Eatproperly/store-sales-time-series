"""Match campaign profiles across dates and stores, using known promotion counts only."""

import sys
import time

import features as f
import numpy as np
import panel
from design import ALL, CACHE, OUT, TEST
from panel import avg, sd
from protocol import C


def extra(t, d, plan):
    hist = np.arange(t - 83, t + 1)
    p = plan[d - t - 1]
    l = np.log1p(p)
    v = panel.V[hist]
    y = panel.Y[hist]
    m = avg(y)
    past = panel.A[hist]
    # Compare the entire 54-store promotion profile of a family to each of the preceding 84 days.
    dist = abs(past - l)
    common = avg(np.minimum(dist, 1.5), 1)[:, None, :]
    den = (np.sqrt(p + 1) + np.sqrt(f.P[hist] + 1)) * 0.5
    local = abs(p - f.P[hist]) / den
    weekday = ((d - hist) % 7 == 0)[:, None, None]
    age = np.exp(((hist - t) / 55).astype("f"))[:, None, None]
    a = np.exp(-1.7 * common - 1.25 * local) * age * v
    b = np.exp(-3 * common) * age * v

    def shrink(weights, value, prior):
        return np.nansum(weights * value, 0) / (prior + np.nansum(weights, 0))

    # Separate a change in local store traffic from a family-specific demand shock.
    ctr = y - m
    store = avg(np.clip(ctr, -0.50, 0.50), 2)[:, :, None]
    net = ctr - store
    h1 = shrink(a, net, 1.75)
    h2 = shrink(a * (weekday + 0.08), ctr, 0.75)
    h3 = shrink(b, net, 2.0)
    h4 = shrink(a, (y > 0) - avg((y > 0).astype("f")), 2.0)
    exposure = shrink(b, l - past, 1.0)
    residual = exposure - exposure.mean(0)
    # Relative position of this store within a campaign. A new assortment is allowed to
    # have its own store effects. Estimate them on the other days of the published block.
    block = np.log1p(plan)
    valid = plan.sum(-1, keepdims=True) >= 5
    block = np.where(valid, block, np.nan)
    inter = block - avg(block, 1)[:, None]
    near = avg(abs(block - l), 1)
    proximity = np.exp(-3.5 * near[:, None, :])
    proximity[d - t - 1] = 0.0
    dev = inter[d - t - 1] - shrink(proximity, inter, 0.1)
    # Variance-stabilized count differences are more discriminative when counts are high.
    root = np.sqrt(plan + 0.25)
    centered = root - root.mean(1, keepdims=True)
    ray = centered[d - t - 1] - shrink(proximity, centered, 0.2)

    def pool(r, cap):
        return np.clip(r, -cap, cap).mean(1, keepdims=True)

    dist2 = np.maximum(0, (np.sqrt(p + 0.25) - np.sqrt(f.P[hist] + 0.25)) ** 2)
    match = shrink(b, dist2, 1.0)
    sales_sd = sd(net)
    recent = avg(y[-14:]) - avg(y[-42:])
    # Compare to nearby stores in the same family, using past sales, type and planned promotions.
    mean = avg(block)
    delta = avg(past)

    def diff(z):
        return abs(z[None, :, :] - z[:, None, :])

    w = np.exp(
        -1.2 * diff(m)
        - 1.8 * diff(mean)
        - 1.1 * diff(delta)
        - 0.55 * (f.K[None, :] != f.K[:, None])[:, :, None]
    )
    w[np.arange(54), np.arange(54)] = 0
    w /= np.maximum(0.05, w.sum(1, keepdims=True))

    def mix(z):
        return (w * z[None, :, :]).sum(1)

    rel = l - mean
    contrast = rel - mix(rel)
    sq = np.sqrt(p + 0.25) - avg(root)
    sq = sq - mix(sq)
    # Robust weekday and pay-cycle deviations with family-level shrinkage.
    daynum = f.DATES[hist].day.to_numpy()
    pay = (np.minimum(daynum - 1, abs(daynum - 15)) < 3)[:, None, None]
    effect = shrink(pay * v, net, 3.0)
    stable = shrink(weekday * v, np.clip(ctr, -0.7, 0.7), 1.0)
    fields = [
        h1,
        h2,
        h3,
        h4,
        h1 - h3,
        np.log1p(np.nansum(a, 0)),
        exposure,
        residual,
        dev,
        ray,
        match,
        contrast,
        sq,
        pool(residual, 0.6),
        pool(ray, 0.6),
        pool(dev, 0.45),
        pool(contrast, 0.6),
        pool(sq, 0.65),
        mix(recent),
        sales_sd,
        effect,
        effect.mean(0),
        stable,
        stable.mean(0),
        mix(stable),
        mix(h1),
        np.nanmin(common, 0),
        p - mix(p),
    ]
    return np.nan_to_num(np.stack(np.broadcast_arrays(*fields), -1).astype("f"))


def generate():
    start = time.time()
    panel.prep()
    ix = np.load(C / "index.npz")
    for i, (d, k) in enumerate(zip(ix["days"], ix["leads"])):
        t = d - k
        x = extra(t, d, f.P[t + 1 : t + 17])
        if not i:
            mat = np.lib.format.open_memmap(
                CACHE / "extra.npy",
                mode="w+",
                dtype="f",
                shape=(len(ix["days"]), *x.shape),
            )
        mat[i] = x
        if i % 200 == 0:
            print(i, round(time.time() - start, 1), flush=True)
    mat.flush()
    for day in ALL:
        t = f.ix(day)
        plan = panel.clean(t, f.P[t + 1 : t + 17])[0]
        np.save(
            CACHE / f"{day}_extra.npy",
            np.stack([extra(t, t + h, plan) for h in range(1, 17)]),
        )


if __name__ == "__main__" and "generate" in sys.argv:
    generate()

SNAPSHOTS = [min(ALL), "2016-09-03", "2017-01-15", "2017-04-15", "2017-06-14", TEST]


def targetx(day):
    suffix = "adjusted" if day == TEST else "x"
    return np.concatenate(
        [np.load(C / f"{day}_{suffix}.npy"), np.load(CACHE / f"{day}_extra.npy")], -1
    )


def fit(day):
    import lightgbm as lgb

    start = time.time()
    rng = np.random.default_rng(935)
    dates = np.load(C / "index.npz")["days"]
    dates = dates[dates <= f.ix(day)]
    n = len(dates)
    keep = (panel.V[dates, :, 0]) & (panel.V[dates - 1, :, 0])
    keep &= rng.random(keep.shape) < np.where(
        dates[:, None] > dates[-1] - 160, 0.50, 0.22
    )
    x = np.concatenate(
        [
            np.load(file, mmap_mode="r")[:n][keep]
            for file in (C / "train.npy", CACHE / "extra.npy")
        ],
        -1,
    )
    x = x.reshape(-1, x.shape[-1])
    y = f.Z[dates][keep].reshape(-1)
    model = lgb.LGBMRegressor(
        objective="huber",
        alpha=1.2,
        n_estimators=235,
        num_leaves=54,
        learning_rate=0.075,
        min_child_samples=110,
        max_bin=63,
        colsample_bytree=0.87,
        reg_lambda=5.0,
        n_jobs=1,
        random_state=27,
        force_col_wise=True,
        verbosity=-1,
    )
    model.fit(x, y - x[:, 3], categorical_feature=[0, 1, 2, 75])
    if day == TEST:
        model.booster_.save_model(str(OUT / "analog.txt"))
    for d in ALL:
        if max(i for i in SNAPSHOTS if i <= d) != day:
            continue
        arr = targetx(d)
        pred = model.predict(arr.reshape(-1, arr.shape[-1]), num_threads=1).reshape(
            16, 54, 33
        )
        np.save(CACHE / f"{d}_analog.npy", np.maximum(0, arr[..., 3] + pred))
    print("analog", day, len(x), round(time.time() - start, 1), flush=True)


if __name__ == "__main__" and "fit" in sys.argv:
    panel.prep()
    for day in SNAPSHOTS:
        fit(day)
