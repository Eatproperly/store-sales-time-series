"""Conditional histories for intermittent demand and promotion regimes."""

import features as f
import numpy as np
import panel
from demand import CORE
from panel import avg, sd
from protocol import C
from study import ALL, CACHE


def features(t, d, plan):
    past = np.arange(t - 83, t + 1)
    y = panel.Y[past]
    valid = panel.V[past]
    yes = (y > 0).astype("f")
    promo = f.P[past]
    future = plan[d - t - 1]
    l = panel.A[past]
    p = np.log1p(future)
    m = avg(y[-42:])
    fields = []
    recent = np.exp(((past - t) / 24).astype("f"))[:, None, None] * valid
    day = ((d - past) % 7 == 0)[:, None, None]

    def summary(w, z, prior, default):
        return (np.nansum(w * z, 0) + prior * default) / (w.sum(0) + prior)

    # Strip out the common change in store activity before estimating changes in the basket.
    visits = avg(y[:, :, CORE], 2)[:, :, None]
    basket = y - visits
    native = basket - avg(basket[-42:])
    gap = y - m
    native = np.nan_to_num(native)
    shock = visits - avg(visits[-42:])
    centered = gap - np.clip(shock, -0.4, 0.4)
    # Promotion counts often co-occur with positive sales. Measure it separately in each series.
    positive = avg(np.where(yes > 0, y, np.nan))
    rate = summary(recent, yes, 1.0, 0.0)
    equal = promo == future
    overlap = (promo > 0) == (future > 0)
    dist = abs(l - p)
    same = np.exp(-2.6 * dist)
    w = np.nan_to_num(recent * same)
    occur = summary(w, yes, 0.7, rate)
    matched = summary(w, y, 1.0, m)
    positive_shift = summary(w * yes, y, 1.0, positive) - positive
    fields.extend(
        [
            np.log1p(w.sum(0)),
            matched - m,
            occur,
            occur - rate,
            positive_shift,
            summary(w, centered, 1, 0),
            summary(w * (day + 0.13), gap, 1.0, 0),
            summary(w * yes, y - l, 0.7, positive) - positive + p,
            summary(recent * equal, gap, 1.2, 0),
            summary(recent * overlap, yes, 1.0, rate) - rate,
        ]
    )
    for k in [7, 28, 84]:
        now = y[-k:]
        r = promo[-k:]
        active = valid[-k:]
        on = active * (r > 0)
        off = active * (r == 0)
        fields.extend(
            [
                summary(on, now, 1, m) - m,
                summary(off, now, 1, m) - m,
                summary(off, yes[-k:], 1, rate),
                summary(on, now - l[-k:], 1, m) - m + p,
                (on.sum(0) / float(k)),
                avg(np.maximum(0, r), 0) / (future + 1),
            ]
        )
    # Dynamic stockout and weekday priors.
    robust = np.clip(gap, -0.65, 0.65)
    for k in [7, 21, 56]:
        fields.extend(
            [
                avg(robust[-k:]),
                avg(centered[-k:]),
                sd(y[-k:]),
                avg(yes[-k:]) * positive - m,
            ]
        )
    fields.extend(
        [
            summary(valid * day, yes, 3.0, rate) - rate,
            summary(valid * day, centered, 4.0, 0),
            summary(valid * day, robust, 3.0, 0),
            summary(valid * day * yes, y, 3.0, positive) - positive,
            summary(recent, yes, 0.1, 0) * (positive - m),
            np.clip(y[-1] - m, -1, 1),
            sd(native),
        ]
    )
    # How exceptional is this count within the assortment of this particular store?
    recent_p = np.concatenate([promo[-14:], plan])
    wday = d - t + 13
    z = recent_p[max(wday - 3, 0) : wday + 4]
    zmax = np.maximum(z.max(0), future)
    pmax = recent_p.max(0)
    q = np.log1p(recent_p)
    other = recent_p[np.arange(len(recent_p)) != wday]
    q0 = np.log1p(other)
    denom = (q0 > 0).sum(0)
    norm = np.log1p(plan) - avg(np.log1p(plan), 1)[:, None]
    fields.extend(
        [
            (future + 1) / (zmax + 1),
            (future + 1) / (pmax + 1),
            np.log1p(zmax),
            np.log1p(pmax),
            p - q0.sum(0) / np.maximum(denom, 1),
            avg(q0 > 0),
            sd(q0),
            sd(norm),
            avg(q0 == p),
            sd(q0, 1).mean(0),
            p - avg(q[wday - 3 : wday]),
            p - q[wday - 1],
            p - avg(q[wday : wday + 4]),
            (future == 0) * (pmax > 0),
            future / (np.maximum(promo.max(0), 1)),
            np.log1p(future) - np.log1p(promo.max(0)),
        ]
    )
    # Lagged positive and negative sales persistence, with weekday proximity.
    for k in [1, 7]:
        fields.extend([avg(robust[k:] * robust[:-k]), avg(yes[k:] * (1 - yes[:-k]))])
    return np.nan_to_num(np.stack(np.broadcast_arrays(*fields), -1).astype("f")).clip(
        -12, 12
    )


def generate():
    panel.prep()
    idx = np.load(C / "index.npz")
    for i, (d, h) in enumerate(zip(idx["days"], idx["leads"])):
        t = d - h
        x = features(t, d, f.P[t + 1 : t + 17])
        if i == 0:
            mat = np.lib.format.open_memmap(
                CACHE / "occasion.npy",
                mode="w+",
                dtype="f",
                shape=(len(idx["days"]), *x.shape),
            )
        mat[i] = x
        if i % 250 == 0:
            print("history", i, x.shape, flush=True)
    mat.flush()
    for day in ALL:
        t = f.ix(day)
        plan = panel.clean(t, f.P[t + 1 : t + 17])[0]
        np.save(
            CACHE / f"{day}_occasion.npy",
            np.stack([features(t, t + i, plan) for i in range(1, 17)]),
        )
    print("finished", flush=True)


if __name__ == "__main__":
    generate()
