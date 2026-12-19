"""Two separate corrections for the forecast level and for the shape within a forecast."""

import features as f
import numpy as np
import panel
from controls import support
from panel import avg, sd
from protocol import C
from study import ALL, CACHE, OLD, OUT, TEST, v3


def eligible(day, k):
    t = f.ix(day)
    live = panel.V[t - 55 : t + 1].sum(0) >= 42
    return live[None] & support(t)[:k]


def stats(day, z, x, uv):
    # Estimate a store's weekday profile with longer histories, after removing weekly means.
    k = len(z)
    t = f.ix(day)
    hist = panel.Y[t - 727 : t + 1].reshape(104, 7, 54, 33)
    valid = np.isfinite(hist)
    centered = hist - avg(hist, 1)[:, None]
    robust = np.clip(centered, -0.8, 0.8)
    active = (valid * (hist > 0)).mean(1)
    pos = np.arange(k) % 7
    w12, w32, w96 = [avg(robust[-j:])[pos] for j in [12, 32, 96]]
    wd = avg(centered[-52:])[pos]
    rate = avg((hist > 0)[-52:].astype("f"))[pos] - avg(active[-52:])
    trend = avg(hist[-8:], (0, 1))
    l = x[..., 4]
    target = x[..., 43]
    p = target - x[..., 48]
    weekday = x[..., 18]

    def pool(a):
        return a.mean(2, keepdims=True)

    def nation(a):
        return a.mean(1, keepdims=True)

    def mat(fields):
        return (
            np.nan_to_num(np.stack(np.broadcast_arrays(*fields), -1))
            .clip(-2.0, 2.0)
            .astype("f")
        )

    tw = f.T[t - 363 : t + 1].reshape(52, 7, 54)
    tx = avg((tw - avg(tw, 1)[:, None]).clip(-0.46, 0.46))[pos, :, None]
    base = z - l
    market = pool(base)
    per_item = nation(base)
    zgap = base - market - per_item
    mix = np.where(target > 0, 1.0, 0.0)
    seasonal = f.DATES[t + 1 : t + k + 1]
    week = seasonal.day_of_week.to_numpy()[:, None, None]
    # Day-of-week effects, peer demand, and promotion deviations measured on three scales.
    temporal = mat(
        [
            base * 3,
            market * 4,
            per_item * 3,
            zgap * 2,
            weekday * 2,
            x[..., 20] * 2,
            w12 * 2,
            w32 * 3,
            w96 * 3,
            wd * 2,
            rate * 4,
            tx * 4,
            pool(w32) * 4,
            nation(w32) * 3,
            p,
            p * mix,
            mix,
            uv[..., 1] * 2,
            uv[..., 5] * 2,
            uv[..., 6] * 2,
            uv[..., 8] * 2,
            uv[..., 40] * 2,
            x[..., 66],
            x[..., 67],
            x[..., 69] * p,
            (target - x[..., 49]) * 1.6,
            x[..., 72] * 15,
            (base > 0) * base * 3,
            np.abs(base) * 1.2,
            week == 5,
            week == 6,
            week == 0,
            x[..., 27],
            (p > 0) * mix,
            (z - target < 0.6) * mix,
            np.maximum(1.0 - z, 0.0),
            wd * mix,
            np.clip(p, -0.6, 0.6) * x[..., 11],
            x[..., 61],
            nation(p),
            pool(p),
        ]
    )
    # Habitual demand and campaign levels. These are averaged over the available horizon later.
    level = mat(
        [
            np.ones_like(l) * 0.6,
            (l - 2.0) * 0.45,
            np.exp(-l * 2),
            (z < 0.05) * 0.7,
            np.maximum(z - 6, 0) * 0.5,
            base * 2,
            market * 3,
            per_item * 2,
            uv[..., 1] * 2,
            uv[..., 2],
            uv[..., 4],
            uv[..., 7],
            uv[..., 8],
            uv[..., 9],
            uv[..., 11],
            uv[..., 16],
            uv[..., 19],
            uv[..., 23],
            uv[..., 28] * 2,
            uv[..., 32] * 2,
            uv[..., 35],
            x[..., 5] * 2,
            x[..., 6],
            x[..., 7] * 2,
            x[..., 8] * 2,
            x[..., 9],
            x[..., 10],
            x[..., 11],
            x[..., 12] - l,
            (x[..., 14] - x[..., 13]) * 2,
            x[..., 39],
            x[..., 41],
            x[..., 42] * 2,
            x[..., 44],
            x[..., 48] - x[..., 47],
            x[..., 51],
            x[..., 69],
            x[..., 56],
            x[..., 57],
            x[..., 59],
            mix,
            trend - l,
            (l - avg(hist[-16:], (0, 1))) * 3,
            (l - avg(hist[-5:], (0, 1))) * 5,
            x[..., 13] - 1.0,
            sd(hist[-16:].reshape(-1, 54, 33)) * 1.4,
            x[..., 46] - x[..., 47],
            x[..., 48] * 0.5,
            np.maximum(target - z + 1, 0) * mix,
        ]
    )
    return temporal, level


def parts(day, z, x, uv):
    valid = eligible(day, len(z))

    def level(a):
        return np.sum(valid[..., None] * a, 0) / np.maximum(1, valid.sum(0)[..., None])

    temporal, base = stats(day, z, x[: len(z)], uv[: len(z)])
    return temporal - level(temporal)[None], level(base), valid


def data(day):
    z = v3(day)
    suffix = "adjusted" if day == TEST else "x"
    x = np.load(C / f"{day}_{suffix}.npy")
    uv = np.load(CACHE / f"{day}_occasion.npy")
    return z, parts(day, z, x, uv)


def moment(x, y):
    a = x.transpose(1, 0, 2).astype("d")
    return a.transpose(0, 2, 1) @ a, a.transpose(0, 2, 1) @ y.T[..., None]


def moments(day, z, inputs):
    temporal, base, valid = inputs
    error = (f.actual(day)[: len(z)] - z).clip(-1.1, 1.1)
    avg_error = (valid * error).sum(0) / np.maximum(1, valid.sum(0))
    keep = valid[:, :, 0]
    ok = keep.sum(0) >= 4
    return [
        moment(temporal[keep], (error - avg_error)[keep]),
        moment(base[ok], avg_error[ok]),
    ]


def coefficients(day, archive):
    past = [archive[d] for d, n in OLD.items() if f.ix(d) + n <= f.ix(day)]
    if len(past) < 2:
        return None

    def ridge(items, shrink, reg):
        a, b = map(sum, zip(*items))
        eye = np.eye(a.shape[-1])
        fixed = np.linalg.solve(a.sum(0) + shrink * eye, b.sum(0))
        beta = fixed + np.linalg.solve(a + reg * eye, b - a @ fixed)
        return beta[..., 0]

    return ridge([x[0] for x in past], 1350, 530), ridge([x[1] for x in past], 165, 72)


def apply(inputs, w):
    temp, base, valid = inputs
    if w is None:
        return np.zeros((*temp.shape[:-1], 2))
    short = np.einsum("hsfk,fk->hsf", temp, w[0])
    level = np.einsum("sfk,fk->sf", base, w[1])
    return valid[..., None] * np.stack(
        [short, np.broadcast_to(level, short.shape)], -1
    ).clip(-0.24, 0.24)


def train():
    panel.prep()
    archive = {}
    for d in ALL:
        if d not in OLD and d != TEST:
            continue
        z, inputs = data(d)
        w = coefficients(d, archive)
        np.save(CACHE / f"{d}_cycle.npy", apply(inputs, w))
        if d == TEST:
            np.savez(OUT / "cycles.npz", shape=w[0], level=w[1])
        else:
            archive[d] = moments(d, z, inputs)
    for d in ALL:
        if d in OLD or d == TEST:
            continue
        w = coefficients(d, archive)
        if w is not None:
            np.savez(CACHE / f"{d}_coef.npz", shape=w[0], level=w[1])


def compute_new():
    panel.prep()
    for d in ALL:
        if d in OLD or d == TEST:
            continue
        loc = CACHE / f"{d}_coef.npz"
        if loc.exists():
            co = np.load(loc)
            w = (co["shape"], co["level"])
        else:
            w = None
        _z, inputs = data(d)
        np.save(CACHE / f"{d}_cycle.npy", apply(inputs, w))


if __name__ == "__main__":
    train()
    compute_new()
