"""Forecast bias correction. Learn only from completed, archived V2 hindcasts."""

import features as f
import numpy as np
from controls import control, support
from design import ALL, ARCHIVE, CACHE, OUT, TEST
from protocol import C


def factors(day, z):
    # Only archived predictions, as-of historical statistics and public inputs.
    suffix = "adjusted" if day == TEST else "x"
    x = np.load(C / f"{day}_{suffix}.npy")
    return make(x, z)


def make(x, z):
    a = x[..., 3]
    l = x[..., 4]
    p = x[..., 43]
    base = x[..., 48]
    promo_gap = p - base
    d = z - a
    # Extract both item-level and store-wide common corrections implicit in V2.
    # All magnitudes are scaled before shrinkage.
    items = [
        np.ones_like(l) * 0.36,
        (l - 2.8) / 3,
        (z - l) * 2,
        d * 2,
        x[..., 5] * 2,
        x[..., 7] * 2,
        x[..., 8] * 2,
        (x[..., 13] - 0.8) * 2,
        (x[..., 14] - x[..., 13]) * 2,
        x[..., 11] * 2,
        x[..., 18] * 2,
        x[..., 20] * 2,
        x[..., 23] * 3,
        x[..., 24] * 3,
        p * 0.5,
        (p > 0) * 0.8,
        promo_gap,
        base - x[..., 47],
        x[..., 60],
        x[..., 64],
        x[..., 66],
        x[..., 67],
        (p - x[..., 49]) * 2,
        x[..., 69] * (p - x[..., 49]) * 2,
        x[..., 72] * 15,
        x[..., 25] * 3,
        d.mean(2, keepdims=True) * 4,
        d.mean(1, keepdims=True) * 3,
        (z - l).mean(2, keepdims=True) * 3,
        (z - l).mean(1, keepdims=True) * 2,
        (x[..., 2] == 5) * 0.6,
        (x[..., 2] == 6) * 0.6,
        (x[..., 33] <= 3) * 0.5,
        (x[..., 35] < 2) * 0.5,
        (p > 0) * (l < 1.3),
        np.maximum(z - 6, 0) * 0.45,
        np.maximum(1 - z, 0),
        np.exp(-4 * l),
        (p > 0) * np.maximum(p - z + 1, 0),
        np.clip(z - l, -0.6, 0.6) * 2,
    ]
    return np.stack(np.broadcast_arrays(*items), -1).clip(-2.0, 2.0).astype("d")


def moments(day):
    z = control(day)
    m = support(f.ix(day))[:, :, 0]
    v = factors(day, z)[m].transpose(1, 0, 2)
    e = (f.actual(day) - z)[m].T.clip(-1.0, 1.0)
    return v.transpose(0, 2, 1) @ v, v.transpose(0, 2, 1) @ e[..., None]


def coeff(day, past):
    known = [past[d] for d in ARCHIVE if f.ix(d) + 16 <= f.ix(day)]
    if len(known) < 2:
        return None
    a, b = map(sum, zip(*known))
    eye = np.eye(a.shape[-1])
    # A single ridge model followed by family-wise, more strongly shrunk deviations.
    pooled = np.linalg.solve(a.sum(0) + 900 * eye, b.sum(0))
    local = np.linalg.solve(a + 480 * eye, b - a @ pooled)
    return pooled + local


def apply(x, z, weights):
    if weights is None:
        return z
    delta = np.einsum("hsfk,fk->hsf", make(x, z), weights[:, :, 0])
    return np.maximum(0, z + delta.clip(-0.24, 0.24))


def run():
    f.init()
    past = {d: moments(d) for d in ARCHIVE}
    for d in ALL:
        w = coeff(d, past)
        if d == TEST:
            np.save(OUT / "bias.npy", w)
        if w is not None:
            np.save(CACHE / f"{d}_bias.npy", w)


if __name__ == "__main__":
    run()
